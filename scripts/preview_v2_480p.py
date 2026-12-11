"""Fast 1-minute 480x832 (33f) Visual Inspection Preview for NeDO-Solver v2 vs v1 on unseen DAVIS scenes."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from nedo_diff.compat import apply_diffusers_compat
from nedo_diff.ode_solver import NeDOVideoODESolver, make_flow_sigmas
from nedo_diff.ode_solver_v2 import NeDODualExpertODESolverV2, SolverHistoryV2
from nedo_diff.video_viz import save_video_comparison_strip
from nedo_diff.wan22_a14b_fp8_engine import DEFAULT_NEG_PROMPT, Wan22A14BFP8Engine, load_wan22_a14b_fp8_expert
from scripts.collect_wan22_i2v_trajectories import TEST_CASES
from scripts.eval_nedo_solver import compute_sharpness, compute_temporal_l1
from scripts.run_wan22_a14b_v2_pipeline import (
    CKPT_V1_SHARP,
    DAVIS_ROOT,
    OUT_DIR,
    _save_zoom_comparison,
    _u8_to_vid_tensor,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2_ckpt", required=True)
    parser.add_argument("--tag", default="preview1_offline")
    parser.add_argument("--scenes", nargs="+", default=["dog"])
    parser.add_argument("--use_refiner", action="store_true")
    args = parser.parse_args()

    apply_diffusers_compat()
    device = "cuda:0"
    H, W, F_cnt = 480, 832, 33
    boundary_ts = 900.0
    guidance_scale = 3.5

    scene_map = {s: p for s, p in TEST_CASES}
    scenes = [(s, scene_map[s]) for s in args.scenes]

    ck_v1 = torch.load(CKPT_V1_SHARP, map_location="cpu", weights_only=False)
    solver_v1 = NeDOVideoODESolver(**ck_v1["model_kwargs"]).to(device).eval()
    solver_v1.load_state_dict(ck_v1.get("state_dict") or ck_v1["model"], strict=True)

    ck_v2 = torch.load(args.v2_ckpt, map_location="cpu", weights_only=False)
    solver_v2 = NeDODualExpertODESolverV2(**ck_v2["model_kwargs"]).to(device).eval()
    solver_v2.load_state_dict(ck_v2["state_dict"], strict=True)
    sig_v2 = solver_v2.sigma_sched.get_sigmas().detach().cpu().float()
    sig_v1, ts_v1 = make_flow_sigmas(8, flow_shift=5.0)
    print(f"[Preview {args.tag}] v2 learned sigmas: {[round(x, 3) for x in sig_v2.tolist()]}", flush=True)

    engine = Wan22A14BFP8Engine(placement="dual_gpu")
    prompt_cache = engine.encode_prompts([DEFAULT_NEG_PROMPT] + [p for _, p in scenes])
    ne = prompt_cache[DEFAULT_NEG_PROMPT].to(device=device, dtype=torch.bfloat16)
    engine.unload_text_encoder()

    engine.load_vae(device)
    cond_cache = {}
    for seq, _ in scenes:
        img = Image.open(DAVIS_ROOT / seq / "00000.jpg").convert("RGB")
        cond_cache[seq] = engine.prepare_i2v_condition(img, H, W, F_cnt).cpu()
    engine.vae.to("cpu")
    del engine.vae
    engine.vae = None
    gc.collect()
    torch.cuda.empty_cache()

    tasks = []
    for s_idx, (seq, prompt) in enumerate(scenes):
        gen = torch.Generator(device="cpu").manual_seed(9000 + s_idx)
        z0 = torch.randn((1, 16, (F_cnt - 1) // 4 + 1, H // 8, W // 8), generator=gen, dtype=torch.float32)
        tasks.append({"seq": seq, "prompt": prompt, "kind": "v1", "sigmas": sig_v1, "ts": ts_v1, "z_t": z0.clone(), "dit_sec": 0.0, "sol_ms": 0.0, "ref_ms": 0.0})
        tasks.append({"seq": seq, "prompt": prompt, "kind": "v2", "sigmas": sig_v2, "ts": sig_v2[:-1] * 1000.0, "z_t": z0.clone(), "dit_sec": 0.0, "sol_ms": 0.0, "ref_ms": 0.0})

    # Phase 1: High-Noise 14B FP8
    high_model = load_wan22_a14b_fp8_expert(engine.high_path, device=device, compute_dtype=torch.bfloat16)
    with torch.no_grad():
        for tk in tasks:
            z_t = tk["z_t"].to(device)
            cond_dev = cond_cache[tk["seq"]].to(device)
            pe = prompt_cache[tk["prompt"]].to(device=device, dtype=torch.bfloat16)
            sig_d = tk["sigmas"].to(device)
            hi_idx = [k for k in range(len(sig_d) - 1) if float(sig_d[k].item() * 1000.0) >= boundary_ts]
            tk["lo_idx"] = [k for k in range(len(sig_d) - 1) if float(sig_d[k].item() * 1000.0) < boundary_ts]

            if tk["kind"] == "v1":
                p1 = p2 = ve = sc = None
                hp = 0.1
                pe1 = pe2 = None
                for k in hi_idx:
                    s0, s1 = sig_d[k], sig_d[k + 1]
                    t_k = tk["ts"][k].to(device).view(1)
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    x_in = torch.cat([z_t, cond_dev], dim=1).to(torch.bfloat16)
                    vc = high_model(hidden_states=x_in, timestep=t_k, encoder_hidden_states=pe, return_dict=False)[0].float()
                    vu = high_model(hidden_states=x_in, timestep=t_k, encoder_hidden_states=ne, return_dict=False)[0].float()
                    torch.cuda.synchronize(); tk["dit_sec"] += time.perf_counter() - t0
                    ts0 = time.perf_counter()
                    z_t, ve, sc = solver_v1.step_velocity(
                        z_t, vc, vu, s0.view(1), s1.view(1), guidance_scale=guidance_scale,
                        v_prev1=p1, v_prev2=p2, v_eff_prev=ve, h_prev=torch.tensor([hp], device=device), scale_prev=sc,
                        expert_id=torch.tensor([0.0], device=device),
                        prev_expert_id=None if pe1 is None else torch.tensor([float(pe1)], device=device),
                        prev2_expert_id=None if pe2 is None else torch.tensor([float(pe2)], device=device),
                    )
                    torch.cuda.synchronize(); tk["sol_ms"] += (time.perf_counter() - ts0) * 1000.0
                    p2, p1, hp, pe2, pe1 = p1, vu + guidance_scale * (vc - vu), float((s0 - s1).item()), pe1, 0
                tk["st"] = (None if p1 is None else p1.cpu(), None if p2 is None else p2.cpu(), None if ve is None else ve.cpu(), None if sc is None else sc.cpu(), hp, pe1, pe2)
            else:
                hist = SolverHistoryV2()
                for k in hi_idx:
                    s0, s1 = sig_d[k], sig_d[k + 1]
                    t_k = torch.tensor([float(s0.item() * 1000.0)], device=device)
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    x_in = torch.cat([z_t, cond_dev], dim=1).to(torch.bfloat16)
                    vc = high_model(hidden_states=x_in, timestep=t_k, encoder_hidden_states=pe, return_dict=False)[0].float()
                    vu = high_model(hidden_states=x_in, timestep=t_k, encoder_hidden_states=ne, return_dict=False)[0].float()
                    torch.cuda.synchronize(); tk["dit_sec"] += time.perf_counter() - t0
                    ts0 = time.perf_counter()
                    z_t, va, sg, vcfg = solver_v2.step_velocity(
                        z_t, vc, vu, s0.view(1), s1.view(1), torch.tensor([0.0], device=device),
                        guidance_scale=guidance_scale, v_hist=hist.v_hist, veff_hist=hist.veff_hist,
                        h_hist=hist.h_hist, eid_hist=hist.eid_hist, scale_global_prev=hist.scale_global,
                    )
                    torch.cuda.synchronize(); tk["sol_ms"] += (time.perf_counter() - ts0) * 1000.0
                    hist.push(vcfg, va, float((s0 - s1).item()), 0, sg, max_his=3)
                tk["st"] = ([t.cpu() for t in hist.v_hist], [t.cpu() for t in hist.veff_hist], list(hist.h_hist), list(hist.eid_hist), None if hist.scale_global is None else hist.scale_global.cpu())
            tk["z_t"] = z_t.cpu()

    del high_model
    gc.collect()
    torch.cuda.empty_cache()

    # Phase 2: Low-Noise 14B FP8
    low_model = load_wan22_a14b_fp8_expert(engine.low_path, device=device, compute_dtype=torch.bfloat16)
    with torch.no_grad():
        for tk in tasks:
            z_t = tk["z_t"].to(device)
            cond_dev = cond_cache[tk["seq"]].to(device)
            pe = prompt_cache[tk["prompt"]].to(device=device, dtype=torch.bfloat16)
            sig_d = tk["sigmas"].to(device)
            if tk["kind"] == "v1":
                p1, p2, ve, sc, hp, pe1, pe2 = tk["st"]
                p1 = None if p1 is None else p1.to(device)
                p2 = None if p2 is None else p2.to(device)
                ve = None if ve is None else ve.to(device)
                sc = None if sc is None else sc.to(device)
                for k in tk["lo_idx"]:
                    s0, s1 = sig_d[k], sig_d[k + 1]
                    t_k = tk["ts"][k].to(device).view(1)
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    x_in = torch.cat([z_t, cond_dev], dim=1).to(torch.bfloat16)
                    vc = low_model(hidden_states=x_in, timestep=t_k, encoder_hidden_states=pe, return_dict=False)[0].float()
                    vu = low_model(hidden_states=x_in, timestep=t_k, encoder_hidden_states=ne, return_dict=False)[0].float()
                    torch.cuda.synchronize(); tk["dit_sec"] += time.perf_counter() - t0
                    ts0 = time.perf_counter()
                    z_t, ve, sc = solver_v1.step_velocity(
                        z_t, vc, vu, s0.view(1), s1.view(1), guidance_scale=guidance_scale,
                        v_prev1=p1, v_prev2=p2, v_eff_prev=ve, h_prev=torch.tensor([hp], device=device), scale_prev=sc,
                        expert_id=torch.tensor([1.0], device=device),
                        prev_expert_id=None if pe1 is None else torch.tensor([float(pe1)], device=device),
                        prev2_expert_id=None if pe2 is None else torch.tensor([float(pe2)], device=device),
                    )
                    torch.cuda.synchronize(); tk["sol_ms"] += (time.perf_counter() - ts0) * 1000.0
                    p2, p1, hp, pe2, pe1 = p1, vu + guidance_scale * (vc - vu), float((s0 - s1).item()), pe1, 1
            else:
                vh, veh, hh, eh, sgp = tk["st"]
                hist = SolverHistoryV2([t.to(device) for t in vh], [t.to(device) for t in veh], hh, eh, None if sgp is None else sgp.to(device))
                for k in tk["lo_idx"]:
                    s0, s1 = sig_d[k], sig_d[k + 1]
                    t_k = torch.tensor([float(s0.item() * 1000.0)], device=device)
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    x_in = torch.cat([z_t, cond_dev], dim=1).to(torch.bfloat16)
                    vc = low_model(hidden_states=x_in, timestep=t_k, encoder_hidden_states=pe, return_dict=False)[0].float()
                    vu = low_model(hidden_states=x_in, timestep=t_k, encoder_hidden_states=ne, return_dict=False)[0].float()
                    torch.cuda.synchronize(); tk["dit_sec"] += time.perf_counter() - t0
                    ts0 = time.perf_counter()
                    z_t, va, sg, vcfg = solver_v2.step_velocity(
                        z_t, vc, vu, s0.view(1), s1.view(1), torch.tensor([1.0], device=device),
                        guidance_scale=guidance_scale, v_hist=hist.v_hist, veff_hist=hist.veff_hist,
                        h_hist=hist.h_hist, eid_hist=hist.eid_hist, scale_global_prev=hist.scale_global,
                    )
                    torch.cuda.synchronize(); tk["sol_ms"] += (time.perf_counter() - ts0) * 1000.0
                    hist.push(vcfg, va, float((s0 - s1).item()), 1, sg, max_his=3)
                if args.use_refiner and solver_v2.inner_refiner is not None:
                    tr0 = time.perf_counter()
                    z_t = solver_v2.refine_final(z_t)
                    torch.cuda.synchronize(); tk["ref_ms"] = (time.perf_counter() - tr0) * 1000.0
            tk["z_final"] = z_t.cpu()

    del low_model
    gc.collect()
    torch.cuda.empty_cache()

    engine.load_vae(device)
    by_scene = {s: {} for s, _ in scenes}
    for tk in tasks:
        vid = engine.decode_video(tk["z_final"].to(device))
        vt = _u8_to_vid_tensor(vid)
        sh_all = compute_sharpness(vt)
        sh_late = compute_sharpness(_u8_to_vid_tensor(vid[len(vid)//2:]))
        tmp = compute_temporal_l1(vt)
        print(
            f"  [{tk['seq']} | {tk['kind']}] dit={tk['dit_sec']:.2f}s sol={tk['sol_ms']:.1f}ms ref={tk['ref_ms']:.1f}ms | "
            f"sharp_all={sh_all:.1f} late_sharp={sh_late:.1f} temp={tmp:.4f}",
            flush=True,
        )
        by_scene[tk["seq"]][tk["kind"]] = vid

    for seq, _ in scenes:
        v1_vid, v2_vid = by_scene[seq]["v1"], by_scene[seq]["v2"]
        lbl_v2 = f"NeDO v2 ({args.tag}, 7.6M, 8st)"
        save_video_comparison_strip(
            {"NeDO v1 (279K + VGG16, 8st)": v1_vid, lbl_v2: v2_vid},
            str(OUT_DIR / f"wan22_a14b_fp8_v2_{args.tag}_{seq}_480p.png"),
            num_frames=5,
            title=f"Early Visual Inspection ({args.tag}): NeDO v2 (7.6M Split+LearnedSigmas) vs v1 (279K) | '{seq}' 480x832 33f",
        )
        _save_zoom_comparison(
            {"NeDO v1 (279K + VGG16) 8st": v1_vid, lbl_v2: v2_vid},
            OUT_DIR / f"wan22_a14b_fp8_v2_{args.tag}_sharp_zoom_{seq}_480p.png",
            frame_idx=24,
            title=f"Late-Frame (F24) 2.4x Zoom ({args.tag}): NeDO v2 vs v1 ('{seq}', 480x832)",
        )
        print(f"Saved preview strips for {seq}!", flush=True)


if __name__ == "__main__":
    main()
