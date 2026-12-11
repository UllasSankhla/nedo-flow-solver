"""Direct apples-to-apples comparison on the EXACT same prompts/seeds as earlier strips!

1. Golden retriever running on sunlit beach (exact seed=42 from wan_step_budget_baseline.png)
   at 320x512 (17f) AND native 480x832 (33f): Official 50st vs UniPC 10st/8st vs NeDO-Solver 10st/8st.
2. Saves side-by-side filmstrips & 2x2 animated GIFs directly into /mnt/disk2/deflow/outputs/.
"""

from __future__ import annotations

import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F

from nedo_diff.compat import apply_diffusers_compat
apply_diffusers_compat()
from diffusers import WanPipeline

from nedo_diff.ode_solver import NeDOVideoODESolver, TEACHER_SUBGRIDS, make_flow_sigmas
from nedo_diff.video_viz import save_video_comparison_strip, video_tensor_to_uint8
from nedo_diff.wan_sampler import OFFICIAL_WAN_NEG_PROMPT, decode_wan_latent
from scripts.eval_nedo_solver import run_unipc, save_side_by_side_gif


def main():
    device = "cuda:0"
    out_dir = Path("/mnt/disk2/deflow/outputs")
    ckpt = torch.load("/mnt/disk2/deflow/outputs/nedo_solver_wan_ckpt.pt", map_location="cpu", weights_only=False)
    model = NeDOVideoODESolver(**ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    pipe = WanPipeline.from_pretrained(
        "/mnt/disk2/deflow/models/Wan2.1-T2V-1.3B-Diffusers",
        torch_dtype=torch.bfloat16,
    ).to(device)

    prompt = "A golden retriever dog running happily along a sunlit sandy beach with ocean waves splashing, cinematic 4k photorealistic video, sharp fur details, natural lighting"
    with torch.no_grad():
        pe, ne = pipe.encode_prompt(
            prompt=prompt, negative_prompt=OFFICIAL_WAN_NEG_PROMPT,
            do_classifier_free_guidance=True, num_videos_per_prompt=1,
            max_sequence_length=256, device=device,
        )
        pe, ne = pe.to(torch.bfloat16), ne.to(torch.bfloat16)

    sig50, _ = make_flow_sigmas(50, flow_shift=3.0)
    sig_10_s5 = sig50[TEACHER_SUBGRIDS["10_shift5"]]
    sig_8_s5 = sig50[TEACHER_SUBGRIDS["8_shift5"]]
    sig_10_s3 = sig50[TEACHER_SUBGRIDS["10_shift3"]]

    for tag, H, W, F_cnt, fps in [
        ("320p", 320, 512, 17, 8),
        ("480p", 480, 832, 33, 12),
    ]:
        t_lat, h_lat, w_lat = (F_cnt - 1) // 4 + 1, H // 8, W // 8
        gen = torch.Generator(device=device).manual_seed(42)
        z_init = torch.randn((1, 16, t_lat, h_lat, w_lat), generator=gen, device=device, dtype=torch.float32)

        z_ref, t_ref = run_unipc(pipe, pe, ne, z_init, 50, 3.0)
        v_ref = decode_wan_latent(pipe.vae, z_ref).cpu()

        z_u10_3, t_u10_3 = run_unipc(pipe, pe, ne, z_init, 10, 3.0)
        v_u10_3 = decode_wan_latent(pipe.vae, z_u10_3).cpu()

        z_u10_5, t_u10_5 = run_unipc(pipe, pe, ne, z_init, 10, 5.0)
        v_u10_5 = decode_wan_latent(pipe.vae, z_u10_5).cpu()

        o_n10_3 = model.sample_wan(pipe=pipe, prompt=prompt, negative_prompt=OFFICIAL_WAN_NEG_PROMPT, sigmas=sig_10_s3, height=H, width=W, num_frames=F_cnt, guidance_scale=5.0, seed=42, prompt_embeds=pe, neg_embeds=ne, z_init=z_init)
        v_n10_3 = decode_wan_latent(pipe.vae, o_n10_3["latent"]).cpu()

        o_n10_5 = model.sample_wan(pipe=pipe, prompt=prompt, negative_prompt=OFFICIAL_WAN_NEG_PROMPT, sigmas=sig_10_s5, height=H, width=W, num_frames=F_cnt, guidance_scale=5.0, seed=42, prompt_embeds=pe, neg_embeds=ne, z_init=z_init)
        v_n10_5 = decode_wan_latent(pipe.vae, o_n10_5["latent"]).cpu()

        o_n8_5 = model.sample_wan(pipe=pipe, prompt=prompt, negative_prompt=OFFICIAL_WAN_NEG_PROMPT, sigmas=sig_8_s5, height=H, width=W, num_frames=F_cnt, guidance_scale=5.0, seed=42, prompt_embeds=pe, neg_embeds=ne, z_init=z_init)
        v_n8_5 = decode_wan_latent(pipe.vae, o_n8_5["latent"]).cpu()

        def psnr(v):
            mse = float(F.mse_loss(v, v_ref).item())
            return -10.0 * np.log10(mse + 1e-10)

        print(f"\n=== Golden Retriever Beach ({tag}, {H}x{W}, {F_cnt}f, seed=42) ===")
        for nm, z, v, dt in [
            ("Official UniPC 50st (ref)", z_ref, v_ref, t_ref),
            ("Official UniPC 10st (s3)", z_u10_3, v_u10_3, t_u10_3),
            ("Official UniPC 10st (s5)", z_u10_5, v_u10_5, t_u10_5),
            ("NeDO-Solver 10st (s3)", o_n10_3["latent"], v_n10_3, o_n10_3["total_sec"]),
            ("NeDO-Solver 10st (s5)", o_n10_5["latent"], v_n10_5, o_n10_5["total_sec"]),
            ("NeDO-Solver 8st (s5)", o_n8_5["latent"], v_n8_5, o_n8_5["total_sec"]),
        ]:
            rmse = float(torch.sqrt(F.mse_loss(z.float(), z_ref.float())).item())
            p = 99.0 if nm.endswith("(ref)") else psnr(v)
            print(f"  {nm:26s} | {dt:5.2f}s | lat_RMSE={rmse:.4f} | PSNR={p:5.2f} dB", flush=True)

        save_video_comparison_strip(
            {
                f"Official UniPC 50st ({t_ref:.1f}s)": video_tensor_to_uint8(v_ref),
                f"Official UniPC 10st s3 ({t_u10_3:.1f}s, {psnr(v_u10_3):.1f}dB)": video_tensor_to_uint8(v_u10_3),
                f"Official UniPC 10st s5 ({t_u10_5:.1f}s, {psnr(v_u10_5):.1f}dB)": video_tensor_to_uint8(v_u10_5),
                f"NeDO-Solver 10st s3 ({o_n10_3['total_sec']:.1f}s, {psnr(v_n10_3):.1f}dB)": video_tensor_to_uint8(v_n10_3),
                f"NeDO-Solver 10st s5 ({o_n10_5['total_sec']:.1f}s, {psnr(v_n10_5):.1f}dB)": video_tensor_to_uint8(v_n10_5),
                f"NeDO-Solver 8st s5 ({o_n8_5['total_sec']:.1f}s, {psnr(v_n8_5):.1f}dB)": video_tensor_to_uint8(v_n8_5),
            },
            str(out_dir / f"golden_retriever_{tag}_nedo_vs_unipc_strip.png"),
            title=f"Same Golden Retriever Prompt (seed=42, {H}x{W}, {F_cnt}f): 50st Official vs 10 & 8st NeDO-Solver",
        )
        save_side_by_side_gif(
            [
                (f"50st Official ({t_ref:.1f}s)", v_ref),
                (f"UniPC 10st default ({t_u10_3:.1f}s)", v_u10_3),
                (f"UniPC 10st shift=5 ({t_u10_5:.1f}s)", v_u10_5),
                (f"NeDO-Solver 10st ({o_n10_5['total_sec']:.1f}s)", v_n10_5),
            ],
            str(out_dir / f"golden_retriever_{tag}_nedo_vs_unipc_2x2.gif"),
            fps=fps,
        )


if __name__ == "__main__":
    main()
