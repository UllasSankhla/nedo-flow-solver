"""Comprehensive v2 evaluation: MPI Sintel (Clean/Final), KITTI 2015, DAVIS Val, & torch.compile FPS."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/inductor_cache")

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nedo_flow.baselines import solve_farneback, solve_pyramid_classical
from nedo_flow.datasets import DAVISPairDataset, ParquetFlowDataset
from nedo_flow.energy import VariationalFlowEnergy, compute_flow_jacobian_det
from nedo_flow.model import NeDOFlowOptimizer
from nedo_flow.projections import diffeomorphic_truncate
from nedo_flow.synthetic import generate_synthetic_batch
from nedo_flow.unet_model import NeDOUNetOptimizer
from nedo_flow.viz import (
    flow_to_rgb,
    jacobian_foldover_rgb,
    residual_to_rgb,
    save_convergence_plot,
    save_iteration_strip,
)


def pick_best_device() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    best_idx = max(
        range(torch.cuda.device_count()),
        key=lambda i: torch.cuda.get_device_properties(i).total_memory,
    )
    return torch.device(f"cuda:{best_idx}")


def masked_epe(flow: torch.Tensor, flow_gt: torch.Tensor, valid: torch.Tensor) -> float:
    err = torch.linalg.norm(flow - flow_gt, dim=1, keepdim=True)  # [B, 1, H, W]
    num = (err * valid).sum().item()
    den = valid.sum().clamp(min=1.0).item()
    return float(num / den)


def foldover_pct(flow: torch.Tensor) -> float:
    det = compute_flow_jacobian_det(flow)
    return float((det <= 0.0).float().mean().item() * 100.0)


def eval_parquet_benchmark(
    name: str,
    parquet_path: Path,
    model: NeDOFlowOptimizer,
    energy_fn: VariationalFlowEnergy,
    device: torch.device,
    max_samples: int = 24,
    num_levels: int = 6,
    coarse_heavy_sched: tuple = (12, 10, 8, 6, 4, 3),
    lam_smooth: float = 0.08,
    save_vis_path: Path | None = None,
    version_tag: str = "v3",
) -> dict:
    ds = ParquetFlowDataset(parquet_path, max_samples=max_samples)
    stats = {
        k: {"e": [], "g": [], "epe": [], "fold": [], "ms": []}
        for k in ["zero", "gt", "nedo_fast", "nedo_more", "nedo_dat", "adam40", "lbfgs20", "farneback"]
    }
    proj_fn = lambda u, du: diffeomorphic_truncate(u, du, min_det=0.05)
    more_sched = tuple(x * 2 for x in coarse_heavy_sched)

    vis_samples = []
    vis_ids = {0, len(ds) // 3, (2 * len(ds)) // 3}

    for idx in range(len(ds)):
        i0, i1, fgt, valid, tag = ds[idx]
        i0 = i0.unsqueeze(0).to(device)
        i1 = i1.unsqueeze(0).to(device)
        fgt = fgt.unsqueeze(0).to(device)
        valid = valid.unsqueeze(0).to(device)
        pair = energy_fn.prepare_pair(i0, i1)

        # Zero & GT reference
        e0, g0 = energy_fn.energy_and_grad(torch.zeros_like(fgt), pair, lam_smooth=lam_smooth)
        stats["zero"]["e"].append(e0.item())
        stats["zero"]["g"].append(torch.sqrt((g0 * g0).mean()).item())
        stats["zero"]["epe"].append(masked_epe(torch.zeros_like(fgt), fgt, valid))

        egt = energy_fn(fgt, pair, lam_smooth=lam_smooth).item()
        stats["gt"]["e"].append(egt)

        # NeDO-Flow v3 (coarse-heavy fast schedule)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tr5 = model.solve_pyramid(
            energy_fn, i0, i1, num_levels=num_levels, iters_per_level=coarse_heavy_sched, lam_smooth=lam_smooth
        )
        torch.cuda.synchronize()
        ms5 = (time.perf_counter() - t0) * 1000.0
        en5, gn5 = energy_fn.energy_and_grad(tr5.flow, pair, lam_smooth=lam_smooth)
        stats["nedo_fast"]["e"].append(en5.item())
        stats["nedo_fast"]["g"].append(torch.sqrt((gn5 * gn5).mean()).item())
        stats["nedo_fast"]["epe"].append(masked_epe(tr5.flow, fgt, valid))
        stats["nedo_fast"]["fold"].append(foldover_pct(tr5.flow))
        stats["nedo_fast"]["ms"].append(ms5)

        # NeDO-Flow v3 (2x test-time scaling schedule)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tr10 = model.solve_pyramid(
            energy_fn, i0, i1, num_levels=num_levels, iters_per_level=more_sched, lam_smooth=lam_smooth
        )
        torch.cuda.synchronize()
        ms10 = (time.perf_counter() - t0) * 1000.0
        en10, gn10 = energy_fn.energy_and_grad(tr10.flow, pair, lam_smooth=lam_smooth)
        stats["nedo_more"]["e"].append(en10.item())
        stats["nedo_more"]["g"].append(torch.sqrt((gn10 * gn10).mean()).item())
        stats["nedo_more"]["epe"].append(masked_epe(tr10.flow, fgt, valid))
        stats["nedo_more"]["fold"].append(foldover_pct(tr10.flow))
        stats["nedo_more"]["ms"].append(ms10)

        # NeDO-Flow v3 + Interleaved Diffeomorphic Truncation
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tr_dat = model.solve_pyramid(
            energy_fn, i0, i1, num_levels=num_levels, iters_per_level=coarse_heavy_sched, lam_smooth=lam_smooth, projection_fn=proj_fn
        )
        torch.cuda.synchronize()
        ms_dat = (time.perf_counter() - t0) * 1000.0
        edat, gdat = energy_fn.energy_and_grad(tr_dat.flow, pair, lam_smooth=lam_smooth)
        stats["nedo_dat"]["e"].append(edat.item())
        stats["nedo_dat"]["g"].append(torch.sqrt((gdat * gdat).mean()).item())
        stats["nedo_dat"]["epe"].append(masked_epe(tr_dat.flow, fgt, valid))
        stats["nedo_dat"]["fold"].append(foldover_pct(tr_dat.flow))
        stats["nedo_dat"]["ms"].append(ms_dat)

        # Classical baselines on the exact same 6-level variational energy
        adam = solve_pyramid_classical(
            "adam", energy_fn, i0, i1, num_levels=num_levels, iters_per_level=40, lam_smooth=lam_smooth, lr=0.25
        )
        ea, ga = energy_fn.energy_and_grad(adam.flow, pair, lam_smooth=lam_smooth)
        stats["adam40"]["e"].append(ea.item())
        stats["adam40"]["g"].append(torch.sqrt((ga * ga).mean()).item())
        stats["adam40"]["epe"].append(masked_epe(adam.flow, fgt, valid))
        stats["adam40"]["fold"].append(foldover_pct(adam.flow))
        stats["adam40"]["ms"].append(adam.elapsed_ms)

        lbfgs = solve_pyramid_classical(
            "lbfgs", energy_fn, i0, i1, num_levels=num_levels, iters_per_level=20, lam_smooth=lam_smooth
        )
        el, gl = energy_fn.energy_and_grad(lbfgs.flow, pair, lam_smooth=lam_smooth)
        stats["lbfgs20"]["e"].append(el.item())
        stats["lbfgs20"]["g"].append(torch.sqrt((gl * gl).mean()).item())
        stats["lbfgs20"]["epe"].append(masked_epe(lbfgs.flow, fgt, valid))
        stats["lbfgs20"]["fold"].append(foldover_pct(lbfgs.flow))
        stats["lbfgs20"]["ms"].append(lbfgs.elapsed_ms)

        fb = solve_farneback(i0, i1)
        ef, gf = energy_fn.energy_and_grad(fb.flow, pair, lam_smooth=lam_smooth)
        stats["farneback"]["e"].append(ef.item())
        stats["farneback"]["g"].append(torch.sqrt((gf * gf).mean()).item())
        stats["farneback"]["epe"].append(masked_epe(fb.flow, fgt, valid))
        stats["farneback"]["fold"].append(foldover_pct(fb.flow))
        stats["farneback"]["ms"].append(fb.elapsed_ms)

        if idx in vis_ids:
            vis_samples.append((tag, i0[0], i1[0], tr5.flow[0], tr_dat.flow[0], adam.flow[0], fgt[0]))

    print(f"\n=== {name} ({len(ds)} frames, {num_levels} lvls, lam={lam_smooth}, zero-shot trained ONLY on DAVIS 2017) ===")
    print(f"  Zero flow                 | G={np.mean(stats['zero']['e']):.5f} | EPE={np.mean(stats['zero']['epe']):6.3f} px")
    print(f"  GT flow                   | G={np.mean(stats['gt']['e']):.5f}")
    for key, label in [
        ("nedo_fast", f"NeDO {version_tag} {coarse_heavy_sched}"),
        ("nedo_more", f"NeDO {version_tag} (2x iters)"),
        ("nedo_dat", f"NeDO {version_tag} + DAT"),
        ("adam40", "Adam (40 it/lvl)"),
        ("lbfgs20", "L-BFGS (20 it/lvl)"),
        ("farneback", "Farneback (CPU)"),
    ]:
        d = stats[key]
        ms_mean = float(np.mean(d["ms"]))
        print(
            f"  {label:28s} | G={np.mean(d['e']):.5f} | ||g||={np.mean(d['g']):.2e} | "
            f"EPE={np.mean(d['epe']):6.3f} px | fold={np.mean(d['fold']):5.2f}% | "
            f"{ms_mean:6.1f} ms ({1000.0/ms_mean:5.1f} FPS)"
        )

    if save_vis_path is not None and vis_samples:
        nrows = len(vis_samples)
        fig, axes = plt.subplots(nrows, 5, figsize=(18, 3.2 * nrows))
        if nrows == 1:
            axes = axes[None, :]
        for r, (tag, i0, i1, fl_n, fl_dat, fl_ad, fl_gt) in enumerate(vis_samples):
            rad = torch.sqrt(fl_gt[0] ** 2 + fl_gt[1] ** 2)
            max_rad = max(float(torch.quantile(rad, 0.98).item()), 2.0)

            axes[r, 0].imshow(i0.detach().cpu().permute(1, 2, 0).numpy())
            axes[r, 0].set_title(f"{tag} Frame 0")
            axes[r, 1].imshow(flow_to_rgb(fl_n, max_rad=max_rad))
            axes[r, 1].set_title(f"NeDO {version_tag} | fold {foldover_pct(fl_n.unsqueeze(0)):.2f}%")
            axes[r, 2].imshow(flow_to_rgb(fl_ad, max_rad=max_rad))
            axes[r, 2].set_title(f"Adam (40 it) | fold {foldover_pct(fl_ad.unsqueeze(0)):.2f}%")
            axes[r, 3].imshow(flow_to_rgb(fl_gt, max_rad=max_rad))
            axes[r, 3].set_title("Ground Truth Flow")
            axes[r, 4].imshow(residual_to_rgb(i0, i1, fl_n))
            axes[r, 4].set_title(f"NeDO {version_tag} Warped Residual")
            for c in range(5):
                axes[r, c].axis("off")

        fig.suptitle(f"{name}: Zero-Shot NeDO-Flow {version_tag} (Trained ONLY on Unlabeled DAVIS 2017)", fontsize=13)
        plt.tight_layout()
        fig.savefig(save_vis_path, dpi=140)
        plt.close(fig)

    return stats


def save_davis_visuals(
    davis_dir: Path,
    model: NeDOFlowOptimizer,
    energy_fn: VariationalFlowEnergy,
    device: torch.device,
    out_path: Path,
) -> None:
    ds = DAVISPairDataset(davis_dir, split="val", crop_size=0, max_stride=1, augment=False)
    picks = [0, len(ds) // 4, len(ds) // 2, (3 * len(ds)) // 4]
    proj_fn = lambda u, du: diffeomorphic_truncate(u, du, min_det=0.05)

    fig, axes = plt.subplots(len(picks), 5, figsize=(18, 3.0 * len(picks)))
    for r, idx in enumerate(picks):
        i0, i1 = ds[idx]
        i0 = i0.unsqueeze(0).to(device)
        i1 = i1.unsqueeze(0).to(device)
        tr_raw = model.solve_pyramid(energy_fn, i0, i1, num_levels=5, iters_per_level=5, lam_smooth=0.08)
        tr_dat = model.solve_pyramid(
            energy_fn, i0, i1, num_levels=5, iters_per_level=5, lam_smooth=0.08, projection_fn=proj_fn
        )

        axes[r, 0].imshow(i0[0].detach().cpu().permute(1, 2, 0).numpy())
        axes[r, 0].set_title("DAVIS Val Frame 0")
        axes[r, 1].imshow(flow_to_rgb(tr_raw.flow[0]))
        axes[r, 1].set_title(f"NeDO v2 Flow (5 it)")
        axes[r, 2].imshow(residual_to_rgb(i0[0], i1[0], tr_raw.flow[0]))
        axes[r, 2].set_title("Warped Residual |I1(x+u)-I0|")
        axes[r, 3].imshow(jacobian_foldover_rgb(tr_raw.flow[0]))
        axes[r, 3].set_title(f"Raw Fold-overs: {foldover_pct(tr_raw.flow):.2f}%")
        axes[r, 4].imshow(jacobian_foldover_rgb(tr_dat.flow[0]))
        axes[r, 4].set_title(f"Interleaved DAT: {foldover_pct(tr_dat.flow):.2f}%")
        for c in range(5):
            axes[r, c].axis("off")

    fig.suptitle("DAVIS 2017 Val (Real 480p Video): NeDO-Flow v2 + Interleaved Diffeomorphic Truncation", fontsize=13)
    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def benchmark_compile_speed(
    model: NeDOFlowOptimizer,
    energy_fn: VariationalFlowEnergy,
    device: torch.device,
    sched: tuple = (12, 10, 8, 6, 4, 3),
) -> None:
    print(f"\n=== Speed Benchmark: Eager vs torch.compile (RTX 5090, 6 levels {sched}) ===")
    for label, hw in [("480p (480x854)", (480, 854)), ("Sintel (436x1024)", (436, 1024)), ("1080p (1080x1920)", (1080, 1920))]:
        i0 = torch.rand((1, 3, hw[0], hw[1]), device=device)
        i1 = torch.rand((1, 3, hw[0], hw[1]), device=device)

        model._compiled_core = None
        model.solve_pyramid(energy_fn, i0, i1, num_levels=len(sched), iters_per_level=sched)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(8):
            model.solve_pyramid(energy_fn, i0, i1, num_levels=len(sched), iters_per_level=sched)
        torch.cuda.synchronize()
        ms_eager = (time.perf_counter() - t0) * 1000.0 / 8.0

        model.compile_core(mode="default")
        model.solve_pyramid(energy_fn, i0, i1, num_levels=len(sched), iters_per_level=sched)
        model.solve_pyramid(energy_fn, i0, i1, num_levels=len(sched), iters_per_level=sched)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(12):
            model.solve_pyramid(energy_fn, i0, i1, num_levels=len(sched), iters_per_level=sched)
        torch.cuda.synchronize()
        ms_comp = (time.perf_counter() - t0) * 1000.0 / 12.0

        print(
            f"  {label:18s} | Eager: {ms_eager:6.2f} ms ({1000.0/ms_eager:5.1f} FPS) | "
            f"torch.compile: {ms_comp:6.2f} ms ({1000.0/ms_comp:5.1f} FPS) | "
            f"Speedup: {ms_eager/ms_comp:.2f}x"
        )
    model._compiled_core = None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=str(ROOT / "outputs" / "nedo_flow_v3_ckpt.pt"))
    parser.add_argument("--tag", type=str, default="v3")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "outputs"))
    args = parser.parse_args()

    device = pick_best_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vtag = args.tag

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    if ckpt.get("model_class") == "NeDOUNetOptimizer":
        model = NeDOUNetOptimizer(**ckpt["config"]).to(device).eval()
    else:
        model = NeDOFlowOptimizer(**ckpt["config"]).to(device).eval()
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded NeDO-Flow {vtag} ({model.num_parameters():,} params) on {torch.cuda.get_device_name(device)}")

    energy_fn = VariationalFlowEnergy(lam_smooth=0.08, alpha_grad=0.5)
    sched_5 = (10, 8, 6, 5, 3)
    sched_6 = (12, 10, 8, 6, 4, 2)

    # 1) Synthetic moving-object check (compare sharp oval vs v1 & v2!)
    torch.manual_seed(2026)
    s0, s1, sgt = generate_synthetic_batch(
        batch_size=4, h=256, w=256, max_disp=12.0, with_moving_object=True, device=device
    )
    tr_syn = model.solve_pyramid(
        energy_fn, s0, s1, num_levels=5, iters_per_level=sched_5, lam_smooth=0.1, record_finest_trace=True
    )
    syn_epe = float(torch.linalg.norm(tr_syn.flow[:, :, 16:-16, 16:-16] - sgt[:, :, 16:-16, 16:-16], dim=1).mean().item())
    print(f"\n=== Synthetic Moving-Object Zero-Shot Check (Trained ONLY on Real DAVIS) ===")
    print(f"  NeDO-Flow {vtag}: G={tr_syn.energies[-1]:.5f} | EPE={syn_epe:.3f} px | fold={foldover_pct(tr_syn.flow):.2f}%")
    save_iteration_strip(
        s0[0], s1[0], tr_syn.step_flows, out_dir / f"{vtag}_synthetic_iter_strip.png", flow_gt=sgt[0],
        title=f"NeDO-Flow {vtag} (Trained on Real DAVIS 2017) — Zero-Shot Synthetic Moving Object",
    )

    # 2) Real benchmarks: MPI Sintel Clean, MPI Sintel Final, KITTI 2015
    eval_dir = ROOT / "data" / "dinoflow" / "eval"
    eval_parquet_benchmark(
        "MPI Sintel Clean",
        eval_dir / "sintel-clean-00000.parquet",
        model, energy_fn, device, max_samples=24, num_levels=6, coarse_heavy_sched=sched_6, lam_smooth=0.08,
        save_vis_path=out_dir / f"{vtag}_sintel_clean.png", version_tag=vtag,
    )
    eval_parquet_benchmark(
        "MPI Sintel Final",
        eval_dir / "sintel-final-00000.parquet",
        model, energy_fn, device, max_samples=24, num_levels=6, coarse_heavy_sched=sched_6, lam_smooth=0.08,
        save_vis_path=out_dir / f"{vtag}_sintel_final.png", version_tag=vtag,
    )
    eval_parquet_benchmark(
        "KITTI 2015",
        eval_dir / "kitti2015-00000.parquet",
        model, energy_fn, device, max_samples=20, num_levels=6, coarse_heavy_sched=sched_6, lam_smooth=0.08,
        save_vis_path=out_dir / f"{vtag}_kitti2015.png", version_tag=vtag,
    )

    # 3) Real DAVIS 2017 Val 480p visual showcase
    save_davis_visuals(ROOT / "data" / "DAVIS", model, energy_fn, device, out_dir / f"{vtag}_davis_val.png")

    # 4) Eager vs torch.compile speed benchmark
    benchmark_compile_speed(model, energy_fn, device, sched=sched_6)

    print(f"\nAll {vtag} visuals saved to {out_dir}/ — hit Refresh in your browser!")


if __name__ == "__main__":
    main()
