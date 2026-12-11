# NeDO-Flow-Solver

**Drop-in learned neural ODE solvers, lossless BF16 FP8-LoRA adapters, and a physics-preserving MoE Hybrid pipeline for fast video generation (`Wan2.1`, `Wan2.2-5B`, `Wan2.2-I2V-A14B`, and `MiniMax-H3 33B`).**

---

## 1. What Is `NeDO-Flow-Solver` (and Why Is It Better)?

Modern flow-matching video models (`Wan2.2-I2V-A14B`, `MiniMax-H3 33B`) generate video by following a curved denoising path from pure noise ($\sigma = 1.0$) to a clean video ($\sigma = 0.0$). Today, practitioners are stuck between two frustrating extremes:

1. **Classical solvers (`UniPC` / `Euler`) on the base model** give great physics and natural 3D motion, **but need 30–50 steps (`60–100 NFEs`)**. Cutting them down to 6–8 steps causes motion collapse, flickering, and smeared faces.
2. **4-step distilled LoRAs (`LightX2V / Wan2.2-Lightning`)** are blazing fast (`4 NFEs`, `CFG = 1.0`), **but aggressively straighten the denoising path (`14.5×` lower curvature)**—which often causes over-zoomed framing, sluggish/stiff momentum, and **deformed limbs when subjects make complex 3D turns**.

**`NeDO-Flow-Solver` gives you the missing middle—without modifying a single weight of your base video DiT:**

- **How it beats `UniPC` / `Euler` (in plain language):** Classical solvers only take a fixed mathematical weighted average of the last 1–2 velocity steps. Our tiny learned solver (**`46K` to `7.5M` params — `< 0.06%` of a 14B DiT, `< 15 ms/step`**) looks at the last 3 velocity steps *and* the 3D spatial-temporal video latent, learns where the trajectory bends, automatically resets stale momentum when Wan2.2 switches between its High-Noise and Low-Noise experts at $\sigma = 0.900$, and corrects truncation error at **zero extra DiT forward passes**. Result: **`3×–6×` fewer steps** with **higher sharpness and fewer collapses** (`+1.0–3.9 dB` over `UniPC 8st`).
- **How it pairs with a `Lightning` LoRA (MoE Hybrid):** On `Wan2.2-I2V-A14B` (which splits High-Noise motion `σ: 1.0 → 0.90` from Low-Noise texture `σ: 0.90 → 0.0`), you can run **Undistilled `NeDO v2.1` on High-Noise (`CFG = 3.5`)** to keep natural 3D turning physics and negative-prompt control, then hand off at `σ = 0.900` to **Low-Noise `Lightning LoRA` (`strength = 0.75, CFG = 1.0`)** for fast, natural **`1.005×` Teacher sharpness** at just **`8–10 NFEs`** (`8×–10×` fewer NFEs than the 40-step Teacher).
- **Honest scope boundary (when NOT to use a learned solver):** If you are already running a **Full 4-step Lightning LoRA** on both High and Low experts, the trajectory is already nearly a straight line ($\mathcal{K} < 1$). Our benchmarks show stacking an external learned ODE solver on top of Full Lightning gives diminishing returns—use plain `UniPC`/`Euler 4st` for ultra-fast drafts, and use **`NeDO v2.1` Standalone** or **MoE Hybrid** when you care about natural framing, undistilled fidelity, or 3D turning physics.

| Mode | High-Noise (`σ: 1.0→0.90`) | Low-Noise (`σ: 0.90→0.0`) | NFEs | Best For |
| :--- | :--- | :--- | :-: | :--- |
| **Full Lightning 4st** | Lightning LoRA + `UniPC` (`2st`, `CFG=1.0`) | Lightning LoRA + `UniPC` (`2st`, `CFG=1.0`) | `4` | Ultra-fast drafts & simple linear motion |
| **Hybrid `NeDO` + `LTX` (Recommended Hero)** | **Undistilled `NeDO v2.1` (`4st`, `CFG=3.5`)** | **Lightning LoRA `s=0.75` + `UniPC` (`2st`, `CFG=1.0`)** | **`10`** | **Natural framing, smooth 3D turns, `2.3×` better optical-flow fidelity, crisp faces** |
| **Standalone `NeDO v2.1` (No LoRA)** | **Undistilled `NeDO v2.1` (`3st`, `CFG=3.5`)** | **Undistilled `NeDO v2.1` (`5st`, `CFG=3.5`)** | `16` | Pure undistilled Teacher faithfulness (`+1.0–2.4 dB` over `UniPC 8st`, zero LoRA drift) |
| **Standalone `NeDO-Omni v2` (`MiniMax-H3`)** | **Joint Video + Stereo Audio (`6–8st`, `CFG=1.0`)** | *(Single-backbone 33B INT8 Omni)* | `6–8` | Joint video + 32 kHz stereo audio (`−36.5%` vRMSE / `−32.7%` aRMSE at 512p) |

---

## 2. Quickstart: Try It Right Away

### Install
```bash
git clone https://github.com/UllasSankhla/nedo-flow-solver.git
cd nedo-flow-solver
pip install -r requirements.txt
```

> **Weights & Checkpoints:** Pretrained base models (`Wan2.1`, `Wan2.2-A14B FP8`, `LightX2V`, `MiniMax-H3`) go under `models/` and our tiny `NeDO` solver `.pt` checkpoints (`0.18 MB`–`36 MB`) go under `checkpoints/` (see [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md)).

### Option A: Launch the Interactive Video Studio Web UI (`:8089`)
The easiest way to test **Standalone `NeDO v2.1`**, **Hybrid (`NeDO` High → `Lightning` Low)**, **Full Lightning**, and **MiniMax-H3** side-by-side—even on a **16 GB GPU (RTX 4080)** thanks to automatic lazy single-expert streaming and tail-block offloading:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python3 studio_app/server.py
# Open http://localhost:8089
```

Inside the UI you can:
- Switch live between **Full Lightning**, **Hybrid (`NeDO v2.1` High → `Lightning` Low)**, and **Non-Hybrid Undistilled (`NeDO v2.1 Full` / `46K InSpan` / `UniPC` / `Euler`)**.
- Tune **High-Noise Steps (`3 / 4 / 5 / 6`)** and **Low-Noise LoRA Strength (`0.75` sweet spot vs. `1.00`)** live in Hybrid mode.
- Generate multi-segment clips (`> 4s`) using our non-repeating clause-boundary prompt splitter with background continuity locking.

---

## 3. How to Use `NeDO-Solver` in Python

### Pattern 1: Standalone Drop-In ODE Solver (Undistilled `Wan2.2-A14B`, Zero LoRA)
Replace your `UniPC`/`Euler` stepping loop with `NeDODualExpertODESolverV2`. It handles both experts (`expert_id = 0` for High-Noise `σ ≥ 0.900`, `expert_id = 1` for Low-Noise `σ < 0.900`) and automatically gates stale momentum across the MoE switch:

```python
import torch
from nedo_diff.ode_solver_v2 import NeDODualExpertODESolverV2, SolverHistoryV2

# 1. Load tiny 7.52M Full solver (or 46K universal OOD-safe InSpan solver)
ckpt = torch.load("checkpoints/nedo_solver_v21_wan22_full_offline.pt", map_location="cpu", weights_only=False)
solver = NeDODualExpertODESolverV2(**ckpt["model_kwargs"]).to("cuda").eval()
solver.load_state_dict(ckpt["state_dict"], strict=True)

sigmas = solver.sigma_sched.get_sigmas().to("cuda", dtype=torch.float32)  # 8 learned steps: 1.0 -> 0.0
z_t = z_init.clone()
hist = SolverHistoryV2()

with torch.no_grad():
    for k in range(len(sigmas) - 1):
        s_cur, s_nxt = sigmas[k], sigmas[k + 1]
        is_low = float(s_cur.item()) < 0.900
        # Run your frozen Wan2.2 High-Noise (is_low=False) or Low-Noise (is_low=True) DiT
        v_cond, v_uncond = predict_cfg_pair(z_t, timestep=s_cur * 1000.0, is_low_expert=is_low)

        eid = torch.tensor([1.0 if is_low else 0.0], device="cuda", dtype=torch.float32)
        z_t, v_eff, sg_new, v_cfg = solver.step_velocity(
            z_t=z_t, v_cond=v_cond, v_uncond=v_uncond,
            sigma=s_cur.view(1), sigma_next=s_nxt.view(1),
            expert_id=eid, guidance_scale=3.5,
            v_hist=hist.v_hist, veff_hist=hist.veff_hist,
            h_hist=hist.h_hist, eid_hist=hist.eid_hist,
            scale_global_prev=hist.scale_global,
        )
        hist.push(v_cfg, v_eff, float((s_cur - s_nxt).clamp(min=1e-5).item()), int(is_low), sg_new, max_his=3)
```

- Use **`nedo_solver_v21_wan22_full_offline.pt` (`7.52M`, `28.8 MB`)** for natural `16:9` / `9:16` video.
- Use **`nedo_solver_v21_wan22_inspan.pt` (`46K`, `0.18 MB`)** for strictly pointwise, aspect-ratio/domain-agnostic OOD scenes.

---

### Pattern 2: High/Low MoE Hybrid with a `Lightning (LightX2V)` LoRA
Keep the **High-Noise** expert undistilled with **`NeDO v2.1` (`4` steps, `CFG = 3.5`)** for natural 3D turning physics, then hand off at `σ = 0.900` to the **Low-Noise** expert with our **lossless BF16 runtime Lightning LoRA (`strength = 0.75`, `2` steps, `CFG = 1.0`)**:

> **Critical FP8 Warning:** Do **NOT** merge a `LightX2V` LoRA into FP8 weights offline and re-quantize! We measured FP8 re-quantization noise (`2.59%`) to be **`38×` larger** than the LoRA weight delta (`0.068%`), which destroys 4-step quality. Always attach the LoRA at runtime in BF16 via `attach_lora_to_fp8_expert` (`~0.7s`, `0.61 GB`).

```python
import numpy as np
import torch
from diffusers import UniPCMultistepScheduler
from nedo_diff.ode_solver_v2 import NeDODualExpertODESolverV2, SolverHistoryV2
from nedo_diff.wan22_a14b_fp8_engine import load_wan22_a14b_fp8_expert, attach_lora_to_fp8_expert

# --- Stage 1: High-Noise (Undistilled, CFG=3.5, 4 steps -> sigma=0.900) ---
expert_hi = load_wan22_a14b_fp8_expert("models/.../wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", device="cuda")
ckpt = torch.load("checkpoints/nedo_solver_v21_wan22_full_offline.pt", map_location="cpu", weights_only=False)
v21 = NeDODualExpertODESolverV2(**ckpt["model_kwargs"]).to("cuda").eval()
v21.load_state_dict(ckpt["state_dict"], strict=True)

# 4 flow-shifted (shift=5.0) High-Noise steps: [1.000, 0.981, 0.958, 0.932, 0.900]
t_end = 0.900 / (5.0 - 4.0 * 0.900)
hi_sigs = [(5.0 * t) / (1.0 + 4.0 * t) for t in np.linspace(1.0, t_end, 5)]
hi_sigs[0], hi_sigs[-1] = 1.0, 0.900

z_t = z_init.clone()
hist = SolverHistoryV2()
with torch.no_grad():
    for k in range(4):
        s_cur = torch.tensor([hi_sigs[k]], device="cuda", dtype=torch.float32)
        s_nxt = torch.tensor([hi_sigs[k + 1]], device="cuda", dtype=torch.float32)
        vc, vu = run_cfg(expert_hi, z_t, cond_20ch, float(s_cur.item() * 1000.0), prompt_emb, neg_emb)
        z_t, v_eff, sg, v_cfg = v21.step_velocity(
            z_t=z_t, v_cond=vc, v_uncond=vu, sigma=s_cur, sigma_next=s_nxt,
            expert_id=torch.zeros((1,), device="cuda"), guidance_scale=3.5,
            v_hist=hist.v_hist, veff_hist=hist.veff_hist, h_hist=hist.h_hist,
            eid_hist=hist.eid_hist, scale_global_prev=hist.scale_global,
        )
        hist.push(v_cfg, v_eff, float((s_cur - s_nxt).item()), 0, sg, max_his=3)

# --- Stage 2: Low-Noise (Lossless BF16 Lightning LoRA s=0.75, CFG=1.0, 2 steps) ---
expert_lo = load_wan22_a14b_fp8_expert("models/.../wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", device="cuda")
attach_lora_to_fp8_expert(expert_lo, "models/.../low_noise_model.safetensors", strength=0.75)

# 2 Low-Noise steps [0.900 -> 0.650 -> 0.000] at CFG=1.0 (1 NFE/step; Euler and UniPC perform identically here)
lo_sigs = [0.900, 0.650, 0.0]
with torch.no_grad():
    for k in range(2):
        vc = run_1nfe(expert_lo, z_t, cond_20ch, lo_sigs[k] * 1000.0, prompt_emb)
        z_t = z_t + (lo_sigs[k + 1] - lo_sigs[k]) * vc.float()
```

*(See `studio_app/server.py` and `scripts/test_hybrid_unconfounded_low_only.py` for the full end-to-end implementation including VAE encoding/decoding and 16 GB block offloading.)*

---

## 4. Other Reusable Tools & Research Code Included in This Repo

Beyond the solvers themselves, this repository includes standalone diagnostic, profiling, evaluation, and training utilities that we built for the paper—useful on **any** flow-matching video model:

### A. Global Trajectory Curvature & Granularity–Curvature Frontier
Measure how "curvy" any video flow model is ($\tau$, $S_{\text{rel}}$, $\mathcal{K}_{\text{total}}$, $\mathcal{K}_{\text{LF}} / \mathcal{K}_{\text{HF}}$) and compare its high-frequency detail ($E_{\text{HF}}$) against its 3D VAE ceiling before deciding whether a learned ODE solver or distillation LoRA is worth training:
- `scripts/compute_curvature_stats_cpu.py` — CPU-only curvature fingerprint across saved trajectories (`outputs/global_curvature_stats_cpu.json`).
- `scripts/build_granularity_curvature_frontier.py` — Measures the 3D VAE encode-decode ceiling, radial 2D-FFT spectral granularity, and generates the 4-panel frontier figure (`outputs/granularity_curvature_frontier.png`).
- `scripts/plot_granularity_1_to_40.py` — Plots Granularity achieved vs. Travel Cost (NFEs & $\mathcal{K}$) across `1, 2, 4, 8, 16, 40` steps (`outputs/granularity_vs_travel_cost_1_to_40.png`).

<p align="center">
  <img src="outputs/granularity_curvature_frontier.png" alt="Global Granularity-Curvature Frontier across 5 video models" width="96%" />
</p>

### B. Artifact-Sensitive Video Evaluation & Optical-Flow Physics Audit
Standard MSE/PSNR hides Frame-16 smearing, horizontal banding, and L2 blur bias. Our evaluation harness gates every run with `Min-PSNR`, `Last-Half PSNR`, `VGG-16 Perceptual`, `2D-FFT Horizontal Banding`, `Laplacian Sharpness Retention (shRet)`, `Radial PSD E_HF`, plus Farneback optical-flow physics (`Flow-Corr vs. Teacher`, `Flow-Jerk`, `Bidirectional Warp-Err`):
- `scripts/validate_wan22_v21_4080.py` — 10-case multi-bucket (`16:9`, `9:16`, `1:1`, `65f`, OOD) benchmark suite.
- `scripts/analyze_hybrid_physics_4080.py` — Optical-flow physics & natural sharpness audit (`outputs/hybrid_physics_sharpness_analysis.png`).
- `scripts/test_hybrid_unconfounded_low_only.py` — Unconfounded `High CFG=3.5` fixed, Low-Noise LoRA strength & `UniPC` vs. `Euler` sweep.
- `scripts/phaseA_lightning_validation_4080.py` — Headroom step sweep (`3, 4, 6, 8, 12` steps) on lossless BF16 Lightning LoRA.

<p align="center">
  <img src="outputs/hybrid_physics_sharpness_analysis.png" alt="Hybrid Physics Fidelity and Natural Sharpness Analysis" width="96%" />
</p>

### C. Systems & Memory Utilities (`nedo_diff/`)
- **Lossless BF16 Runtime LoRA Adapter + FP8 Engine** (`nedo_diff/wan22_a14b_fp8_engine.py`): Exact runtime BF16 residual LoRA injection on `FP8ScaledLinear` + dynamic tail-block CPU offload for 16 GB GPUs.
- **Persistent SHA-256 Prompt & VL Cache** (`nedo_diff/prompt_cache.py`): Caches UMT5-XXL (`~27s → 0.002s`) and Qwen3-VL-32B (`~10.5s → 0.002s`) embeddings on disk across runs.
- **Joint Video + Stereo Audio Engine (`MiniMax-H3 33B INT8`)** (`nedo_diff/minimax_h3_engine.py`, `nedo_diff/ode_solver_omni_v2.py`): Cross-modal 3D-video ↔ 1D-audio solver (`7.8 ms/step` in BF16).

### D. Trajectory Collectors & Solver Trainers (`scripts/`)
Train your own solver from ~50–80 teacher trajectories with zero DiT backprop:
- `scripts/collect_wan22_multibucket_4080.py` & `scripts/train_wan22_v21_multibucket_4080.py` — Multi-bucket (`16:9`, `9:16`, `1:1`, `65f`) offline + on-policy DAgger training for `NeDO-Solver v2.1` (`Full 7.52M` and `InSpan 46K`).
- `scripts/run_minimax_h3_v2_pipeline.py` — Joint video + stereo audio training pipeline for `NeDO-Omni v2`.
- `scripts/collect_lightning_trajs_4080.py` & `scripts/train_nedo_lightning_4080.py` — Dedicated 1-NFE `NeDO-Lightning` study scripts.

### E. Interactive Research Explainer & Paper Proposal Dashboard (`:8088`)
Browse every benchmark table, equation, visual comparison strip, and the live **Paper Proposal & C1–C20 Claims Matrix** in a single CPU-only web dashboard:
```bash
python3 scripts/view_outputs.py
# Open http://localhost:8088  and  http://localhost:8088/paper-proposal
```

### F. Stage 1 & Stage 2 NeDO Foundations (`nedo_flow/`, `nedo_diff/`)
- `nedo_flow/` — Stage 1 unsupervised 2D variational optical-flow optimizer (`92K` params) with exact closed-form DAT diffeomorphic projection (`0.00%` fold-overs, `2.8×` faster than Adam).
- `nedo_diff/video_optimizer.py` & `nedo_diff/latent_energy.py` — Stage 2 inner-loop 3D latent proximal guidance optimizer (`93K` params).

---

## 5. Repository Map & Documentation

```text
nedo-flow-solver/
├── nedo_diff/             # Core ODE solvers (v1, v2.1, Omni v2), FP8+BF16 LoRA & MiniMax-H3 engines, prompt cache
├── nedo_flow/             # Stage 1 variational optical-flow NeDO (92K) + DAT projection
├── studio_app/            # Interactive local Web Studio (:8089) for side-by-side generation
├── scripts/               # Curvature analysis, artifact-sensitive evals, collectors, trainers & :8088 dashboard
├── outputs/               # All 21 verified DAVIS/synthetic benchmark JSONs + 15 curated paper figures
└── docs/
    ├── paper_outline.md         # Full paper proposal, C1-C20 Claims-Evidence Matrix & 27 verified references
    ├── nedo_video_research.md   # Detailed technical research log, math derivations, ablations & literature survey
    └── DATASET_CARD.md          # Checkpoints & companion Hugging Face trajectory datasets
```

- **Paper Proposal & Claims Matrix (C1–C20):** [`docs/paper_outline.md`](docs/paper_outline.md)
- **Full Technical Research Document:** [`docs/nedo_video_research.md`](docs/nedo_video_research.md)
- **Checkpoints & Trajectory Dataset Card:** [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md)
- **Companion Hugging Face Repo (Checkpoints, Trajectories & Visual Gallery):** [`PancakeRobot/nedo-flow-solver`](https://huggingface.co/PancakeRobot/nedo-flow-solver)

---

## 6. License

This repository's code and trained `NeDO-Flow-Solver` checkpoints are released under the **[Apache License 2.0](LICENSE)** (`Copyright 2026 Ullas Sankhla`). Upstream base models (`Wan2.1`, `Wan2.2`, `LightX2V`, `MiniMax-H3`) and external benchmark datasets (`DAVIS 2017`, `MPI Sintel`, `KITTI`) remain subject to their respective original licenses.

*Privacy note: All code, metrics, figures, and benchmark JSONs in this repository are derived strictly from public datasets (DAVIS 2017, MPI Sintel, KITTI, and procedural synthetic scenes). Local runtime directories (`studio/`, `cache/`) and upstream model weights (`models/`) are excluded via `.gitignore`.*
