# NeDO-Flow-Solver

**Curvature-Guided Learned Neural ODE Solvers & Physics-Preserving MoE-Hybrid Acceleration for Frontier Flow-Matching Video DiTs (`1.3B`–`33B`)**

> **Core Thesis:** Acceleration of frontier flow-matching video diffusion transformers (`Wan2.1-1.3B`, `Wan2.2-5B`, `Wan2.2-I2V-A14B` Dual-Expert MoE, `MiniMax-H3 33B INT8` Omni) is governed by a single measurable geometric invariant—**global trajectory curvature ($\mathcal{K}_{\text{total}}$)**—split into low-frequency motion curvature ($\mathcal{K}_{\text{LF}}$) and high-frequency appearance curvature ($\mathcal{K}_{\text{HF}}$).

<p align="center">
  <img src="outputs/granularity_curvature_frontier.png" alt="Global Granularity-Curvature Frontier across 5 frontier video backbones" width="96%" />
</p>

---

## Key Findings & Contributions

1. **Global Curvature Fingerprint & Granularity–Curvature Frontier (`C17`):**
   - Measuring tortuosity ($\tau$), straightness deviation ($S_{\text{rel}}$), and integrated turning curvature ($\mathcal{K}_{\text{total}}$) across 5 backbones reveals a clear ordering:
     `Wan2.2-5B` ($\mathcal{K}=10.36$) > `Wan2.1-1.3B` ($\mathcal{K}=9.15$) > `Wan2.2-A14B` ($\mathcal{K}=6.80\text{–}7.18$, `64.7%` in $\mathcal{K}_{\text{HF}}$ + sharp MoE boundary kink at $\sigma=0.900$) > `MiniMax-H3 33B INT8` ($\mathcal{K}=2.68$, `2.6×` straighter) >> `Wan2.2-A14B + LightX2V Lightning LoRA` ($\mathcal{K}=0.47$, **`14.5×` curvature collapse**).
2. **Stable Frozen-Backbone Neural ODE Solvers (`NeDO-Solver v2.1` & `NeDO-Omni v2`, `C2–C8`):**
   - Tiny (`46K` In-Span / `7.52M` Full, `<0.06%` backbone size) solvers with **1-bit MoE expert-switch gating**, **multiplicative scale stabilization** (`s_global ∈ [0.98, 1.00]`, `6×–8×` lower `d_raw_max`), and **multi-bucket aspect-ratio training** (`16:9`, `9:16`, `1:1`, `65f`) deliver `+1.0–3.9 dB` gains and collapse rescue with **zero DiT weight updates**.
   - On 33B `MiniMax-H3 INT8`, cross-modal **`NeDO-Omni v2` (`9.41M`, `7.8 ms/step` BF16)** cuts zero-shot 512p video RMSE by `−36.5%` (`+3.04 dB`) and stereo audio RMSE by `−32.7%`.
3. **Lossless BF16 Runtime LoRA Adapter for FP8 MoEs (`C16`):**
   - Offline FP8 re-quantization noise (`2.59%`) is **`38×` larger** than the LightX2V LoRA weight delta (`0.068%`). Attaching lossless BF16 runtime residual adapters onto `FP8ScaledLinear` (`0.7s` attach, `0.61 GB`) restores crisp 4-step sampling (`LapVar 165 → 223`) alongside lazy single-expert streaming (`<15 GB` host RAM on 16 GB GPUs).
4. **Zero-Training Calibrated MoE Hybrid (`NeDO v2.1` High → Lightning LoRA Low, `C19–C20`):**
   - **High-Noise (`σ: 1.00 → 0.90`, `3–4` steps, `CFG=3.5`):** Undistilled `NeDO v2.1` preserves curved 3D turning geometry (avoiding 4-step DMD turning deformation corroborated by *DyMD*, *Phased DMD*, *TMD*, and *PhysDMD*) and achieves **`2.3×` higher optical-flow correlation** vs. Full Lightning.
   - **Low-Noise (`σ: 0.90 → 0.00`, `2` steps, `CFG=1.0`):** Lossless BF16 Lightning LoRA at unconfounded calibrated **`strength = 0.75`** (`UniPC ≈ Euler`) cuts `65f` excess motion by `−9.1%`, beats Full Lightning on `65f` smoothness (`Jerk 2.09 vs 2.29`, `Warp 3.52 vs 3.67`), improves `lab-coat 17f` `+1.21 dB` / `−0.070 VGG`, and hits natural **`1.005×` Teacher sharpness** at `8–10 NFEs`.
5. **Honest Negative Results (`C4, C9, C12, C18`):**
   - Single-bucket landscape training fails zero-shot `9:16` vertical transfer (fixed by multi-bucket training or `46K InSpan`).
   - 0-NFE post-ODE `NeDOLatentInnerRefiner` regressed `11/11` PSNR & `10/11` VGG on Wan2.2 and was dropped.
   - Stacking external learned ODE solvers below $\mathcal{K} < 1$ (`NeDO-Lightning`) yields diminishing perceptual returns, and we observed **no evidence** that a full-precision external solver recovers FP8/INT8 quantization precision loss (compatible only).

<p align="center">
  <img src="outputs/hybrid_physics_sharpness_analysis.png" alt="Zero-Training Hybrid Physics Fidelity and Natural Sharpness Analysis" width="96%" />
</p>

---

## Practical 3-Regime Decision Rule

| Curvature Regime | Backbone Example | Recommended Pipeline | NFEs |
| :--- | :--- | :--- | :-: |
| **High Curvature ($\mathcal{K} \approx 7\text{–}10$)** | Undistilled `Wan2.1`, `Wan2.2-5B`, `Wan2.2-A14B` | Multi-bucket `NeDO-Solver v2.1` (`46K InSpan` for OOD) | `12–16` |
| **Ultra-Straight Distilled ($\mathcal{K} < 1$)** | `Wan2.2-A14B + LightX2V` (fast drafts / linear motion) | `Full Lightning 4st UniPC` (lossless BF16 adapter; skip learned solver) | `4` |
| **3D Turns / Hero Physics on MoE DiTs** | `Wan2.2-A14B` Dual-Expert MoE | **Calibrated Hybrid:** `4` High `NeDO v2.1` (`CFG=3.5`) → `2` Low `Lightning s=0.75` (`CFG=1.0`) | `10` |

---

## Repository Structure

```text
nedo-flow-solver/
├── nedo_flow/             # Stage 1: Variational Optical-Flow NeDO (92K) + DAT projection
├── nedo_diff/             # Core solvers (v1, v2.1, Omni v2), FP8+BF16 LoRA & MiniMax-H3 engines, prompt cache
├── studio_app/            # Optional local interactive web Studio (server.py + index.html; runtime dirs gitignored)
├── scripts/               # Data collection (DAVIS-only), training, controlled validation, curvature plots & :8088 dashboard
├── outputs/               # All 21 verified DAVIS/synthetic benchmark JSONs + 15 curated paper figures
└── docs/
    ├── paper_outline.md         # Publication blueprint, C1-C20 Claims-Evidence Matrix & 27 verified references
    ├── nedo_video_research.md   # Full technical research log, equations, ablations & literature survey
    └── DATASET_CARD.md          # Schema & companion Hugging Face Hub packaging guide (checkpoints + trajectories)
```

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Launch the interactive Research Explainer & Paper Proposal Dashboard (CPU-only, :8088)
python3 scripts/view_outputs.py
# Open http://localhost:8088  and  http://localhost:8088/paper-proposal

# 2. Launch the optional local Video Studio UI (:8089, e.g. on GPU 0)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python3 studio_app/server.py

# 3. Reproduce Global Curvature Fingerprint & Granularity Frontier plots (CPU)
python3 scripts/compute_curvature_stats_cpu.py
python3 scripts/plot_granularity_1_to_40.py
```

### Documentation & Companion Data
- **Paper Proposal & Claims Matrix (C1–C20):** [`docs/paper_outline.md`](docs/paper_outline.md)
- **Full Technical Design Document:** [`docs/nedo_video_research.md`](docs/nedo_video_research.md)
- **Checkpoints & Generated Trajectory Dataset Card:** [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md)

*Privacy note: All code, metrics, figures, and benchmark JSONs in this repository are strictly derived from public benchmarks (DAVIS 2017, Sintel, KITTI, and procedural synthetic scenes). Local runtime directories (`studio/`, `cache/`) and upstream model weights (`models/`) are excluded via `.gitignore`.*
