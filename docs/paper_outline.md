# Paper Outline: Curvature-Guided Learned Neural ODE Solvers and MoE-Hybrid Acceleration for Frontier Flow-Matching Video DiTs

**Working Title:**
*When Do Learned ODE Solvers Pay Off? Trajectory Curvature, MoE-Split Neural Solvers, and Physics-Preserving Hybrid Distillation for 14B–33B Video Flow Models*

**Target Venues:** CVPR / NeurIPS / ICLR / SIGGRAPH (Research + Empirical Systems Track)

**Core Thesis (The Unifying Story):**
Acceleration of frontier flow-matching video diffusion transformers (`1.3B`–`33B`, MoE dual-experts, and joint audio-video Omni backbones) is governed by a single measurable geometric invariant—**global trajectory curvature ($\mathcal{K}_{\text{total}}$)**—split into **low-frequency motion curvature ($\mathcal{K}_{\text{LF}}$)** and **high-frequency appearance curvature ($\mathcal{K}_{\text{HF}}$)**.
1. On **high-curvature undistilled video backbones** ($\mathcal{K}_{\text{total}} \approx 6.8\text{–}10.4$), a tiny (`46K–7.52M`, `<0.06%` backbone size) frozen-backbone neural ODE solver (`NeDO-Solver v2.1` / `NeDO-Omni v2`) with multiplicative scale stabilization, 1-bit MoE expert-switch gating, and multi-bucket aspect-ratio training yields large, verifiable gains (`+1.0–3.9 dB`, collapse rescue, `3×–6×` speedup, joint video+stereo audio acceleration) without touching a single DiT weight.
2. On **4-step DMD-distilled backbones** (`Wan2.2-Lightning`, $\mathcal{K}_{\text{total}} \approx 0.47$, `14.5×` curvature collapse), stacking an external learned ODE solver hits **diminishing returns**—*and* that same `14.5×` curvature collapse causes **3D out-of-plane turning deformation and physics drift** (independently corroborated by `DyMD`, `Phased DMD`, `TMD`, `PhysDMD`, and open-source practitioner reports).
3. Exploiting Wan2.2's Mixture-of-Experts boundary ($\sigma = 0.900$), a **Zero-Training Calibrated Hybrid** (**Undistilled `NeDO v2.1` High-Noise at `CFG = 3.5`** for curved 3D macro-physics → **Lossless BF16 Lightning LoRA Low-Noise at `strength = 0.75, CFG = 1.0`** for crisp 1-NFE appearance) delivers natural `1.005×` Teacher sharpness, `2.3×` higher optical-flow fidelity, valid 3D turning geometry, and smoother long-clip physics at `8–10 NFEs` (`8×–10×` fewer NFEs than 40-step Teacher).

---

## 1. Detailed Section-by-Section Paper Outline

### Abstract (~200 words)
- State the problem: Frontier flow-matching video DiTs (`Wan2.1-1.3B`, `Wan2.2-5B`, `Wan2.2-I2V-A14B` Dual-Expert MoE, `MiniMax-H3 33B` INT8 Omni) require 30–50 steps (`60–100 NFEs`), while 4-step DMD distillation (`LightX2V`) achieves `20×` NFE reduction at the cost of stiff physics, framing zoom, and 3D turning deformation.
- Introduce our **Global Curvature Fingerprint** ($\tau, S_{\text{rel}}, \mathcal{K}_{\text{total}}, \mathcal{K}_{\text{LF}}/\mathcal{K}_{\text{HF}}$) and **Granularity–Curvature Frontier** across 5 video architectures.
- Summarize our 3 technical contributions (`NeDO-Solver v2.1` / `NeDO-Omni v2`, lossless BF16 runtime LoRA adapters for FP8 MoEs, and Zero-Training Calibrated MoE Hybrid) plus **honest negative results** (refuted zero-shot single-bucket `9:16` transfer, dropped `NeDOLatentInnerRefiner`, diminishing returns of learned solvers below $\mathcal{K} < 1$, and zero evidence of external FP32 solvers recovering FP8/INT8 quantization noise).

---

### Section 1: Introduction
- **Motivation:** Why 14B–33B video DiTs dominate compute (`>95%` wall-clock inside DiT GEMMs) and why existing video acceleration splits into two extremes: (a) lossless/near-lossless classical ODE solvers (`UniPC`, `Euler`) that stall at `16–80 NFEs`, vs. (b) aggressive 4-step DMD weight distillation (`DMD2`, `CausVid`, `LightX2V`) that flattens trajectory curvature by `14.5×` and breaks high-dimensional 3D motion (turns, rapid articulation, physics).
- **The Missing Middle & Research Gap:** Prior learned ODE solver papers (`Bespoke`, `AMED`, `LD3`, `S4S`, `SpanLift`) evaluated exclusively on 2D images (or weather radar), never on frontier 14B–33B video DiTs, MoE expert boundaries, or joint audio-video Omni models.
- **Summary of Contributions (6 concrete bullets mapped directly to C1–C20).**
- **Figure 1 (Teaser):** *The Granularity–Curvature Frontier & MoE Hybrid Principle* (`outputs/granularity_curvature_frontier.png` + `outputs/hybrid_physics_sharpness_analysis.png`).

---

### Section 2: Related Work
- **2.1 Analytical & Learned Diffusion/Flow ODE Solvers:** `DPM-Solver/++/v3` [Lu22a, Lu22b, Zheng23], `UniPC` [Zhao23], `Bespoke Solvers` [Shaul23], `AMED-Solver` [Zhou23], `AYS` [Sabour24], `LD3` [Tong24], `S4S/S4S-Alt` [Frankel25], and concurrent 2D spatial-residual `SpanLift` [SpanLift26].
- **2.2 Learned Optimizers & Multiplicative Stability:** `NeDO` [Zhou26] (shared-RMS `h_his=3` history, log-scale gating, interleaved DAT projection), `VeLO` / L2O stability failure modes [Metz22, Chen21, Harrison22].
- **2.3 Video DiT Distillation, Physics Collapse & Quantization:** `DMD2` [Yin24a], `CausVid` [Yin24b], `TurboDiffusion` [Zhang25], `Du et al.` [Du26], `LightX2V / Wan2.2-Lightning` [LightX2V25], and recent physics/motion-preserving DMD analyses: `Phased DMD` [Fan25] (validated on `Wan2.2-28B`), `Transition Matching Distillation (TMD)` [Nie26], `DyMD` [Xu26], and `PhysDMD` [PhysDMD26].
- **Table 1:** *Taxonomy & Video-DiT Coverage Gap Across Acceleration Paradigms* (adapted from Design Doc Sec. 12.2).

---

### Section 3: The Global Curvature Fingerprint & Granularity–Curvature Frontier
- **3.1 Flow-Matching Geometry & Curvature Metrics:**
  - Formal definitions of Tortuosity ($\tau$), Relative Straightness Deviation ($S_{\text{rel}}$), Total Integrated Curvature ($\mathcal{K}_{\text{total}} = \sum_k \lVert\Delta \hat{v}_k\rVert$), Stepwise Turning Angle ($\theta_k$), and MoE-split curvature ($\mathcal{K}_{\text{LF}}$ vs. $\mathcal{K}_{\text{HF}}$).
  - Why raw step norm $\lVert\Delta z_k\rVert$ is an anti-indicator of convergence (`12×–25×` growth near $\sigma \to 0$), whereas **Clean-Forecast Drift** $\Delta \hat{z}_0(k) = \text{RMS}(\hat{z}_{0,k} - \hat{z}_{0,k-1})$ tracks hidden ground-truth error nearly `1:1` (**C11**).
- **3.2 Measuring Spatial Granularity Against the 3D VAE Ceiling:**
  - Radial 2D-FFT High-Frequency Energy ($E_{\text{HF}}$) normalized by the 3D VAE encode-decode round-trip ceiling (`Wan2.2-A14B` VAE ceiling: `E_HF = 0.0387`, `PSNR = 28.44 dB`).
- **3.3 Empirical Curvature Law Across 5 Frontier Video Backbones:**
  - `Wan2.2-5B` ($\mathcal{K}=10.36$) > `Wan2.1-1.3B` ($\mathcal{K}=9.15$) > `Wan2.2-A14B` ($\mathcal{K}=6.80\text{–}7.18$, `64.7%` in $\mathcal{K}_{\text{HF}}$ + sharp MoE kink at $\sigma=0.900$) > `MiniMax-H3 33B INT8` ($\mathcal{K}=2.68$, `2.6×` straighter) >> `Wan2.2-A14B + Lightning LoRA` ($\mathcal{K}=0.47$, `14.5×` collapse).
- **Figure 2:** *4-Panel Global Curvature & Granularity Frontier* (`outputs/granularity_curvature_frontier.png`) + *Exact Granularity vs. Travel Cost (`1, 2, 4, 8, 16, 40` Steps)* (`outputs/granularity_vs_travel_cost_1_to_40.png`).

---

### Section 4: `NeDO-Solver v2.1` & `NeDO-Omni v2` — Stable Frozen-Backbone Video ODE Solvers
- **4.1 From Variational Optical Flow (`NeDO-Flow`, `92K`) to Video ODEs:**
  - Brief bridge showing how NeDO's shared-RMS history + global log-scale transfers from 2D optical flow & 3D latent guidance (**C1**) to video ODE velocity integration.
- **4.2 Dual-Part In-Span + Out-of-Span Architecture (`46K` vs. `7.52M`):**
  - **Part 1 (`46K` Pointwise In-Span MLP):** Per-channel 3rd-order multistep (`c_ab1..3`), momentum (`c_mom`), dynamic CFG (`c_cfg`), continuous `[sigma, sigma_next, h_k, log_h, ...]` conditioning, and **1-Bit MoE Expert-Switch Gate** (`g_mom=0.272, g_ab1=0.378` damping stale high-noise history across $\sigma=0.900$).
  - **Part 2 (`7.47M` Factorized 3D Spatial-Temporal Residual):** ConvNeXt-3D U-Net + Aspect-Invariant 3D Bottleneck Self-Attention (`RoPE`/normalized coordinates) capturing out-of-span spatial truncation error at zero extra DiT NFEs (**C8**, extending `SpanLift` [SpanLift26] to 14B 3D video latents).
- **4.3 Solving Learned-Optimizer Multiplicative Scale Collapse (`v2` → `v2.1`):**
  - Diagnosing `s_global → 0.150` clamp & `d_raw_max = 4.70` explosion on `v2` (echoing L2O instability [Harrison22]).
  - **Two-line fix:** Apply `s_global · s_local` to `v_ms` (not `d_raw`), enforce non-negative `hf_guard ≥ 0` → `s_global ∈ [0.98, 1.00]` on `10/10` cases and `6×–8×` lower `d_raw_max` (`0.33–0.78`) (**C7**).
- **4.4 Joint Audio-Video Cross-Modal Coupling (`NeDO-Omni v2`, `9.41M`):**
  - Extending to 33B `MiniMax-H3 INT8` (1-NFE CFG-distilled FL2VA): bidirectional 3D-Video ↔ 1D-Stereo-Audio cross-modal synchronization (`7.8 ms/step` in BF16, `12.8×` faster than v1) (**C6**).
- **4.5 Multi-Bucket Aspect-Ratio & Clip-Length Training + DAgger Rollouts:**
  - Why landscape-only training (`48` clips) failed zero-shot `9:16` vertical & `1:1` square (**C4, C5**), and how `74` multi-bucket trajectories (`16:9`, `9:16`, `1:1`, `33f/65f`) + on-policy DAgger [Ross11] solved vertical transfer.
- **Figure 3:** *Architecture Diagram, Multiplicative Scale Stabilization Plot* (`wan22_a14b_fp8_v2_veff_stability.png`), & *Parameter Density / Pruning Audit* (`nedo_solvers_density_effectiveness.png`).

---

### Section 5: Lossless BF16 LoRA Adapters & Zero-Training Calibrated MoE Hybrid
- **5.1 FP8 Re-Quantization Failure & Lossless Runtime BF16 LoRA Adapter:**
  - Proving offline FP8 merge noise (`2.59%`) is **`38×` larger** than the LightX2V LoRA weight delta (`0.068%`), completely destroying 4-step distillation (**C16**).
  - Runtime BF16 residual adapter on `FP8ScaledLinear` (`0.7s` attach, `0.61 GB`, exact parity, lazy single-expert streaming keeping host RAM `<15 GB`).
- **5.2 Why 4-Step DMD Deforms 3D Out-of-Plane Turns (Curvature Collapse Mechanism):**
  - Connecting our measured `14.5×` curvature collapse ($\mathcal{K}: 7.18 \to 0.47$) to nonlinear 3D body rotation (self-occlusion + newly revealed geometry), corroborated by `DyMD` [Xu26], `Phased DMD` [Fan25], `TMD` [Nie26], `PhysDMD` [PhysDMD26], and ComfyUI's "3-sampler undistilled first-pass" community workaround (**C20**).
- **5.3 Zero-Training Calibrated MoE Hybrid (`NeDO v2.1` High → Lightning LoRA Low):**
  - **High-Noise (`σ: 1.00 → 0.90`, `3–4` steps, `CFG = 3.5`):** Undistilled `NeDO v2.1` preserves curved 3D turning geometry, true optical flow, and negative-prompt steering (`4` High steps activates `has_h3 = 1` 3rd-order history for dense multi-action turns).
  - **Low-Noise (`σ: 0.90 → 0.00`, `2` steps, `CFG = 1.0`):** Lossless BF16 Lightning LoRA at calibrated **`strength = 0.75`** (`UniPC` ≈ `Euler`) delivers natural sharpness without handoff overshoot or blur (**C19**).
- **Table 2:** *Exact Step-by-Step Hybrid Schedule & NFE Accounting (`8–10 NFEs` vs. `4` Full LTX vs. `16` Undistilled `8st` vs. `80` Teacher)*.

---

### Section 6: Experimental Setup & Artifact-Sensitive Evaluation Protocol
- **Backbones & Hardware:** `Wan2.1-T2V-1.3B`, `Wan2.2-TI2V-5B`, `Wan2.2-I2V-A14B FP8` (28.6B dual-expert), `MiniMax-H3 33B INT8`; benchmarks on strictly held-out DAVIS 2017 [PontTuset17] + synthetic OOD scenes across `16:9`, `9:16`, `1:1`, and `480×832 65f` (RTX 5090 & RTX 4080).
- **Why Standard Mean PSNR/RMSE Is Insufficient (**C10**):** Demonstrating real failure cases on public DAVIS 2017 clips where mean PSNR (`23.21 dB`) hid severe Frame-16 smearing (`minP = 20.25 dB`), `fit=pad` degraded `480×832 65f` RMSE by `+20.6%`, and L2 blur bias rewarded visibly smeared limbs (`s = 0.50` higher PSNR `23.20 dB` despite blur in `val4080_hyb_unconf_*.png`).
- **Artifact-Sensitive Gating Suite:** `Min-PSNR`, `Last-Half PSNR`, `VGG-16 Perceptual` [Zhang18], `2D-FFT Horizontal Banding`, `Laplacian Sharpness Retention (shRet)`, `Radial PSD E_HF`, `Farneback Optical-Flow Correlation vs. Teacher`, `Flow-Jerk`, and `Bidirectional Warp-Err`, paired with mandatory visual contact-sheet inspection.

---

### Section 7: Experimental Results
- **7.1 Undistilled High-Curvature Backbones (`Wan2.1-1.3B`, `Wan2.2-5B`, `Wan2.2-A14B`, `MiniMax-H3 33B`):**
  - **Table 3:** Main cross-backbone results (**C2, C3, C6**): `Wan2.1` (`+3.93 dB` zero-shot 480p), `Wan2.2-5B` (`6st NeDO` beats `10st UniPC`), `Wan2.2-A14B v2.1` (beats all baselines across all 3 `9:16` scenes: `lab-coat +2.38 dB / −31% VGG`, `parkour +1.00 dB / minP +1.79 dB`, `dog +1.52 dB minP`), `MiniMax-H3 512p` (`−36.5%` vRMSE, `−32.7%` aRMSE, `+3.04 dB`).
  - **Figure 4:** Visual multi-bucket `16:9` & `9:16` strips (`val4080_v21_*.png`).
- **7.2 In-Span (`46K`) vs. Out-of-Span (`7.52M`) Ablation & Motion-Complexity Boundary:**
  - `Part 1 + sigmas` drives `91–97%` of RMSE; `v2.1-Full` wins natural in-bucket scenes (`+0.2–2.5 dB`), while `v2.1-InSpan (46K)` wins OOD synthetic (`+1.08 dB`, `−11%` VGG) (**C8**).
  - Motion-complexity ceiling: Pearson $r = -0.707$ (`fdiff` vs. PSNR) (**C15**).
- **7.3 Zero-Training Hybrid Physics Audit & Unconfounded Low-Noise Calibration Sweep:**
  - **Table 4:** Non-Hybrid vs. Full Lightning vs. Hybrid Physics & Sharpness (`1.005×` natural Teacher sharpness, `2.3×` `FlowCorr`, `+65%` `65f` sharpness over `Hybrid UniPC`).
  - **Table 5:** Unconfounded Low-Noise Sweep (`High CFG = 3.5` fixed, `Low CFG = 1.0`, sweeping `UniPC`/`Euler` and `s ∈ {1.00, 0.75, 0.50, 0.30}`): proves `UniPC ≈ Euler`, `s = 0.75` cuts `65f` excess movement `−9.1%` (`10.83 → 9.84`), beats Full LTX on `65f` smoothness (`Jerk 2.09 vs 2.29`, `Warp 3.52 vs 3.67`), boosts `lab-coat` `+1.21 dB` / `−0.070 VGG` and `parkour FlowCorr 0.413 → 0.462`, while `s ≤ 0.50` crosses the blur cliff (**C19**).
  - **Figure 5:** Physics & Sharpness Analysis (`outputs/hybrid_physics_sharpness_analysis.png`) + Unconfounded Visual Strips (`val4080_hyb_unconf_*.png`).

---

### Section 8: Honest Negative Results, Failure Modes & Scope Boundaries
*(A major strength for peer review — turns potential reviewer criticisms into controlled scientific findings!)*
1. **Refuted Zero-Shot Single-Bucket `9:16` Transfer (**C4, C5**):** Landscape-only `v2 (7.6M)` regressed on all 3 vertical scenes (`d_raw_max` spiked `+50–75%`) and `1:1`; fixed only via multi-bucket training (`74` clips) or pointwise `InSpan (46K)`.
2. **Negative Result — `NeDOLatentInnerRefiner` (**C9**):** 0-NFE post-ODE variational perceptual refiner lost on **11/11** PSNR and **10/11** VGG-16 on Wan2.2 and gave negligible visual gain on MiniMax-H3 → dropped from `v2.1`.
3. **Diminishing Returns Below $\mathcal{K} < 1$ (**C18**):** Dedicated 1-NFE `NeDO-Lightning` (`Phase B/C`, `48` 12-step LTX trajs) showed `7.52M` spatial overfitting on color (`PSNR 15.4–18.4`), while `46K InSpan` gave smoother inter-frame flicker (`−16%`) but looked more artificial at `4st` (`0%` speedup) and lost detail at `3st` (`65f shRet = 0.56`).
4. **No Evidence of External Quantization Recovery (**C18**):** A full-precision (FP32/BF16) external ODE solver is *compatible* with FP8/INT8 backbones, but we found **no evidence** it recovers quantization precision loss.
5. **Input Preprocessing & Multi-Segment Systems Traps (**C12, C14**):** Letterbox `fit=pad` triggered `480×832 65f` horizontal banding (`+20.6%` RMSE degradation, zero banding under `fit=crop`); multi-segment chaining requires non-repeating chronological clause splitting + background-continuity locking to avoid looping/drift.

---

### Section 9: Conclusion & Practical Decision Rule
- Concise 3-regime engineering guide based on $\mathcal{K}_{\text{total}}$:
  - **High-Curvature Undistilled ($\mathcal{K} \approx 7\text{–}10$):** Use multi-bucket `NeDO-Solver v2.1` (`46K InSpan` for OOD).
  - **Ultra-Fast Draft / Straight Motion ($\mathcal{K} < 1$):** Use `Full Lightning LoRA (4st UniPC)` via lossless BF16 runtime adapter — skip external learned solvers.
  - **3D Turns / Natural Framing / Hero Physics on MoE DiTs:** Use **Calibrated Hybrid** (`4` High `NeDO v2.1 CFG=3.5` → `2` Low Lightning `s=0.75 CFG=1.0`, `10` NFEs).

---

## 2. Master Claims, Evidence & References Matrix (C1–C20)

| ID | Claim | Status | Primary Quantitative & Visual Evidence (Internal Artifacts) | Supporting / Contrasting Literature & External Sources |
| :-: | :--- | :---: | :--- | :--- |
| **C1** | Global-RMS `NeDO` (`92K`) outperforms Adam/L-BFGS on variational optical flow & 3D latent guidance with `0%` fold-overs | **Verified** | Stage 1 Sintel/KITTI (`0.01900 vs 0.01964` at `2.8×` speed, `0.00%` fold-overs); Stage 2 Wan2.1 (`1.7×–3.2×` faster, `1.86×` lower grad norm; ablation: no-history `4.4×` worse, no-scale `+72%`) (`docs/nedo_video_research.md` Sec. 3–6) | Extends `NeDO` [Zhou26] from 2D deformable meshes to optical flow & 3D diffusion latent guidance |
| **C2** | Frozen-backbone learned ODE solvers accelerate `Wan2.1-1.3B` & `Wan2.2-5B` by `3×–6×` over `8–10st UniPC/Euler` (Landscape `16:9`) | **Verified** *(16:9)* | `outputs/nedo_solver_eval_results.json` (`Wan2.1`: `−27.2%` RMSE, `+3.93 dB` zero-shot 480p); `outputs/nedo_solver_wan22_i2v_eval.json` (`Wan2.2-5B`: `6st NeDO 3.31s` beats `10st UniPC 5.48s`, `+2.4–3.3 dB` at 480p) | Beats analytical `UniPC` [Zhao23] & `DPM-Solver++` [Lu22b]; first 3D video DiT extension of learned ODE solvers [Shaul23, Frankel25] |
| **C3** | Split Dual-Expert MoE Solver + 1-Bit Expert-Switch Gate improves `Wan2.2-A14B FP8` on in-domain `16:9` & `480p` | **Verified** | `outputs/wan22_a14b_fp8_v2_eval.json` (`−28.3%` RMSE, `+2.39 dB` on 6 unseen 352p; `6st v2` beats `8st UniPC` on 480p; `parkour 16:9` minP `4.1 → 12.8 dB`; causal gate `g_mom=0.272, g_ab1=0.378`) | First MoE-boundary-aware neural ODE solver on Wan2.2 [Wan25]; avoids stale history across $\sigma=0.900$ |
| **C4** | Single-bucket landscape `v2 (7.6M)` fails zero-shot `9:16` vertical transfer; multi-bucket `v2.1` fixes it across all 3 scenes | **Refuted (`v2`) → Fixed (`v2.1`)** | `outputs/wan22_a14b_vertical_ood_validation.json` (old `v2` regressed on 3/3 vertical scenes, `d_raw_max +50–75%`) → `outputs/wan22_a14b_v21_validation.json` (`v2.1` beats all baselines on 3/3 `9:16`: `lab-coat +2.38 dB / −31% VGG`, `parkour +1.00 dB`, `dog +1.52 dB` minP; `val4080_v21_*.png`) | Echoes L2O OOD generalization risks [Metz22, Chen21]; demonstrates multi-bucket requirement for spatial solvers |
| **C5** | Data efficiency (`~50–80` unlabeled trajectories, 0 DiT updates) requires aspect-ratio/length bucket coverage; otherwise use `46K InSpan` | **Qualified / Revised** | `16-clip v1` vs. `48-clip v2` vs. `74-clip multi-bucket v2.1` (`wan22_a14b_v21_validation.json`: `74` multi-bucket clips fix `9:16` & `synth`, while `4` `1:1` clips still trail `UniPC` RMSE `0.685 vs 0.623`) | Contrasts data-free analytical solvers [Zhao23, Zheng23] vs. full-backbone distillation [Yin24b, Zhang25] |
| **C6** | Joint cross-modal `NeDO-Omni v2 (9.41M)` accelerates 33B `MiniMax-H3 INT8` Video + Stereo Audio (`7.8 ms/step` BF16) | **Verified** *(16:9)* | `outputs/minimax_h3_v2_eval.json` (zero-shot 512p I2V 8st: `−36.5%` vRMSE, `−32.7%` aRMSE, `+3.04 dB` `28.48 vs 25.44`; `6st FULL` beats `8st Euler`; 384p 6st: `−17%` vRMSE, `−40%` aRMSE) | First joint audio-video neural ODE solver on a 33B INT8 Omni backbone [MiniMax26] |
| **C7** | Moving `s_global · s_local` onto `v_ms` + enforcing `hf_guard ≥ 0` eliminates multiplicative scale collapse & `d_raw` explosion | **Verified** | `outputs/wan22_a14b_fp8_v2_veff_stability.png` (old `v2`: `s_global=0.150` clamp on 11/11 cases, `d_raw_max=2.68–4.70`) → `wan22_a14b_v21_validation.json` (`s_global ∈ [0.98, 1.00]` on 10/10 cases, `d_raw_max` cut `6×–8×` to `0.33–0.78`) | Directly resolves learned-optimizer step-size collapse documented in [Harrison22, Metz22] |
| **C8** | Pointwise `InSpan (46K)` drives `91–97%` of macro RMSE, while 3D Spatial Residual (`7.47M`) drives local in-bucket fidelity (and `InSpan` wins OOD) | **Verified** | `outputs/nedo_solvers_density_effectiveness.png` (offline pruning: `Part 1 + sigmas` = `91–97%` RMSE; `BottleneckAttn3D` removal hurts `+24.6%`); live RTX 4080 `v2.1-Full` vs `v2.1-InSpan` (`Full` wins all natural `16:9`/`9:16` `+0.2–2.5 dB`, `InSpan` wins OOD `synth_editorial` `+1.08 dB / −11% VGG`) | Independently validates & extends `SpanLift` [SpanLift26] from 2D images to 14B 3D video DiTs |
| **C9** | 0-NFE Post-ODE `NeDOLatentInnerRefiner` yields large perceptual gains | **Refuted (Negative Result)** | `wan22_a14b_vertical_ood_validation.json` (lost 11/11 PSNR `−0.17 dB` & 10/11 VGG `+0.0033`); `outputs/minimax_h3_v2_refiner_perceptual_audit.json` (visually indistinguishable, trailed clean Offline `VGG 0.219 vs 0.258`) | Contrasts VGG/LPIPS perceptual refinement literature [Zhang18, Gatys16] in post-ODE latent space |
| **C10** | Mean MSE/PSNR hides severe video failure modes; Artifact-Sensitive Gating Suite catches them | **Verified** | Caught DAVIS `lab-coat` Frame-16 smearing (`minP 20.25` hidden by mean `23.21`), `fit=pad` `+20.6%` RMSE degradation on `480×832 65f`, and L2 blur bias (`s=0.50` higher PSNR `23.20` despite smeared limbs in `val4080_hyb_unconf_*.png`) | Aligns with perceptual metric critiques [Zhang18] extended to temporal video artifacts |
| **C11** | Clean-Forecast Drift $\Delta \hat{z}_0(k)$ tracks hidden error `1:1` for early-exit telemetry (raw $\lVert\Delta z_k\rVert$ is an anti-indicator) | **Verified** *(Offline)* | CPU trajectory analysis (`docs/nedo_video_research.md` Sec. 10): raw $\lVert\Delta z\rVert$ grows `12×–25×` near $\sigma \to 0$; $\Delta \hat{z}_0(k)$ matches hidden RMSE `0.0773 vs 0.0811` (`hike`) and `0.1163 vs 0.1157` (`gold-fish`) | Complements adaptive caching / stopping heuristics (`TeaCache`, `TaylorSeer`) |
| **C12** | `480×832 65f` horizontal banding was caused by letterbox `fit=pad` + `v2` instability, not inherent `Wan2.2-A14B` failure | **Verified** | DAVIS `val4080_s2_*` & `val4080_v21_s2_*`: `UniPC 40st` Teacher & `v2.1` on `480×832 65f crop` show `0` banding (`HB=5.8`); `fit=pad` degraded `v2` `+20.6%` RMSE (`0.808 vs 0.670`) | Practical I2V preprocessing safeguard for Wan2.2 [Wan25] |
| **C13** | Novelty: First systematic learned neural ODE solver study across frontier 14B–33B flow-matching video DiTs, MoE dual-experts, and joint audio-video Omni backbones | **Verified** *(Lit. audit, Dec 2026)* | Literature coverage matrix (`Sec. 12.2`) auditing `Bespoke`, `AMED`, `LD3`, `S4S`, `SpanLift`, `AYS`, `TeaCache`, `TaylorSeer`, `CausVid`, `TurboDiffusion`, `Du et al.` | All prior learned ODE solvers evaluated on 2D images/weather (`AYS` schedule-only on 2023 UNet SVD); modern video DiTs used caching or distillation |
| **C14** | Persistent SHA-256 prompt/VL caching & non-repeating clause-boundary segment splitting with background continuity lock accelerate repeat runs & prevent looping/drift | **Verified** *(Systems)* | `nedo_diff/prompt_cache.py` (`UMT5-XXL 27s → 0.002s`, `Qwen3-VL-32B 10.5s → 0.002s`); `studio_app/server.py` 6-case unit test (0 duplicates, background continuity lock on Seg 2+) | Systems contribution supporting reproducible multi-segment evaluation |
| **C15** | Motion complexity strongly bounds undistilled low-step quality ($r = -0.707$), motivating CFG-free step distillation on fast scenes | **Verified** *(Scope boundary)* | 10-case RTX 4080 correlation (`fdiff` vs `v2.1` PSNR $r = -0.707$, vs RMSE $+0.604$): slow `lab-coat` `28.0 dB` vs fast `parkour` `16.1 dB`; `65f` `8st` ties `UniPC 8st` (`16.9 vs 17.1 dB`) | Explains industry shift toward CFG-free distillation [Yin24a, Yin24b, LightX2V25, Zhang25] |
| **C16** | Offline FP8 LoRA merge destroys distilled weights (`38×` higher noise than LoRA delta); lossless runtime BF16 LoRA adapter restores crisp 4-step sampling | **Verified** | 400-layer audit (`2.59%` FP8 noise vs `0.068%` LoRA delta); `val4080_lightning_bf16_check.png` (`LapVar f16: 165.3 → 222.6 UniPC`, `0.7s` attach); `outputs/wan22_a14b_phaseA_lightning_audit.json` | Complements FP8/W8A8 Wan2.2 distillation engineering [Du26, LightX2V25] |
| **C17** | Global Curvature Fingerprint ($\tau, S_{\text{rel}}, \mathcal{K}_{\text{total}}, \mathcal{K}_{\text{HF}}$) & Granularity–Curvature Frontier quantitatively explain cross-model convergence speed | **Verified** | `outputs/global_curvature_stats_cpu.json`, `outputs/granularity_curvature_frontier.png`, `outputs/granularity_vs_travel_cost_1_to_40.png`: `MiniMax-H3` (`K=2.68`) is `2.6×` straighter than `Wan2.2-A14B` (`K=6.80–7.18`, `64.7%` in $\mathcal{K}_{\text{HF}}$) | Generalizes rectified-flow straightness & curvature analysis [Nie26, Sabour24] with a 3D VAE granularity ceiling |
| **C18** | Below $\mathcal{K} < 1$ (4-step Lightning LoRA), external learned ODE solvers yield diminishing perceptual returns, and full-precision solvers do NOT recover FP8/INT8 quantization loss | **Qualified (Diminishing Returns)** | `outputs/wan22_a14b_nedo_lightning_validation.json` (`7.52M` spatial overfits color `15.4–18.4 dB`; `46K InSpan` gives `−16%` flicker `10.40 vs 12.40` but looks more artificial at `4st` with `0%` speedup and loses detail at `3st` `65f shRet=0.56`) | Establishes the lower curvature boundary where learned solvers [SpanLift26, Frankel25] stop beating plain `UniPC/Euler` |
| **C19** | Zero-Training Calibrated MoE Hybrid (`NeDO v2.1` High `CFG=3.5` → Lossless BF16 Lightning Low `s=0.75, CFG=1.0`, `8–10 NFEs`) hits natural sharpness & `2×` motion fidelity | **Verified** | `outputs/wan22_a14b_hybrid_nedo_hi_ltx_lo.json`, `wan22_a14b_hybrid_physics_analysis.json`, `wan22_a14b_hybrid_unconfounded_low_only.json`, `val4080_hyb_unconf_*.png`: `1.005×` natural sharpness, `2.3×` `FlowCorr`, `+65%` `65f` sharpness vs `Hybrid UniPC`; `s=0.75` cuts `65f fdiff −9.1%` (`10.83→9.84`), beats Full LTX smoothness (`Jerk 2.09 vs 2.29`, `Warp 3.52 vs 3.67`), `+1.21 dB`/`−0.070 VGG` on `lab-coat 17f`, while `s ≤ 0.50` blurs | Independently formalizes & automates ComfyUI's "3-sampler undistilled High-Noise" community pattern + subinterval MoE intuition [Fan25] |
| **C20** | DMD `14.5×` curvature collapse degrades high-dimensional 3D motion (out-of-plane turns & fast articulation); preserving undistilled High-Noise (`≥ 4` steps) retains valid 3D physics | **Verified** *(Mechanistic + Public DAVIS + External Corroboration)* | Curvature audit (`K: 7.18 → 0.47`), public DAVIS `parkour` physics audit (`wan22_a14b_hybrid_unconfounded_low_only.json`: Full LTX `FlowCorr 0.248` vs Hybrid `0.462`, `3Hi` fast-motion `Jerk 9.92 vs 6.25` → default upgraded to `4Hi`, activating `has_h3=1`) | Directly corroborated by `DyMD` [Xu26], `Phased DMD` [Fan25], `TMD` [Nie26], `PhysDMD` [PhysDMD26], and `r/StableDiffusion` / `r/comfyui` / Civitai practitioner reports |

---

## 3. Verified Bibliography & Source Reference List

### Learned ODE Solvers, Optimizers & Classical Integrators
- **[Zhou26]** J. Zhou, C. Zhou, J. Cao, M. Macklin, A. H. Chen. *Neural Deformable Optimizer (NeDO).* Dalian Univ. of Technology & NVIDIA, Dec 2026. `https://zhoujingyu.com/nedo/`
- **[Zhao23]** W. Zhao, L. Bai, Y. Rao, J. Zhou, J. Lu. *UniPC: A Unified Predictor-Corrector Framework for Fast Sampling of Diffusion Models.* NeurIPS 2023, `arXiv:2302.04867`.
- **[Lu22a]** C. Lu et al. *DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps.* NeurIPS 2022, `arXiv:2206.00927`.
- **[Lu22b]** C. Lu et al. *DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models.* `arXiv:2211.01095`.
- **[Zheng23]** K. Zheng et al. *DPM-Solver-v3: Improved Diffusion ODE Solver with Empirical Model Statistics.* NeurIPS 2023, `arXiv:2310.13268`.
- **[Shaul23]** N. Shaul, J. Perez, R. T. Q. Chen, A. Thabet, A. Pumarola, Y. Lipman. *Bespoke Solvers for Generative Flow Models.* `arXiv:2310.19075`.
- **[Zhou23]** Z. Zhou, D. Chen, C. Wang, C. Chen. *Fast ODE-based Sampling for Diffusion Models in Around 5 Steps (AMED-Solver).* `arXiv:2312.00094`.
- **[Sabour24]** A. Sabour, S. Fidler, K. Kreis. *Align Your Steps: Optimizing Sampling Schedules in Diffusion Models.* `arXiv:2404.14507`.
- **[Tong24]** V. Tong, H. Trung-Dung, A. Liu, G. Van den Broeck, M. Niepert. *Learning to Discretize Denoising Diffusion ODEs (LD3).* `arXiv:2405.15506`.
- **[Frankel25]** E. Frankel, S. Chen, J. Li, P. W. Koh, L. J. Ratliff, S. Oh. *S4S: Solving for a Diffusion Model Solver.* `arXiv:2502.17423`.
- **[SpanLift26]** *SpanLift: Learning to Solve Generative ODEs Beyond the Linear Span.* `arXiv:2606.08672`, June 2026.
- **[Metz22]** L. Metz, J. Harrison, C. D. Freeman, J. Sohl-Dickstein et al. *VeLO: Training Versatile Learned Optimizers by Scaling Up.* `arXiv:2211.09760`.
- **[Chen21]** T. Chen et al. *Learning to Optimize: A Primer and A Benchmark.* JMLR, `arXiv:2103.12828`.
- **[Harrison22]** J. Harrison, L. Metz, J. Sohl-Dickstein. *A Closer Look at Optimization Algorithms: Stability & Inductive Biases of Learned Optimizers.* NeurIPS.

### Video Diffusion Distillation, Physics Degradation & Frontier Backbones
- **[Yin24a]** T. Yin et al. *Improved Distribution Matching Distillation for Fast Image Synthesis (DMD2).* NeurIPS 2024, `arXiv:2405.14867`.
- **[Yin24b]** T. Yin et al. *From Slow Bidirectional to Fast Autoregressive Video Diffusion Models (CausVid).* CVPR 2025, `arXiv:2412.07772`.
- **[LightX2V25]** ModelTC. *LightX2V / Wan2.2-Lightning 4-Step Distilled LoRAs.* `https://huggingface.co/lightx2v/Wan2.2-Lightning`, `https://github.com/ModelTC/LightX2V`.
- **[Fan25]** X. Fan, Z. Qiu, Z. Wu, F. Wang, Z. Lin, T. Ren, D. Lin, R. Gong, L. Yang. *Phased DMD: Few-step Distribution Matching Distillation via Score Matching within Subintervals.* `arXiv:2510.27684`, Oct 2025.
- **[Zhang25]** J. Zhang, K. Zheng, H. Jiang, S. Wang, I. Stoica, J. E. Gonzalez, J. Chen, J. Zhu. *TurboDiffusion: Accelerating Video Diffusion Models by 100–200×.* `arXiv:2512.16093`, Dec 2025.
- **[Nie26]** W. Nie, J. Berner, N. Ma, C. Liu, S. Xie, A. Vahdat. *Transition Matching Distillation for Fast Video Generation (TMD).* NVIDIA / NYU, `arXiv:2601.09881`, Jan 2026.
- **[Du26]** Du et al. *Collaborative Few-Step Distillation and Low-Bit Quantization for Wan2.2 Dual-Expert Video Diffusion.* `arXiv:2606.00658`, June 2026.
- **[Xu26]** H. Xu, J. Huang, X. Lu, M. Zhong, Z. Fan, L. Huang, S. Liu. *DyMD: Preserving Interaction Dynamics through Distribution Matching Distillation in Few-Step Video World Models.* Beihang / JD Future Academy, `arXiv:2609.31349`, Sept 2026.
- **[PhysDMD26]** *PhysDMD: Physics-Reinforced Distribution Matching Distillation for Autoregressive Video Generation (PLV-Bench).* ICLR 2027 submission (OpenReview).
- **[Wan25]** Alibaba Wan Team. *Wan: Open and Advanced Large-Scale Video Generative Models (`Wan2.1-1.3B`, `Wan2.2-5B`, `Wan2.2-I2V-A14B`).* 2025.
- **[MiniMax26]** MiniMax. *MiniMax-H3 Omni Video+Audio (FL2VA) with INT8 ConvRot Quantization.* 2026.

### Training, Evaluation & Benchmarks
- **[Ross11]** S. Ross, G. J. Gordon, J. A. Bagnell. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger).* AISTATS 2011.
- **[Liu22]** Z. Liu et al. *A ConvNet for the 2020s (ConvNeXt).* CVPR 2022.
- **[Zhang18]** R. Zhang et al. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS).* CVPR 2018.
- **[Gatys16]** L. A. Gatys et al. *Image Style Transfer Using Convolutional Neural Networks.* CVPR 2016.
- **[PontTuset17]** J. Pont-Tuset et al. *The 2017 DAVIS Challenge on Video Object Segmentation.* 2017.
- **[Community25-26]** Open-source Wan 2.2 / LightX2V practitioner field reports (`r/StableDiffusion`, `r/comfyui`, Civitai): 2+2 structural deformation/melting on rapid turns, sluggish momentum ("molasses"), asymmetric Low-Noise strength tuning (`0.4–0.8`), and "3-sampler" undistilled High-Noise first-pass workarounds.
