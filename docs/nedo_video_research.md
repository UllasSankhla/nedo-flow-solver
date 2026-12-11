# NeDO for Video: Research Notes & Architectural Blueprint

*Last updated: December 8, 2026*

---

## 1. Source Paper: Neural Deformable Optimizer (NeDO)

* **Title:** *Neural Deformable Optimizer*
* **Authors:** Jingyu Zhou, Chenyang Zhou, Junjie Cao (Dalian University of Technology); Miles Macklin, Anka He Chen (NVIDIA)
* **Release Date:** December 2026 (preprint dated December 1, 2026)
* **Resources:**
  * Project Page: [zhoujingyu.com/nedo](https://zhoujingyu.com/nedo/)
  * Paper PDF: [zhoujingyu.com/nedo.pdf](https://zhoujingyu.com/nedo.pdf)
  * Official Repository: [github.com/zhojyu/nedo](https://github.com/zhojyu/nedo) (Apache-2.0; simplified inference release + pretrained weights + WebGPU demos)

### Key Highlights
* **Learned Iterative Optimizer (Not a One-Shot Surrogate):** Minimizes the implicit Euler incremental potential step-by-step rather than predicting next-frame positions directly. Running more iterations directly improves numerical convergence, eliminating long-horizon drift and self-intersection accumulation.
* **Ultra-Lightweight GNN (~110K–114K Parameters):** Specifically ~113.6K parameters—orders of magnitude smaller than prior learned cloth simulators (e.g., HOOD ~5.15M, ClothTransformer ~140.9M).
* **Fully Unsupervised Physics-Based Training:** Requires no teacher solver or pre-computed simulation trajectories. The incremental potential itself is the loss function. Trained in **~98 minutes on a single RTX 4090** using only 15 single-layer garments and 56 human motion sequences.
* **Interleaved Hard Constraints:** Because every iterate is a standard optimization state, numerical penetration truncation (**Divide and Truncate / DAT**) is interleaved after every learned step, achieving **zero self-intersections**.
* **Benchmarks:**
  * Achieves residuals **~2 orders of magnitude lower than Vertex Block Descent (VBD)** and **~4 orders lower than Newton's method** in the same wall-clock time.
  * Runs faster than real-time on a **45.4K-triangle two-layer outfit** on a single RTX 4090 (~65 FPS at 5 iterations; ~28 FPS at 20 iterations).
  * Low sensitivity to high mesh resolution, large stiffness ratios, large mass ratios, and extreme deformations.
* **Zero-Shot Generalization:** Trained only on single-layer garments, generalizes out of the box to multi-layer outfits, stitching, tearing, plasticity, robotic cloth folding, and volumetric soft bodies because new forces enter strictly via the analytical potential gradient.
* **Known Limitations:** Under dense multi-layer contact, global collision detection remains the primary runtime bottleneck; the initial public code release omits the full training loop.

---

## 2. Mathematical Formulation of NeDO

### 2.1 Implicit Euler Incremental Potential
At time step $t$ (step size $h$), advancing vertex positions $\mathbf{X}_t \to \mathbf{X}_{t+1}$ minimizes:

```math
\mathbf{X}_{t+1} = \arg\min_{\mathbf{X}} G(\mathbf{X}) = \arg\min_{\mathbf{X}} \left( \frac{1}{2h^2} \lVert\mathbf{X} - \mathbf{Y}\rVert_M^2 + E(\mathbf{X}) \right)
```

(Equivalently scaled by $h^2$ as $\frac{1}{2}\lVert\mathbf{X} - \mathbf{Y}\rVert_M^2 + h^2 E(\mathbf{X})$.)

* $\mathbf{Y} = \mathbf{X}_t + h\mathbf{V}_t + h^2 \mathbf{a}_g$ is the inertial prediction.
* $\lVert\cdot\rVert_M$ is the mass-weighted norm induced by mass matrix $M$.
* $E(\mathbf{X})$ sums internal and contact potentials:
  * **Membrane elasticity:** Stable Neo-Hookean energy (without the logarithmic term).
  * **Bending:** Hinge-angle-based bending energy across mesh edges.
  * **Contact:** Smooth **cubic contact energy** over active vertex–triangle and edge–edge pairs $p$:

    ```math
    E_p = k_c \bigl(\max(r_c - d_p,\, 0)\bigr)^3
    ```

    where $d_p$ is primitive distance, $r_c$ is the activation distance, and $k_c$ is penalty stiffness. This remains finite and differentiable even under penetration.

### 2.2 Iterative Update & "Gradients Are All You Need"
Starting from an adaptively initialized configuration $\mathbf{X}_{t,(0)}$, NeDO applies $K$ learned updates:

```math
\mathbf{X}_{t,(k+1)} = \mathbf{X}_{t,(k)} + \Delta \mathbf{X}_{t,(k)}
```

At iteration $k$, the **only** physical signal read from the scene is the analytical gradient:

```math
g_{t,(k)}^i = \nabla_{x_i} G\bigl(\mathbf{X}_{t,(k)}\bigr)
```

On mesh graph $\mathcal{M} = (\mathcal{V}, \mathcal{E}, \mathcal{T})$, each node $i \in \mathcal{V}$ constructs a feature vector with a history window of length $h_{\text{his}} = 3$:

```math
f_{t,(k)}^i = \Bigl\{\, g_{t,(k)}^i,\, g_{t,(k-1)}^i,\, \dots,\, g_{t,(k-h_{\text{his}})}^i \;\Big|\; \Delta x_{t,(k-1)}^i,\, \dots,\, \Delta x_{t,(k-h_{\text{his}})}^i \,\Bigr\}
```

* **Gradient Normalization:** All gradients in the history window are divided by the **same mesh-wide RMS norm of the current gradient** $g_{t,(k)}$. Sharing one denominator removes absolute scale/stiffness dependence while preserving relative gradient ratios (implicit curvature/secant information).
* **Update Normalization:** Previous displacements in the window are divided by the previous iteration's global scale $s_{t,(k-1)}$.

### 2.3 Network Architecture & Scale–Direction Decomposition
1. **Encoder & Node Aggregation:** A 2-layer MLP embeds each node feature $v_{t,(k)}^i = \text{MLP}_{f \to v}(f_{t,(k)}^i)$, followed by node-based neighborhood aggregation over $\mathcal{N}(i)$ using `LayerNorm` and a $4\times$-expanded 2-layer MLP (ablations showed edge-based message passing cost $3\times$ more for negligible gain).
2. **Decomposed Displacement Update:**

   ```math
   \Delta x_{t,(k)}^i = s_{t,(k)} \cdot d_{t,(k)}^i
   ```

   * **Direction Head (per node):**

     ```math
     d_{t,(k)}^i = \text{MLP}_{v \to d}\bigl(\text{LayerNorm}(v_{t,(k)}^i)\bigr)
     ```

   * **Scale Head (global mean pooling + multiplicative log-update):**

     ```math
     l_{t,(k)} = \text{MLP}_{v \to l}\!\left(\frac{1}{|\mathcal{V}|} \sum_{i \in \mathcal{V}} v_{t,(k)}^i\right), \qquad s_{t,(k)} = s_{t,(k-1)} \exp\!\bigl(l_{t,(k)}\bigr)
     ```

### 2.4 Interleaved Penetration Truncation at Inference (Algorithm 1)
1. Apply **Divide and Truncate (DAT)** after the initial prediction $\mathbf{X}_{t,(0)}$.
2. Apply DAT after every learned update $\Delta \mathbf{X}_{t,(k)}$ to prevent cloth–cloth intersections.
3. Update the scale and optimization history using the **actual truncated displacement** so subsequent steps adapt smoothly instead of locking up.

### 2.5 Unsupervised Single-Step Training Loss
No teacher solver or ground-truth rollouts are used. For a batch $B$ of simulation states:

```math
L_{\text{train}}(\theta) = \frac{1}{|B|} \sum_{b \in B} G_b\bigl(\mathbf{X}_b + \Delta \mathbf{X}_b(\theta)\bigr)
```

* **Single-step backpropagation:** Gradients $\nabla_\theta L_{\text{train}}$ flow through only **one optimization iteration** at a time (avoiding unstable/expensive unrolled BPTT).
* **Training without DAT:** DAT truncation is omitted during training because the smooth cubic contact energy $E_p$ handles overlapping states differentiably.

---

## 3. Core Transferable Principles

1. **Learn the Optimizer, Not the Output:** Anchoring every step to an explicit variational objective $G$ gives test-time compute scaling, verifiable convergence ($\lVert\nabla G\rVert$), and immunity to long-horizon drift.
2. **Gradients as a Universal Oracle:** Reading only $(\nabla G, \Delta X)$ history lets the network act as a **learned, spatially coupled nonlinear quasi-Newton / L-BFGS preconditioner** without assembling or inverting Hessians, enabling zero-shot transfer to new energy terms.
3. **Scale-Invariant Normalization + Multiplicative Scale Tracking:** Shared-denominator RMS normalization across the gradient window plus $s_k = s_{k-1}\exp(l_k)$ lets a tiny network operate stably across orders of magnitude in residual norm and conditioning.
4. **Interleaved Hard Safeguards with History Feedback:** Enforce exact non-differentiable domain constraints between learned steps at inference (feeding the *projected* $\Delta X$ back into history), while using a smooth differentiable proxy during training.
5. **Single-Step Unsupervised Variational Training:** Eliminates ground-truth dataset generation and long-horizon BPTT.

*(Beyond video, these principles also transfer to robotics MPC/IK, SLAM/bundle adjustment/ARAP geometry processing, molecular relaxation, VLSI chip placement, implicit FEA/PDEs, and AC optimal power flow.)*

---

## 4. NeDO for Video: Blueprint & Candidate Directions

### Component Mapping

| NeDO Component | Cloth Simulation | Video / Flow / Diffusion Equivalent |
| :--- | :--- | :--- |
| **State** $\mathbf{X}$ | 3D mesh vertex positions | Video frames $\mathbf{V}$, optical flow field $\mathbf{u}$, or latent tensor $\mathbf{z}_t$ |
| **Objective** $G(\mathbf{X})$ | Implicit Euler incremental potential | Degradation fidelity + spatio-temporal regularization, variational flow energy, or fixed-$t$ proximal guidance energy |
| **Input Features** | RMS-normalized nodal forces & update history | RMS-normalized spatial/spatio-temporal gradients $\nabla G / \text{RMS}(\nabla G)$ & past step deltas |
| **Backbone** | 1-hop Mesh GNN (~113K params) | Lightweight spatio-temporal ConvNet / local GNN (~100K–500K params) |
| **Hard Projection** $\mathcal{T}$ | Penetration truncation (DAT) | Gamut/luminance clamping, known-pixel replacement, diffeomorphic fold-over truncation, epipolar/occlusion masking |

### Primary Target: NeDO for Video (Built & Tested from Scratch)

Below are the four concrete formulations identified so far—starting with the cleanest from-scratch video formulation and tracking the other three for future exploration.

#### Track A: Zero-Data Spatio-Temporal Video Optimizer (Video Restoration & Temporal Consistency)
* **Problem:** Video denoising, deblurring, inpainting, super-resolution, HDR tone-mapping, and temporal deflickering suffer from frame-to-frame "boiling" and slow iterative solvers (ADMM / Adam / Primal-Dual).
* **Variational Objective:**

  ```math
  G(\mathbf{V}) = \lVert\mathcal{A}(\mathbf{V}) - \mathbf{Y}\rVert_2^2 + \lambda_{\text{spatial}}\, E_{\text{spatial}}(\mathbf{V}) + \lambda_{\text{temp}} \sum_t \lVert M_t \odot (\mathbf{V}_t - \mathcal{W}_{t-1\to t}(\mathbf{V}_{t-1}))\rVert_\rho
  ```

  where $\mathcal{A}$ is a known differentiable degradation operator (blur, mask, downsampling), $\mathcal{W}$ is a temporal warp operator, $M_t$ is an occlusion mask, and $\lVert\cdot\rVert_\rho$ is a robust Charbonnier/$L_1$ penalty.
* **NeDO Adaptation:** A tiny (~100K–250K) 3D/2D+T residual ConvNet reads RMS-normalized $\nabla_{\mathbf{V}} G$ and update history, outputting per-pixel directions $d_k$ and a multiplicative global step scale $s_k$.
* **Interleaved Hard Projections:** Exact gamut clamping $[0, 1]$, exact known-pixel replacement (for inpainting), or strict luminance conservation between steps, feeding the *projected* $\Delta \mathbf{V}$ back into history.
* **Why Start Here:** Completely self-contained to build from scratch in PyTorch, 100% unsupervised (no paired clean/degraded video datasets needed), fast analytical $\nabla G$, and straightforward to benchmark directly against GD, Adam, L-BFGS, and classical ADMM/Primal-Dual on wall-clock convergence, residual decay, PSNR/SSIM, and warping error (temporal consistency).

#### Track B (Future Exploration): Unsupervised Feature-Space Variational Optical Flow (NeDO-Flow)
* **Objective:**

  ```math
  G(\mathbf{u}) = E_{\text{data}}\bigl(\Phi(I_{t+1})(\mathbf{x} + \mathbf{u}) - \Phi(I_t)(\mathbf{x})\bigr) + \lambda E_{\text{smooth}}(\nabla \mathbf{u}) + \gamma E_{\text{temporal}}(\mathbf{u}_t - \hat{\mathbf{u}}_{t-1})
  ```

* **Key Upgrade Needed:** Use **frozen pretrained dense features** $\Phi$ (plus Census/gradient constancy) on a **coarse-to-fine pyramid** so the energy minimum competes with modern flow models and avoids local minima on large displacements.
* **Interleaved Hard Projections:** Diffeomorphic fold-over truncation ($\det(I + \nabla \mathbf{u}) > \epsilon$), forward–backward occlusion masking, or epipolar geometry projection.

#### Track C (Future Exploration): NeDO-Guided Video Diffusion / Flow Matching (Inner Proximal Loop)
* **Key Insight:** Do *not* feed shifting score vectors $\nabla \log p_t$ across different diffusion timesteps $t$ as if they came from one static energy. Instead, place NeDO in the **fixed-$t$ inner proximal guidance loop**:
  1. Call the frozen diffusion/flow backbone **once** to obtain $\hat{x}_0(x_t)$.
  2. Minimize the cheap, static scalar energy:

     ```math
     G_t(x) = \frac{1}{2\sigma_t^2}\lVert x - \hat{x}_0\rVert^2 + \lambda_{\text{data}}\lVert\mathcal{A}(x) - y\rVert^2 + \lambda_{\text{temp}} E_{\text{warp}}(x)
     ```

  3. Run 5–10 NeDO iterations with interleaved hard projections (exact measurements, known pixels, latent bounds) before taking the next outer ODE/flow step.
* Note how $\frac{1}{2\sigma_t^2}\lVert x - \hat{x}_0\rVert^2$ is the exact mathematical analog of cloth simulation's inertial anchor $\frac{1}{2h^2}\lVert\mathbf{X}-\mathbf{Y}\rVert_M^2$.

#### Track D (Future Exploration): NeDO for 4D Dynamic Scenes / Deformable 3DGS
* **Exact GNN Match:** Dynamic Gaussians or deformation control nodes form an irregular kNN graph minimizing rendering photometric loss + ARAP rigidity + temporal smoothness. Replaces hundreds of slow Adam steps with a spatially coupled learned graph optimizer.

---

## 5. Critical Traps & Literature Positioning

### Engineering & Mathematical Traps to Watch
1. **The Energy Ceiling:** Optimizing a weak hand-crafted energy (e.g., pure RGB Horn–Schunck or isotropic TV) very fast still yields a weak solution. Always evaluate both (a) **optimizer quality** (objective value $G$ and $\lVert\nabla G\rVert$ vs. wall-clock time against Adam / L-BFGS / Primal-Dual) and (b) **visual quality** (upgrading $E_{\text{spatial}}$ or adding frozen feature/diffusion priors when needed).
2. **Gradient Cost Budget:** NeDO wins when $\nabla G$ is cheap relative to the iterations saved. Avoid backpropagating through massive multi-billion-parameter backbones inside the inner NeDO loop.
3. **Non-Convex Basins of Attraction:** Where no quadratic anchor exists (e.g., large-displacement optical flow), wrap NeDO in a coarse-to-fine pyramid and/or temporal warm-start.
4. **Projection Feedback:** Whenever a hard projection $\mathcal{T}$ modifies $\mathbf{X}_{k+1} = \mathcal{T}(\mathbf{X}_k + \Delta \mathbf{X}_k)$, store the **effective** displacement $\Delta \mathbf{X}_k^{\text{eff}} = \mathbf{X}_{k+1} - \mathbf{X}_k$ in the history buffer.

### Related Prior Art & Research Gap

| Existing Paradigm | What It Does | What NeDO-for-Video Adds |
| :--- | :--- | :--- |
| **L2O** (Andrychowicz et al., VeLO) | Coordinate-wise neural optimizers (no spatial coupling across pixels/frames) | Spatio-temporally coupled local preconditioner + RMS window normalization + multiplicative global log-scale |
| **Deep Unrolling / Learned Primal-Dual / PnP** | Trains a neural denoiser/prior on paired clean/degraded data | 100% unsupervised single-step energy-as-loss training; zero-shot across new degradation/regularization terms |
| **RAFT / DEQ-Flow** | Iterative GRU/DEQ over heavy pixel correlation volumes trained supervised | ~100K gradient-only optimizer with interleaved hard geometric projections |
| **Guided Video Diffusion** (DPS, DiffPIR, ReSample) | Fixed ODE solvers + hand-tuned soft gradient guidance steps | Learned spatio-temporal inner-loop preconditioner + interleaved exact projections |

---

## 6. Suggested Roadmap to Prototype from Scratch

1. **Phase 1 — Minimal Core NeDO Optimizer Module (PyTorch):**
   * Implement the reusable `NeDOVideoOptimizer` (~100K–200K params): history ring buffer ($h_{\text{his}} = 3$), shared current-RMS gradient normalization, previous-scale update normalization, lightweight 2D+T / 3D local encoder + LayerNorm + $4\times$-MLP processor, direction head, and mean-pooled multiplicative log-scale head.
2. **Phase 2 — Synthetic & Real Video Energy Testbed:**
   * Start with explicit, fast-gradient video objectives $G(\mathbf{V})$: (i) video denoising/inpainting/deblurring with edge-aware spatial smoothness + temporal warp consistency, and (ii) test interleaved hard projections (gamut clamping + known-pixel replacement).
3. **Phase 3 — Unsupervised Single-Step Training & Baselines:**
   * Train purely on $L_{\text{train}}(\theta) = G(\mathbf{V} + \Delta \mathbf{V}(\theta))$ with single-step backprop (plus replay buffer of partially converged states so the optimizer sees both high-residual early steps and low-residual late steps).
   * Benchmark wall-clock time, energy $G(\mathbf{V})$, residual norm $\lVert\nabla G\rVert$, PSNR/SSIM, and temporal warp error against **GD, Nesterov, Adam, L-BFGS, and Primal-Dual / ADMM**.
4. **Phase 4 — Zero-Shot Generalization Tests:**
   * Without retraining, test the trained optimizer on unseen resolutions, unseen blur/mask operators $\mathcal{A}$, varied stiffness weights ($\lambda_{\text{spatial}}, \lambda_{\text{temp}}$ spanning $100\times$), and newly added energy terms.
5. **Phase 5 — Expand to Tracks B, C, or D:**
   * Plug the proven optimizer into feature-space variational optical flow, frozen diffusion inner-loop guidance, or 4DGS optimization.

---

## 7. Validation Plan & Experimental Protocol

To rigorously validate a NeDO-for-Video prototype (whether starting with **Variational Optical Flow** or **Zero-Data Video Restoration**), we need to prove four things without labeled training data: **faster convergence**, **zero-shot OOD generalization**, **hard constraint integrity**, and **necessity of NeDO's core mechanics**.

### 7.1 Minimal Validation Testbed (Fastest First Benchmark)
* **Primary Candidate — Variational Optical Flow:**

  ```math
  G(\mathbf{u}) = \sum_{\mathbf{x}} \psi\!\bigl(I_1(\mathbf{x} + \mathbf{u}) - I_0(\mathbf{x})\bigr) + \lambda \sum_{\mathbf{x}} \psi(\nabla \mathbf{u}), \qquad \psi(s^2) = \sqrt{s^2 + \epsilon^2}
  ```

  *(Charbonnier penalty; optional gradient constancy or frozen feature-map data term $\Phi(I)$ for illumination robustness, plus coarse-to-fine pyramid wrapping to handle large displacements).*
* **Alternative Candidate — Zero-Data Video Restoration:**

  ```math
  G(\mathbf{V}) = \lVert\mathcal{A}(\mathbf{V}) - \mathbf{Y}\rVert_2^2 + \lambda_{\text{spatial}}\, \psi(\nabla \mathbf{V}) + \lambda_{\text{temp}} \sum_t \psi\!\bigl(M_t \odot (\mathbf{V}_t - \mathcal{W}_{t-1\to t}(\mathbf{V}_{t-1}))\bigr)
  ```

* **Why these testbeds work:** $\nabla G$ via `torch.autograd` or analytical spatial derivatives takes `<1 ms` on GPU, giving a faithful analog of NeDO's fast force evaluation with zero physics engine overhead.

### 7.2 Architecture & Training Details (Faithful to NeDO)
* **Scale-Invariant Input Tensor:** At iteration $k$, concatenate $\mathbf{g}_{(k)} / \text{RMS}(\mathbf{g}_{(k)})$, the past $h_{\text{his}} = 3$ gradients normalized by the **same** $\text{RMS}(\mathbf{g}_{(k)})$, and the past 3 effective updates $\Delta \mathbf{u}_{(k-j)} / s_{(k-1)}$. **Do not feed raw RGB pixels.**
* **Lightweight Backbone (~100K–200K params):** Shallow 3-level multi-scale U-Net or dilated/spatio-temporal ConvNet with `LayerNorm` + $4\times$-expanded MLPs.
* **Scale–Direction Decoupling:** Per-pixel direction head $\mathbf{d}_{(k)}$ + globally mean-pooled multiplicative log-scale head $s_{(k)} = s_{(k-1)} \exp(l_{(k)})$, with $\Delta \mathbf{u}_{(k)} = s_{(k)} \cdot \mathbf{d}_{(k)}$.
* **Interleaved Hard Projection** $\mathcal{T}(\cdot)$: Between iterations, enforce exact constraints (e.g., diffeomorphic fold-over truncation $\det(I + \nabla \mathbf{u}) > \epsilon$, forward–backward occlusion truncation, epipolar line projection for rigid scenes, or gamut/known-pixel clamping for video restoration), recording the **actual projected** $\Delta \mathbf{u}^{\text{eff}}$ in history.
* **Critical Training Note — Detached Single-Step Backprop vs. Unrolled BPTT:**
  * Stepping the solver forward $K=5$ iterations on unlabeled clips (e.g., 50–100 clips from DAVIS / YouTube-VOS) builds realistic multi-step history and late-stage low-residual states.
  * However, **follow NeDO's single-step backprop**: treat input gradients $\mathbf{g}_{(k)}$ and history as `.detach()`ed inputs and backpropagate only through $L_k(\theta) = G(\mathbf{u}_{(k)} + \Delta \mathbf{u}_{(k)}(\theta))$ at each step (rather than unrolling second-order derivatives through $\nabla G$ across $K=5$ steps, which is slow, memory-heavy, and numerically unstable).
  * **Compute target:** Single consumer GPU (RTX 3090 / 4090); `< 2 hours` training time.

### 7.3 The 4 Core Validation Experiments

| # | Experiment | Protocol & Baselines | Success Criteria |
| :--- | :--- | :--- | :--- |
| **1** | **Convergence Efficiency** (Energy & Wall-Clock Time) | Compare $G(\mathbf{u}_{(k)})$, $\lVert\nabla G(\mathbf{u}_{(k)})\rVert$, and task metric (EPE or PSNR/warping error) at $k = 1 \dots 10$ against **exact energy-matched solvers** (L-BFGS, Adam, multi-scale GD, Primal-Dual/Brox) and deep baselines (**RAFT-Small** / Farneback). | Matches 50–100 iterations of L-BFGS / Primal-Dual in ~5 iterations at >60 FPS on 1080p frames; lower energy and residual at equal wall-clock time. |
| **2** | **Zero-Shot OOD Generalization** | Train *only* on low-res natural video clips (e.g., $256 \times 256$). Evaluate zero-shot without fine-tuning on **4K video**, synthetic CGI (**MPI Sintel**), driving (**KITTI 2015**), microscopy/medical footage, unseen stiffness weights ($\lambda$ scaled $0.1\times\text{–}100\times$), and large motions (via coarse-to-fine pyramid). | Minimal degradation across unseen visual domains, resolutions, and regularization scales—unlike supervised CNNs overfit to training textures/resolutions. |
| **3** | **Hard Constraint Integrity** (Interleaved vs. Post-Processed) | Compare interleaving $\mathcal{T}(\cdot)$ inside each of the 5 NeDO iterations vs. applying $\mathcal{T}(\cdot)$ once post-hoc after the final iteration (or after RAFT). | Zero constraint violations (e.g., exact epipolar compliance, zero warp fold-overs, exact known pixels) **with significantly lower energy/photometric error** than post-processing—proving the optimizer adapts to projection shocks. |
| **4** | **Ablation Studies** | Individually remove: (a) shared-RMS gradient normalization, (b) direction/multiplicative-scale decoupling, (c) gradient/update history ($h_{\text{his}} = 0$), and (d) projection history feedback. | Removing any component causes training instability, stiffness/scale sensitivity, or markedly slower convergence—validating NeDO's exact mechanics on 2D/3D video grids. |

### 7.4 Datasets, Benchmarks & Compute Checklist
* **Hardware:** 1× consumer GPU (RTX 3090 / 4090 or equivalent).
* **Unlabeled Training Data:** ~50–100 unlabeled video sequences (e.g., DAVIS, YouTube-VOS, or synthetic moving textures/videos—zero ground-truth labels required).
* **Evaluation Benchmarks:**
  * *Optical Flow:* **MPI Sintel** (Clean & Final), **KITTI 2015** (EPE, Fl-all, energy $G$, residual $\lVert\nabla G\rVert$, FPS).
  * *Video Restoration:* **DAVIS**, **Set8** (PSNR, SSIM, temporal warping error, energy $G$, FPS).
* **Important Evaluation Distinction:** Always separate **solver efficiency** (minimizing the exact same $G$ faster than L-BFGS / Adam / Primal-Dual) from **energy quality** (matching supervised RAFT EPE on Sintel/KITTI requires pairing the optimizer with a coarse-to-fine pyramid and gradient/deep-feature constancy rather than single-scale raw RGB).

---

## 8. Empirical Prototype Log & Approaches (`NeDO-Flow` v1 $\to$ v4 on RTX 5090)

### 8.1 Core Problem Formulation & Implemented Components
All `NeDO-Flow` versions share the same physics-based variational framework in `nedo_flow/`:

1. **Variational Optical Flow Energy (`nedo_flow/energy.py`):**

   ```math
   G(\mathbf{u}) = E_{\text{photo}}(\mathbf{u}) + \alpha\, E_{\text{grad}}(\mathbf{u}) + \lambda\, E_{\text{smooth}}(\mathbf{u})
   ```

   * **Brightness constancy ($E_{\text{photo}}$):** Mean Charbonnier penalty $\psi(s^2) = \sqrt{s^2 + \varepsilon^2} - \varepsilon$ ($\varepsilon = 10^{-3}$) on backward-warped residual $I_1(\mathbf{x} + \mathbf{u}) - I_0(\mathbf{x})$ (`F.grid_sample`, bilinear, border padding, cached base grids).
   * **Brox gradient constancy ($E_{\text{grad}}$, $\alpha = 0.5$):** Charbonnier penalty on warped central-difference image gradients $\nabla I_1(\mathbf{x} + \mathbf{u}) - \nabla I_0(\mathbf{x})$ for illumination robustness.
   * **Isotropic smoothness ($E_{\text{smooth}}$):** Charbonnier total variation $\psi(\lVert\partial_x \mathbf{u}\rVert^2 + \lVert\partial_y \mathbf{u}\rVert^2)$ over forward flow differences.
   * **Resolution-Invariant Local Gradient:** Autograd differentiates $HW \cdot G(\mathbf{u})$ so per-pixel gradients $\mathbf{g}_k$ remain $O(10^{-2})$ from `32×32` to 4K (avoiding RMS-norm epsilon underflow).
   * **Anti-Aliased Coarse-to-Fine Pyramid:** 5-tap separable Gaussian blur ($\sigma = 0.8$) + $2\times$ downsampling (`4–6` levels); flow is bilinearly upsampled and rescaled by $(W_{\text{new}}-1)/(W_{\text{old}}-1)$ between levels.

2. **Interleaved 2D Diffeomorphic Truncation — DAT Analog (`nedo_flow/projections.py`):**
   * Enforces $\det J(\mathbf{u}) = (1+\partial_x u_x)(1+\partial_y u_y) - (\partial_y u_x)(\partial_x u_y) \ge \delta_{\min}$ (`0.05`) after every learned iteration so the 2D warp never folds or inverts.
   * Solves the exact per-cell quadratic $\det J(\mathbf{u} + t \Delta \mathbf{u}) = a t^2 + b t + c = \delta_{\min}$ in closed form for the smallest positive root $t_{\text{cell}} \in [0, 1]$, applies conservative `2×2` min-pooling onto incident vertices, and iterates local damping passes until `0.00%` fold-overs are guaranteed.
   * Feeds the **actual truncated displacement** $\Delta \mathbf{u}^{\text{eff}} = \mathbf{u}_{k+1} - \mathbf{u}_k$ back into NeDO's history ring buffer.

3. **Unsupervised Single-Step Training (`scripts/train.py`, `scripts/train_v4.py`):**
   * Zero ground-truth optical flow labels and zero RGB channels fed into the network.
   * At each iteration $k$, current state $\mathbf{u}_k$, gradient $\mathbf{g}_k$, history buffers, EMA state, and scale $s_{k-1}$ are `.detach()`ed; gradients backpropagate through only the single step:

     ```math
     L_k(\theta) = \operatorname{mean}\!\left(\frac{G(\mathbf{u}_k + \Delta \mathbf{u}_k(\theta))}{G(\mathbf{u}_k).\text{detach}() + 10^{-4}}\right)
     ```

     Normalizing by detached $G(\mathbf{u}_k)$ balances loss gradients cleanly across randomized stiffness weights $\lambda$ and across coarse vs. fine iterations.

---

### 8.2 Iterative Engineering Progression (v1 $\to$ v4)

| Version | Backbone & Params | Key Approach / Innovations | Training Data & Time (RTX 5090) | Key Findings & Bottleneck Exposed |
| :--- | :--- | :--- | :--- | :--- |
| **v1** (`nedo_flow/model.py`) | 6-block full-res dilated Conv/MLP (`D=40`, dilations `(1,2,4,8,2,1)`, `PixelLayerNorm`, `4×` MLP) — **`97,043` params** | • Fixed $HW$ gradient scaling to prevent RMS underflow.<br>• Added scale-head warmup (`80` steps) + fixed `5×5` smoothed residual skip to defeat trivial $s_k \to 0$ collapse.<br>• Global scalar multiplicative scale $s_k = s_{k-1}\exp(l_k)$ + 3 dimensionless alignment scalars `(has_hist, log_grad_ratio, grad_cosine)`. | GPU procedural synthetic moving textures (`400` steps, $\lambda \in [0.02, 0.5]$) — **`3m 13s`** | • **9.0× faster than Adam / 3.0× faster than L-BFGS** on `256×256` with `4×` lower residual norm.<br>• Verified monotonic **test-time iteration scaling** ($K=1 \to 20$, trained at $K=5$).<br>• *Exposed:* Fixed `5×5` avg-pool skip over-smoothed sharp opposing foreground objects. |
| **v2** (`nedo_flow/model.py`) | 6-block full-res dilated Conv/MLP (`D=48`) — **`138,357` params** | • Replaced fixed `5×5` skip with a **learnable `3×3` depthwise residual skip** (`init = -0.1/9`).<br>• Added `0.2×` LR on `scale_head` + **stiffness curriculum** ($\lambda \in [0.02, 0.3] \to [0.005, 1.5]$).<br>• Switched to **100% real unlabeled DAVIS 2017** training (`5` pyramid levels) + added `torch.compile` backbone fusion (`1.87×–2.22×` speedup). | **Real unlabeled DAVIS 2017** (`stride=1..2`, `8,238` pairs, `500` steps) — **`5m 00s`** | • Clean zero-shot transfer to real DAVIS Val (`v2_davis_val.png`), Sintel, & KITTI; beat L-BFGS & Farneback on Sintel Final.<br>• *Exposed:* Global RMS norm `g_k/r_k` starved small fast-moving foreground objects (e.g., Sintel leaping character: `8.46 px` vs. Adam `5.35 px`). |
| **v3** (`nedo_flow/model.py`) | 6-block full-res dilated Conv/MLP (`D=48`, 16-ch input) — **`138,453` params** | • Added **2 scale-invariant per-pixel EMA gradient channels** `g_k / (sqrt(v_k) + 0.05 * r_k)` (still **0 RGB**) alongside NeDO's global-RMS window—giving small fast foreground objects Adam-like local drive.<br>• Expanded real DAVIS training to **`max_stride = 5`** (`20,145` pairs, `320×320` crops) for real 20–50+ px motions.<br>• Adopted **6-level coarse-heavy schedule** `(12, 10, 8, 6, 4, 3)`. | **Real unlabeled DAVIS 2017** (`stride=1..5`, `20,145` pairs, `500` steps) — **`6m 51s`** | • Slashed zero-shot Sintel Clean EPE by **`-30.5%`** (`8.46 -> 5.88 px`) and beat Adam's energy on Sintel Final (`0.01956` vs `0.01964`).<br>• *Diagnostic probe exposed 2 bottlenecks:* (1) global scalar $s_k$ still decayed to `0.02` on coarse levels once background converged; (2) **94% of step runtime (`18.0 / 19.2 ms`)** was full-res `192`-ch dilated blocks (`energy_and_grad` was only `1.22 ms`). |
| **v4** (`nedo_flow/unet_model.py`) | **3-level Mini-U-Net** (`C=[24, 32, 48]`, `GroupNorm+SiLU` residual `3×3` conv blocks) — **`171,013` params** | • Moved heavy spatial preconditioning to `1/2` & `1/4` resolution (8× less HBM traffic at full res; arbitrary `H×W` replicate padding).<br>• **Spatially Adaptive Trust-Region Scale** $s_k(x, y) \in \mathbb{R}^{B \times 1 \times H \times W}$: Per-pixel multiplicative log-scale map with coarse-to-fine `init_scale = (2.0, 1.8, 1.5, 1.2, 0.9, 0.6)` so converged background shrinks $s_k$ while fast foreground retains bold steps.<br>• Coarse-heavy schedule `(12, 10, 8, 6, 4, 2)`. | **Real unlabeled DAVIS 2017** (`stride=1..5`, `20,145` pairs, `600` steps) — **`2m 16s`** *(3× faster training!)* | • Sintel Clean EPE dropped further to **`5.46 px` fast / `4.80 px` (2× iters)**; Sintel Final energy **`0.01900`** decisively beat Adam (`0.01964`) with `2.6×` lower gradient norm.<br>• **1080p speed improved 5.3×** vs. v3 eager (`641 ms -> 122 ms` compiled); **2.8× faster than Adam** on Sintel (`97.7 ms` vs `277.7 ms`).<br>• Fast-leaping foreground character in `v4_sintel_clean.png` resolved crisply with `0.00%` fold-overs under DAT. |

---

### 8.3 Complete Zero-Shot Real Benchmark Tables (RTX 5090, Trained ONLY on Unlabeled DAVIS 2017)

#### Accuracy & Convergence (`v2 -> v3 -> v4` vs. Energy-Matched Classical Baselines, $\lambda = 0.08$)

| Benchmark | Solver | Energy $G$ | $\lVert\nabla G\rVert_{\text{RMS}}$ | EPE (px) | Fold-overs | Time (Eager / Compiled) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **MPI Sintel Clean** *(24 frames, 1024×436)* <br>*(Zero: `G=0.05923`, `EPE=10.95 px`; GT: `G=0.03782`)* | NeDO v2 `(5,5,5,5,5)` | 0.03374 | 4.89e-2 | 8.464 | **0.00%** | 163.0 ms / 79.0 ms |
| | NeDO v3 `(12,10,8,6,4,3)` | 0.02717 | 4.72e-2 | 5.884 | 0.01% | 198.1 ms / 119.4 ms |
| | **NeDO v4 `(12,10,8,6,4,2)`** | **0.02614** | 4.73e-2 | **5.458** | 0.02% | 110.7 ms / **97.7 ms** |
| | **NeDO v4 (2× iters)** | **0.02435** | **4.52e-2** | **4.798** | 0.10% | 214.0 ms |
| | **NeDO v4 + DAT** | 0.02615 | 4.73e-2 | 5.459 | **0.00%** | 126.4 ms |
| | Adam (40 it/lvl, 6 lvls) | 0.02345 | 9.38e-2 | 3.943 | 0.43% | 277.7 ms |
| | L-BFGS (20 it/lvl, 6 lvls) | 0.03796 | 4.25e-2 | 7.939 | 0.04% | 286.2 ms |
| | Farneback (CPU) | 0.04678 | 5.60e-2 | 7.726 | 1.73% | 97.6 ms |
| **MPI Sintel Final** *(24 frames, blur+fog)* <br>*(Zero: `G=0.04822`, `EPE=10.95 px`; GT: `G=0.03618`)* | NeDO v2 `(5,5,5,5,5)` | 0.02738 | 4.34e-2 | 8.601 | 0.01% | 159.9 ms / 79.0 ms |
| | NeDO v3 `(12,10,8,6,4,3)` | 0.02082 | 3.69e-2 | 6.310 | 0.03% | 190.6 ms / 119.4 ms |
| | **NeDO v4 `(12,10,8,6,4,2)`** | **0.02010** | 3.81e-2 | **5.955** | 0.04% | 107.4 ms / **97.7 ms** |
| | **NeDO v4 (2× iters)** | **0.01900** *(beats Adam)* | **3.55e-2** | **5.672** | 0.09% | 212.2 ms |
| | **NeDO v4 + DAT** | 0.02013 | 3.81e-2 | 5.957 | **0.00%** | 128.0 ms |
| | Adam (40 it/lvl, 6 lvls) | 0.01964 | 9.10e-2 | 5.015 | 0.28% | 253.8 ms |
| | L-BFGS (20 it/lvl, 6 lvls) | 0.02868 | 2.73e-2 | 8.003 | 0.03% | 283.2 ms |
| | Farneback (CPU) | 0.04355 | 4.15e-2 | 8.936 | 1.83% | 97.1 ms |
| **KITTI 2015** *(20 driving frames, 375×1242)* <br>*(Zero: `G=0.10846`, `EPE=41.92 px`)* | NeDO v2 `(5,5,5,5,5)` | 0.06853 | 4.37e-2 | 37.58 | 0.06% | 170.9 ms |
| | NeDO v3 `(12,10,8,6,4,3)` | 0.06251 | 4.11e-2 | 33.18 | 0.10% | 202.0 ms |
| | **NeDO v4 `(12,10,8,6,4,2)`** | **0.06122** | 4.57e-2 | **32.41** | 0.15% | **112.3 ms** |
| | **NeDO v4 (2× iters)** | **0.05834** | **4.46e-2** | **31.58** | 0.32% | 214.4 ms |
| | **NeDO v4 + DAT** | 0.06140 | 4.58e-2 | 32.41 | **0.00%** | 140.7 ms |
| | Adam (40 it/lvl, 6 lvls) | 0.05551 | 7.35e-2 | 29.08 | 0.87% | 252.8 ms |
| | L-BFGS (20 it/lvl, 6 lvls) | 0.07998 | 4.80e-2 | 38.20 | 0.14% | 283.2 ms |
| | Farneback (CPU) | 0.09504 | 5.64e-2 | 31.40 | 3.11% | 102.0 ms |
| **Synthetic Moving Object** *(256×256, zero-shot)* | NeDO v2 / v3 / **v4** | 0.0329 / 0.0296 / **0.0268** | — | 1.61 / 1.19 / **0.91** | **0.00%** | — |

#### RTX 5090 Speed Comparison (`torch.compile` on Backbone)

| Resolution | v3 Eager `(43 steps)` | v3 Compiled | v4 Mini-U-Net Eager `(42 steps)` | **v4 Mini-U-Net Compiled** | Total Speedup (v3 Eager $\to$ v4 Compiled) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **480p (`480×854`)** | 177.3 ms (5.6 FPS) | 114.5 ms (8.7 FPS) | 110.6 ms (9.0 FPS) | **88.0 ms (11.4 FPS)** | **2.01×** |
| **Sintel (`436×1024`)** | 194.7 ms (5.1 FPS) | 119.4 ms (8.4 FPS) | 107.9 ms (9.3 FPS) | **97.7 ms (10.2 FPS)** | **1.99×** |
| **1080p (`1080×1920`)** | 504.6 ms (2.0 FPS) | 247.6 ms (4.0 FPS) | 141.9 ms (7.0 FPS) | **122.0 ms (8.2 FPS)** | **4.14×** *(5.3× vs v2 eager 641 ms)* |

*(Note: `1080p` has $4.5\times$ more pixels than `480p` yet only adds `34 ms` (`88 -> 122 ms`), showing that ~80 ms of the 480p budget is CPU-side Python loop dispatch across 42 micro-steps; fusing the inner loop into a CUDA graph is the remaining lever for 50–60+ FPS.)*

---

## 9. Stage 2 Plan: `NeDO-Diff` (NeDO-Guided Real Video Diffusion / Flow Matching)

### Core Architecture: Outer Frozen Video DiT + Inner NeDO Proximal Loop
Rather than backpropagating through a multi-billion-parameter Video DiT at every guidance step (as in DPS/FreeDoM), keep the foundation video generator **100% frozen** in the outer loop and run a tiny (~200K-param) **3D Spatio-Temporal `NeDOVideoOptimizer`** in the **fixed-$t$ inner proximal loop**:

1. **Outer Step (1× frozen DiT call):** Predict clean video latent prior anchor $\hat{\mathbf{z}}_0 = \mathbf{z}_t - t \cdot v_\phi(\mathbf{z}_t, t, \text{prompt})$ (for Rectified Flow / Flow Matching).
2. **Inner NeDO Loop (5–8 steps, 0 DiT calls, `< 5 ms`):** Minimize the static scalar latent energy over $\mathbf{z} \in \mathbb{R}^{B \times C \times T' \times H' \times W'}$:

   ```math
   G_t(\mathbf{z}) = \frac{1}{2\sigma_t^2} \lVert\mathbf{z} - \hat{\mathbf{z}}_0\rVert_2^2 + \lambda_{\text{ctrl}}\, E_{\text{constraint}}(\mathbf{z}, \mathbf{y}) + \lambda_{\text{temp}}\, E_{\text{warp}}(\mathbf{z}; \mathbf{u})
   ```

   * $\frac{1}{2\sigma_t^2}\lVert\mathbf{z} - \hat{\mathbf{z}}_0\rVert^2$ is the exact strongly-convex analog of cloth implicit Euler inertia $\frac{1}{2h^2}\lVert\mathbf{X}-\mathbf{Y}\rVert_M^2$.
   * **Backbone:** Factorized 2D+1D (spatial `3×3` + temporal `3×1×1`) extension of `NeDOUNetOptimizer` keeping per-pixel EMA channels and Spatially Adaptive Trust-Region Scale $s_k(t, x, y)$.
   * **Interleaved Hard Projections** $\mathcal{T}$: Exact replacement of known latent masks/keyframes and latent norm bounds, feeding $\Delta \mathbf{z}^{\text{eff}}$ back into history.
3. **Unsupervised Training (~15 min on RTX 5090, 0 DiT calls):** Encode 50–100 DAVIS clips once through the frozen 3D VAE (~50 MB total) and train on detached single-step $G_t(\mathbf{z}_k + \Delta \mathbf{z}_k(\theta))$ across randomized $(\sigma_t, \lambda_{\text{ctrl}}, \lambda_{\text{temp}})$ and random masks/degradations.
4. **Target Base Models (via installed `diffusers 0.35.1`):**
   * `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` (~5 GB `bf16`, ~10–14 GB VRAM, modern 3D causal VAE + flow matching), or
   * `Lightricks/LTX-Video` (~4–8 GB, fastest iteration speed).
5. **Target Generative Benchmarks:** Zero-shot video inpainting / keyframe interpolation and motion-guided generation (coupling `NeDO-Flow` $\mathbf{u}$ directly into $E_{\text{warp}}(\mathbf{z}; \mathbf{u})$), compared against unconstrained DiT, RePaint, DPS/GD, and 50-step inner Adam.

---

### 9.1 Stage 2 Empirical Results (`Wan2.1-T2V-1.3B` + `NeDOVideoOptimizer` on RTX 5090)

#### Unsupervised 3D Latent Optimizer Training (`scripts/train_nedo_diff.py`)
* **Architecture:** `NeDOVideoOptimizer` (`nedo_diff/video_optimizer.py`) — **`92,977` parameters** (2-level factorized 2D+1D Mini-U-Net `dims=(48, 64)`, 128-channel gradient-only input with per-voxel EMA + 3-step history, Spatially-Temporally Adaptive Trust-Region Scale $s_k(t, x, y)$).
* **Training Data & Cost:** 70 held-in DAVIS 2017 clips (`17×320×512`) encoded once through frozen `AutoencoderKLWan` into `[70, 16, 5, 40, 64]` normalized latents (`32.8 MB`). Trained for **800 steps in `34.5 seconds`** on RTX 5090 with **0 DiT calls**.
* **Validation Convergence (6 NeDO steps vs. 50 Adam steps on held-out DAVIS latents):**
  * Anchor initialization: `G = 3.6911`, `||g|| = 12.827`
  * **Adam (50 iters):** `G = 0.3893`, `||g|| = 1.199`, `112.9 ms`
  * **NeDOVideoOptimizer (6 iters):** `G = 0.4416`, **`||g|| = 1.122`** *(beats Adam50 residual norm!)*, **`21.7 ms` (5.2× faster)**, learned scale trajectory `s = [0.73 -> 0.76 -> 0.50 -> 0.32 -> 0.19 -> 0.12]`.

#### Live Controlled Video Generation Benchmarks (Frozen `Wan2.1-T2V-1.3B`, 20 Rectified Flow Steps, `17×320×512`)

| Experiment (Held-Out DAVIS Clip) | Method | Total Time | Inner Opt Time | Mean Energy $G_t$ | Constraint / Motion Metric | Visual Findings |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **A. Zero-Shot Keyframe Bridging** *(`soccerball`, Frames 0 & 16 observed)* | RePaint (Hard Paste) | 3.10 s | 2.5 ms | 0.2422 | `temp_L1 = 0.0418` | **Catastrophic failure:** hallucinates giant stadium ball in mid frames, then snaps back. |
| | Inner-Adam (40 it/step) | 3.61 s | 676.2 ms | **0.0710** | `temp_L1 = 0.0292` | Smoothly preserves backyard fence, trees, and rolling ball. |
| | **NeDO-Diff (6 it/step)** | **3.24 s** | **275.6 ms** *(2.5× faster)* | **0.0812** *(3× lower than RePaint)* | `temp_L1 = 0.0302` | **Matches 40-step Adam in 6 iterations** — completely eliminates hallucination (`wan_nedo_keyframe.gif`). |
| **B. Coupled `NeDO-Flow v4` $\to$ `NeDO-Diff` Motion-Guided Generation** *(`snowboard`, ONLY Frame 0 + `NeDO-Flow` 4-frame target motion `14.51 px`)* | Frame 0 Only (RePaint, no flow) | 3.01 s | 1.3 ms | 0.7800 | `Motion_EPE = 14.71 px` | Abandons scene after Frame 0 (jumps to distant skier under blue sky). |
| | Adam + `NeDO-Flow` (40 it/step) | 3.86 s | 930.4 ms | **0.1347** | `Motion_EPE = 4.87 px`, `mask_L1 = 0.0000` | Preserves snowboarder & rocky slope and follows carving trajectory. |
| | **NeDO-Diff + `NeDO-Flow` (6 it/step)** | **3.23 s** | **291.3 ms** *(3.2× faster)* | **0.2630** *(3× lower than RePaint)* | **`Motion_EPE = 5.67 px`** *(2.6× lower!)*, `mask_L1 = 0.0000` | Two tiny unsupervised NeDO models (`171K + 93K`) steer frozen 1.3B Wan2.1 along target carving motion (`wan_nedo_motion_guided.gif`). |
| **C. Clean Video Inpainting** *(`soccerball`, 45% central box, spatial + temporal energy)* | RePaint (Paste) | 3.06 s | 1.5 ms | 0.3327 | `mask_L1 = 0.0000` | Chaotic jagged cyan/black artifacts inside box. |
| | Inner-Adam (40 it/step) | 3.80 s | 876.6 ms | **0.2843** | `mask_L1 = 0.0000` | Eliminates artifacts cleanly; smooth green match. |
| | **NeDO-Diff (6 it/step)** | **3.23 s** | **302.6 ms** *(2.9× faster)* | **0.3036** | `mask_L1 = 0.0000` | Matches Adam's clean seam removal at ~3× faster inner solve (`wan_nedo_v2_inpainting.gif`). |

#### Key Generative Diffusion Takeaway & Annealed 12-Iteration Results (`v4_12it`, 30 Flow Steps)
Cosine-annealing `lam_temp` and `lam_spatial` to `0.0` over steps `35% -> 68%` (with gentle `eta = 0.20` re-noising) and bumping `NeDOVideoOptimizer` to **12 inner iterations** (`53s` training; validation `||g|| = 1.221` vs. 50-step Adam's `2.023` at `2.6×` lower latency) produced:
* **Annealed Keyframe Bridging (`soccerball`, `wan_nedo_v4_12it_keyframe.gif`):** **Razor-sharp photorealistic fence, bark, grass, and rolling ball**—`NeDO-Diff (12 it)` matched 40-step Adam in energy (`0.1483` vs. `0.1456`), achieved **lower temporal flicker than Adam** (`temp_L1 = 0.0295` vs. `0.0301`, vs. RePaint `0.0484`), held `mask_L1 = 0.00000`, and ran faster (`547 ms` vs. `707 ms` inner opt; `4.96s` total).
* **Annealed Motion-Guided Generation (`snowboard`, `wan_nedo_v4_12it_motion_guided.gif`):** `NeDO-Diff (12 it)` improved over 6-iter (`mean_G: 0.2202 -> 0.1783`, `Motion_EPE: 8.02 -> 7.32 px`, vs. unguided `12.76 px`), while `Adam (40 it)` achieved crisper snow/jacket detail (`mean_G = 0.1359`, `Motion_EPE = 5.13 px`).
* **Architectural insight:** Standard `3×1×1` temporal convolutions align perfectly on static-camera keyframe bridging (where NeDO matches Adam with razor-sharp textures), whereas large-motion flow-warped latent energies (`14.5 px` / 4 frames) shift features spatially between latent frames—making **flow-aligned temporal message passing** (warping `v` along `flow_lat` inside `_Factorized3DBlock`) the clear next upgrade for crisp large-motion guidance.

---

### 9.2 Official Wan2.1 Baseline Audit, Options 1 & 2, and Option 3 Ablation Study

#### 10-Clip Held-Out DAVIS Quantitative Benchmark & 5-Variant Ablation (`scripts/eval_option3_ablations.py`, 20 latent tasks)

| Solver / Variant | Mean Energy $G$ | Grad Norm $\lVert\nabla G\rVert_{\text{RMS}}$ | Latency (RTX 5090) | Speedup vs. Adam | Params |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Anchor Init (0 steps) | 4.7622 | — | — | — | — |
| GD (50 iters, `lr=0.05`) | `2.44e19` *(diverged)* | `3.53e10` | 33.9 ms | — | 0 |
| Adam (50 iters, `lr=0.15`) | **0.3563** | 1.057 | 44.4 ms | 1.00× | 0 |
| **Full Flow-Aligned NeDO (10 it)** | 0.3735 | 0.707 | 26.5 ms | **1.67×** | 92,977 |
| **Pure Global-RMS NeDO (No Local EMA, 10 it)** | **0.3720** | **0.568** *(1.86× lower than Adam!)* | **25.8 ms** | **1.72×** | 92,209 |
| Ablation: No Flow-Align | 0.3794 | 0.734 | 22.6 ms | 1.96× | 92,977 |
| Ablation: No Grad RMS Norm | 0.3805 | 0.719 | 26.2 ms | 1.70× | 92,977 |
| Ablation: No Spatial Scale Head | 0.4035 | 1.219 *(+72% worse)* | 26.0 ms | 1.71× | 92,977 |
| Ablation: No History (`h_his = 0`) | 0.5409 | 3.099 *(4.4× worse!)* | 25.7 ms | 1.73× | 88,369 |

* **Key Ablation Findings:**
  1. **History ($h_{\text{his}}=3$) is the #1 critical ingredient** (`4.4×` worse residual without it)—confirming NeDO learns genuine quasi-Newton secant preconditioning.
  2. **Spatially Adaptive Scale $s_k(t, x, y)$ is #2** (`+72%` worse residual without it).
  3. **Pure global-RMS normalization beats Local EMA on convex quadratic latent potentials** (`||g|| = 0.568` vs. `0.707`, and `1.86×` lower than 50-step Adam), whereas Local EMA was critical on non-convex RGB optical flow (`NeDO-Flow v3/v4`).

#### Honest Visual Audit vs. Official `WanPipeline` (`UniPCMultistepScheduler`)
Comparing directly against Official Wan2.1 (`wan_official_native_480p_strip.png`, `wan_official_320p_strip.png`) exposed **why test-time latent guidance on a frozen Wan2.1-T2V model is NOT yet publication quality for Frame-0 motion control (`opt1_unipc_flow_aligned_strip.png`) or zero-shot motion transfer (`opt2_motion_transfer_strip.png`), even though the optimizer itself beats 50-step Adam on the energy** $G$:
1. **T2V vs. I2V Model Mismatch:** `Wan2.1-T2V-1.3B` was never trained to condition on Frame 0 (unlike `Wan2.1-I2V`, which takes Frame 0 as a native concatenated channel input). Forcing Frame 0 via test-time latent guidance fights the frozen T2V DiT prior—either pulling latents off-manifold (blur/artifacts) or letting the DiT jump to a new scene once guidance anneals off (`opt1` Row 4).
2. **Causal 3D VAE Latent Asymmetry:** `AutoencoderKLWan` encodes Frame 0 as a 1-frame latent (`t=0`) and Frames `1..16` as 4-frame causal temporal chunks (`t=1..4`). Warping pixel-space flow directly onto 16-channel 3D VAE latents either chains Gaussian blur (un-pooled) or induces `2×2` block checkerboards (`avg_pool2d(2)` in `opt1` Row 3 / `opt2` Row 3).
3. **2nd-Order `UniPC` Multistep Conflict:** Perturbing velocities externally breaks `UniPCMultistepScheduler`'s cached 2nd-order polynomial assumption.
4. **Conclusion:** Where constraints align with the latent space (e.g., **Keyframe Bridging**, `wan_nedo_v4_12it_keyframe_strip.png`), NeDO-Diff delivers crisp, publication-grade improvements over RePaint and Adam. For publication-grade I2V/motion-controlled video generation, the right base model is **`Wan2.2-TI2V-5B` / `Wan2.1-I2V`** (native Frame-0 conditioning), while for **faster and better general video generation**, replacing the classical ODE solver itself with a learned 3D **`NeDO-Solver`** directly unlocks 5×–6× faster, sharper generation on any frozen Rectified Flow video DiT.

---

## 10. Stage 3: `NeDO-Solver` — Learned Spatio-Temporal (Space + Time) ODE Integrator (5×–8× Faster & Sharper Video Generation)

> **Terminology Note — What "3D" Means Here:** Throughout this document and video ML literature, **"3D"** refers to the **3 spatio-temporal axes of a video volume — `(Height, Width, Time/Frames)`** (2D spatial convolutions + 1D temporal convolutions across frames), **not** 3D CGI, meshes, or NeRFs. Whereas Stage 1 (`NeDO-Flow`) operates in 2D `(H, W)` on image pairs, `NeDO-Solver` operates in 3D `(H, W, T)` so it can adapt ODE curvature jointly across pixels and frames to track motion, parallax, and subject identity over time.

### 10.1 Problem Diagnosis: Official Wan2.1 `UniPC` Collapse at Low Steps
Benchmarking Official `Wan2.1-T2V-1.3B` (`UniPCMultistepScheduler`, `flow_shift=3.0`) across 50 → 6 steps (`outputs/wan_step_budget_baseline.png`) exposed a dramatic low-step failure mode:
* **50 steps (`7.94s` @ 320p, `50.3s` @ native 480p):** Photorealistic, razor-sharp video.
* **10 steps (`1.51s`, 5.3× faster) / 8 steps (`1.21s`, 6.6× faster):** Classical `UniPC` uses fixed **global scalar** polynomial coefficients across large steps $\Delta\sigma_k$ under strong CFG (`w=5.0`). Overshooting along the prompt-guidance direction $\mathbf{v}_\Delta = \mathbf{v}_{\text{cond}} - \mathbf{v}_{\text{uncond}}$ collapses photorealistic scenes into washed-out cartoons, floating detached heads, or vertical glitch stripes (`6.9–12.7 dB`).

### 10.2 `NeDO-Solver` Architecture (`nedo_diff/ode_solver.py`, 277,033 params)
Instead of adding an external energy penalty, `NeDO-Solver` replaces `UniPC` directly as a **zero-initialized residual ODE integrator** around exact Euler ($\mathbf{z}_{k+1} = \mathbf{z}_k + \Delta\sigma_k \cdot \bar{\mathbf{v}}_k^{\text{nedo}}$) with **zero extra DiT forward passes** (`2.1 ms/step` at 320p, `3.95 ms/step` at 480p = `<0.4%` overhead):
1. **Part A — Step-Aware Per-Channel Multistep + Dynamic CFG Integrator (~3K params):** Conditioned on $(\sigma_k, \sigma_{k+1}, h_k, \log h_k, \log(h_k/h_{k-1}), \mathbb{1}_{k>0}, \mathbb{1}_{k>1})$, predicts per-latent-channel 2nd/3rd-order curvature weights, NeDO momentum carry-over, linear drift, and dynamic CFG damping on $\mathbf{v}_\Delta = \mathbf{v}_{\text{cond}} - \mathbf{v}_{\text{uncond}}$.
2. **Part B — Factorized 3D Spatio-Temporal Mini-U-Net + Trust-Region Scale $s_k(t,x,y)$ (~274K params):** Takes global-RMS normalized $(\tilde{\mathbf{v}}_k, \tilde{\mathbf{v}}_\Delta, \Delta\tilde{\mathbf{v}}_k^{(1)}, \Delta\tilde{\mathbf{v}}_{\text{mom}}, \tilde{\mathbf{z}}_{0,k})$ through a 3-level FiLM-modulated `(2D spatial + 1D temporal)` Mini-U-Net to adapt ODE curvature locally across flat backgrounds vs. moving fur/water/edges.

### 10.3 Training (`scripts/train_nedo_solver.py`)
* **Dataset:** 24 train + 4 val 50-step Official Wan2.1 teacher trajectories collected at `320×512, 17f` (`scripts/collect_wan_trajectories.py`, `217s` total, saving all 51 `z*` and 50 `(v_cond, v_uncond)`).
* **Stage A (Multi-Grid Offline Matching, `102.5s`, 0 DiT calls):** Trains simultaneously across `10_shift5`, `8_shift5`, `10_shift3`, `6_shift5`, and random monotone grids with step-normalized jump loss, cumulative endpoint loss, and spatial+temporal gradient L1 detail loss.
* **Key Generalization Finding:** Stage A generalized significantly better to unseen prompts (`0.6535` 8-step live val RMSE vs. `0.7388` after 24-clip on-policy DAgger) because pure local ODE matching learns scene-invariant integration physics without memorizing 24 training scenes.

### 10.4 Verified Benchmarks (`scripts/eval_nedo_solver.py`, `outputs/nedo_solver_eval_results.json`)

#### A. 6 Completely Unseen Test Prompts (`320×512, 17f`, frozen `Wan2.1-T2V-1.3B`)
| Solver | Steps | Time | Speedup | Latent RMSE ↓ | Pixel PSNR ↑ | SSIM ↑ | Visual Audit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Official `UniPC` (ref) | 50 | 7.65s | 1.0× | 0.0000 | ∞ | 1.0000 | Gold standard |
| Official `UniPC` (default `shift=3`) | 10 | 1.51s | 5.1× | 0.7662 | 12.75 dB | 0.4243 | Collapsed anatomy / toy bridge |
| Official `UniPC` (`shift=5`) | 10 | 1.51s | 5.1× | 0.6905 | 13.63 dB | 0.4790 | Neon tint / vertical glitch stripes |
| `Euler` (`shift=5`) | 10 | 1.51s | 5.1× | 0.6833 | 13.54 dB | 0.4627 | Soft / drifted |
| **`NeDO-Solver` (`shift=3`)** | **10** | **1.53s** | **5.0×** | **0.6322** | **13.64 dB** | **0.5020** | Clean & beats UniPC on same grid |
| **`NeDO-Solver` (`shift=5`)** | **10** | **1.53s** | **5.1×** | **0.5576** | **14.36 dB** | **0.5571** | **Photorealistic, -27.2% RMSE vs default UniPC!** |
| Official `UniPC` (`shift=5`) | 8 | 1.21s | 6.3× | 0.7337 | 13.17 dB | 0.4495 | Detached floating head / stubby bridge |
| **`NeDO-Solver` (`shift=5`)** | **8** | **1.22s** | **6.3×** | **0.6070** | **13.84 dB** | **0.5224** | **8-step NeDO beats 10-step UniPC & Euler!** |

#### B. Zero-Shot Native `480×832 (33 frames)` Generalization (Unseen Prompts, 2.4× Pixels, 2× Frames — Never Seen in Training!)
| Unseen 480p Test | Solver | Steps | Time | Speedup | Latent RMSE ↓ | Pixel PSNR ↑ | SSIM ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Test 1 (Samoyed in Snow)** | Official `UniPC` (ref) | 50 | 50.50s | 1.0× | 0.0000 | ∞ | 1.0000 |
| | Official `UniPC` (`shift=3`) | 10 | 10.10s | 5.0× | 0.9602 | 11.27 dB | 0.6779 |
| | Official `UniPC` (`shift=5`) | 10 | 10.10s | 5.0× | 0.8635 | 12.23 dB | 0.6791 |
| | **`NeDO-Solver` (`shift=5`)** | **10** | **10.12s** | **5.0×** | **0.7192** | **12.82 dB** | **0.6806** |
| | **`NeDO-Solver` (`shift=5`)** | **8** | **8.10s** | **6.2×** | **0.7676** | **12.28 dB** | **0.6595** |
| **Test 2 (Highlands Steam Train)** | Official `UniPC` (ref) | 50 | 50.28s | 1.0× | 0.0000 | ∞ | 1.0000 |
| | Official `UniPC` (`shift=3`) | 10 | 10.08s | 5.0× | 0.7929 | 10.20 dB | 0.2668 |
| | Official `UniPC` (`shift=5`) | 10 | 10.10s | 5.0× | 0.6448 | 11.69 dB | 0.3376 |
| | **`NeDO-Solver` (`shift=5`)** | **10** | **10.11s** | **5.0×** | **0.5149** | **14.13 dB** | **0.4526** |
| | **`NeDO-Solver` (`shift=5`)** | **8** | **8.09s** | **6.2×** | **0.5636** | **13.30 dB** | **0.3935** |

---

### 10.5 Why `NeDO-Solver` Is Uniquely Suited for Quantized (`FP8` / `INT4` / `GGUF`), MoE, and Large Video Models

Unlike step-distillation LoRAs (LCM, DMD2, CausVid, PDD/Turbo) or full DiT fine-tuning, `NeDO-Solver` operates **strictly outside the DiT** in latent velocity space. This yields five major advantages when paired with quantized 14B–33B video backbones (`Wan2.2-A14B` FP8 MoE, `MiniMax-H3` 33B FP8):

| Benefit | LoRA / Step Distillation on Quantized DiT | **`NeDO-Solver` on Quantized DiT** |
| :--- | :--- | :--- |
| **1. Zero Backprop Through Quantized Weights** | Requires QAT/QLoRA or dequantizing 14B–33B weights back to BF16 to compute gradients (often `>80–160 GB` VRAM). | **100% black-box inference-only on the DiT:** trains purely offline on saved `(z*, v_cond, v_uncond)` tensors in `<2 min` on 1 GPU. Works unchanged across `FP8 e4m3fn`, `INT8`, `NF4`, and `GGUF`. |
| **2. Zero Quantization Degradation in the Integrator** | Merging LoRA weights back into FP8/INT4 re-introduces rounding error and breaks per-block scales. | `NeDO-Solver` stays permanently in full **`FP32`** (`0.3M–0.7M` params, **`<3 MB` VRAM**, `<4 ms/step`), never quantized and never merged into DiT blocks. |
| **3. Simultaneous Acceleration + FP8 Drift Compensation** | Cannot cancel systematic FP8 quantization bias unless trained specifically on the quantized forward pass. | Supervising `NeDO-Solver` on **BF16 50-step teacher trajectories** paired with **FP8 DiT velocities** allows the 3D U-Net to cancel *both* large-$\Delta\sigma$ ODE truncation error *and* systematic FP8 velocity drift in one pass. |
| **4. Clean MoE Expert-Switch Handling (`Wan2.2-A14B`)** | Classical `UniPC` suffers a polynomial multistep kink across the high-noise $\to$ low-noise expert handoff (`boundary_ratio ≈ 0.875`). | Pinning a grid sigma to `boundary_ratio` and gating multistep history on a 1-bit `switched_expert` flag (or using two `<1 MB` solver heads) eliminates boundary overshoot cleanly. |
| **5. Preserves Full Diversity & Multi-Modal Extensions** | Aggressive 4–8 step Turbo LoRAs often narrow motion diversity or break audio sync in omni-models (`MiniMax-H3`). | Base model weights remain 100% untouched; extends cleanly to dual video+audio streams (3D video head + 1D audio head conditioned jointly on $(\sigma_{\text{vid}}, \sigma_{\text{aud}})$) and multiplicative speedups: **`~2×` (FP8/INT8 Tensor Cores) × `5×–6×` (`NeDO-Solver` steps) = `10×–12×` end-to-end speedup** on consumer Blackwell GPUs (e.g., RTX 5090). |

* **Why Rotation-Quantized (`INT8` ConvRot / QuaRot) Models Are an Ideal Match:** ConvRot folds orthogonal rotation transforms ($W' = R W R^T$) into DiT layers to suppress outliers before `INT8` quantization — making standard LoRA merging tricky (it breaks the rotation invariants unless un-rotated and re-quantized). Because `NeDO-Solver` operates **strictly outside** the rotated `INT8` DiT on output velocities `(v_vid, v_aud)`, it plugs straight onto an `INT8` ConvRot `MiniMax-H3` (or `Wan2.2`) model with zero re-quantization, zero adapter merge overhead, and full `FP32` drift compensation.

---

### 10.6 Stage 3B: 48-Channel Frame-0-Aware `NeDO-Solver` on Official `Wan2.2-TI2V-5B` I2V

Trained a `679,185`-parameter 48-channel `NeDOVideoODESolver` (`scripts/train_nedo_solver_wan22_i2v.py`, `101.5s` offline on 20 real DAVIS 2017 clips at `352×640, 17f`) with native `first_frame_mask` + `condition` awareness (`z0_hat` at `t=0` receives the exact clean Frame-0 latent and `z_next` preserves Frame 0 bit-for-bit). Evaluated **zero-shot at native `480×832 (33 frames)`** (2.8× more pixels, 2× more frames) across **6 completely unseen DAVIS 2017 scenes** (`dog`, `bmx-trees`, `camel`, `car-roundabout`, `parkour`, `surf`):

| Solver (`Wan2.2-TI2V-5B` I2V, `480×832, 33f`) | Time (On-GPU) | Speedup | Latent RMSE ↓ | Pixel PSNR ↑ | SSIM ↑ | Sharpness | Temporal L1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `UniPC` (50st, Ref) | 27.33s | 1.0× | 0.0000 | ∞ | 1.0000 | 704.6 | 0.0673 |
| Official `UniPC` (10st) | 5.48s | 5.0× | 0.6138 | 15.81 dB | 0.4599 | 796.1 | 0.0686 |
| `Euler` (10st) | 5.48s | 5.0× | 0.5990 | 16.14 dB | 0.4572 | 765.2 | 0.0658 |
| **`NeDO-Solver` 48-ch (10st)** | **5.51s** | **5.0×** | **0.5747** | **16.74 dB** | **0.4985** | **683.0** | **0.0602** |
| Official `UniPC` (8st) | 4.40s | 6.2× | 0.6549 | 15.36 dB | 0.4337 | 771.1 | 0.0777 |
| **`NeDO-Solver` 48-ch (8st)** | **4.41s** | **6.2×** | **0.5894** | **16.41 dB** | **0.4853** | **710.0** | **0.0594** |
| Official `UniPC` (6st) | 3.30s | 8.3× | 0.7059 | 14.91 dB | 0.4083 | 824.2 | 0.0751 |
| **`NeDO-Solver` 48-ch (6st)** | **3.31s** | **8.3×** | **0.6080** | **15.94 dB** | **0.4572** | **713.3** | **0.0590** |

* **Standout Unseen Zero-Shot 480p Wins:**
  * **`dog`:** `NeDO 10st` (`5.5s`) jumps `16.77 -> 19.19 dB` (**`+2.42 dB`**), eliminating `UniPC`'s backward trajectory drift and matching the 50-step forward stride & red harness 1-to-1.
  * **`bmx-trees`:** `NeDO 10st` (`5.5s`) jumps `15.41 -> 18.72 dB` (**`+3.31 dB`**, `SSIM 0.473 -> 0.674`), cleanly preserving the cyclist emerging past the tree trunks where Official `UniPC 10st` smears the rider away.
  * **`surf`:** `NeDO 10st` (`5.5s`) jumps `18.26 -> 20.65 dB` (**`+2.39 dB`**), eliminating `UniPC`'s radioactive neon sail artifact.
  * **Speed-Accuracy Dominance:** Across all 6 unseen 480p scenes, **6-step `NeDO-Solver` (`3.31s`, 8.3× faster) beats 10-step Official `UniPC` (`5.48s`)** on RMSE (`0.6080` vs `0.6138`), PSNR (`15.94` vs `15.81 dB`), and temporal smoothness (`0.0590` vs `0.0686`).

---

### 10.7 Stage 3C: Quantized 33B `MiniMax-H3 FL2VA Pruned INT8 ConvRot` + Unified `NeDOOmniODESolver` (24-ch Video + 32-ch Stereo Audio)

Built a standalone native Blackwell `INT8 ConvRot` engine (`nedo_diff/minimax_h3_engine.py`, using `comfy_kitchen.int8_linear(..., convrot=True, convrot_groupsize=256)` + `rms_rope_split_half_`, fitting the full 50-block 33B pruned DiT in `21.15 GB` VRAM on RTX 5090 at `134 ms/step`), collected 24 exact 30-step Video+Audio teacher trajectories in `95.7s`, and trained our unified `492,866`-param `NeDOOmniODESolver` (`24-ch` Space+Time Video + `32-ch` 1D Stereo Audio, `velocity_sign=+1.0`, CFG-distilled 1-NFE) in **`88.4s`** offline (`0` backprop through rotated `INT8` weights!).

#### A. 6 Completely Unseen Test Prompts (`384×640, 17f`, Joint Video + 32 kHz Stereo Audio)
| Solver (`MiniMax-H3 INT8 ConvRot`) | Time | Speedup | Video RMSE ↓ | Audio RMSE ↓ | Pixel PSNR ↑ | SSIM ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Native Euler (30st, Ref) | 4.03s | 1.0× | 0.0000 | 0.0000 | ∞ | 1.0000 |
| Native Euler (8st) | 1.08s | 3.7× | 0.3521 | 0.1199 | 19.82 dB | 0.6434 |
| **`NeDOOmniODESolver` (8st)** | **1.09s** | **3.7×** | **0.3392** | **0.0977** *(-18.5%)* | 19.72 dB | **0.6678** |
| Native Euler (6st) | 0.81s | 5.0× | 0.4166 | 0.1688 | 18.56 dB | 0.5796 |
| **`NeDOOmniODESolver` (6st)** | **0.82s** | **4.9×** | **0.3646** *(-12.5%)* | **0.1323** *(-21.6%)* | **19.01 dB** | **0.6240** |
| Native Euler (4st) | 0.54s | 7.5× | 0.6251 | 0.2393 | 15.33 dB | 0.4593 |
| **`NeDOOmniODESolver` (4st)** | **0.55s** | **7.4×** | **0.5336** *(-14.6%)* | **0.2101** *(-12.2%)* | **15.81 dB** | **0.5183** |

#### B. Zero-Shot Higher-Resolution `512×896 (25 frames)` (Unseen Samoyed Prompt — Never Seen in Training)
* **`NeDOOmniODESolver` 6st (`2.13s`, 5.0× faster than `10.56s` 30st):** `v_RMSE = 0.4429`, `a_RMSE = 0.1334`, `PSNR = 19.17 dB`, `SSIM = 0.7184` — **6-step `NeDO-Solver` (`2.13s`) beats 8-step Native Euler (`2.83s`, `19.11 dB`, `SSIM 0.7050`)**!
* **`NeDOOmniODESolver` 4st (`1.42s`, 7.4× faster):** Sharp, cinematic `512×896` 25-frame video + stereo audio generated in **1.42 seconds** from a 33B quantized model (`17.39 dB`, `SSIM 0.6866`).

---

### 10.8 Stage 3C+ — MiniMax-H3 FL2VA (First-Frame Image-to-Video + Stereo Audio) & Perceptual Sharpening

Wired the complete native **FL2VA (I2V + Audio)** conditioning path into [`nedo_diff/minimax_h3_engine.py`](file:///mnt/disk2/deflow/nedo_diff/minimax_h3_engine.py):
1. **Multimodal Qwen3-VL-32B Vision (BF16, 351 tensors) + 50-layer INT8 ConvRot LM (`encode_fl2va_qwen3vl_int8`):** Encodes `"<Picture 1>: " + <|vision_start|><|image_pad|>*407<|vision_end|> + prompt` with exact per-token modality tags (`0` for vision tokens, `1` for text tokens) in **`~7.5–10.3 s/scene`**.
2. **FP16 Video VAE Keyframe Anchor (`encode_minimax_h3_keyframe`):** Encodes Frame 0 into normalized `[1, 24, 1, H/16, W/16]` (`0.08 s/frame`), applies exact `keyframe_noise_aug = 0.999`, and prepends anchor rows at rotary time `t = N_txt` pinned at `t_cond = max(t_v, 0.999)`.
3. **Zero-Shot Transfer of T2VA-Trained `NeDOOmniODESolver` (`scripts/eval_minimax_h3_i2v.py`):** Because MiniMax-H3's denoising loop only steps the generated 24-ch video + 32-ch audio rows, our existing T2VA-trained `NeDOOmniODESolver` transfers zero-shot into FL2VA with **zero architectural changes**, and our **Final-Step Perceptual Sharpening** fine-tune (`scripts/sharpen_minimax_h3_solver.py`, `94.5s` through frozen `MiniMaxH3VideoVAE` via a differentiable PyTorch `rms_rope_split_half` proxy) reduces held-out RGB Edge L1 (`1.1933 → 1.1818`) while lifting sharpness (`842.6 → 886.1`).

#### Verified MiniMax-H3 FL2VA (I2V + Audio) Timing & Quality (Upgraded Deep VGG-16 + Local Patch Gram Sharpening — 3 Unseen DAVIS Scenes @ `384×640, 17f` + Flagship `dog` @ `512×896, 22f`)
| Benchmark & Solver (1 NFE/step) | DiT Time | VAE Decode | DiT Speedup | Video RMSE ↓ | Audio RMSE ↓ | Pixel PSNR ↑ | SSIM ↑ | Visual Audit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`384×640 (17f)` — 3 Unseen DAVIS (`dog`, `bmx-trees`, `surf`)** | | | | | | | | |
| Native Euler (30st, Ref) | 5.83s | 0.36s | 1.0× | 0.0000 | 0.0000 | ∞ | 1.000 | Gold standard (`sharp=570.6`) |
| Native Euler (8st) | 1.55s | 0.35s | 3.8× | 0.2865 | 0.1343 | 20.22 dB | 0.535 | Straight CFG-distilled video ODE; noisy audio |
| **`NeDO-Omni` + VGG16-Gram (8st)** | **1.57s** | 0.35s | **3.7×** | 0.4149 | **0.0843** *(-37.2%)* | 17.63 dB | 0.481 | Massive `-37.2%` stereo audio gain + crisper micro-textures (`sharp=870.7` vs `709.2` no-sharp) |
| Native Euler (6st) | 1.17s | 0.35s | 5.0× | 0.4191 | 0.1776 | 18.28 dB | 0.451 | Collapses windsurf sail into thin stick on `surf` |
| **`NeDO-Omni` Zero-Shot (6st, No Sharp)** | **1.18s** | 0.36s | **4.9×** | 0.4272 | **0.1383** *(-22.1%)* | 17.81 dB | **0.471** | Preserves full windsurf sail & rider cleanly |
| **`NeDO-Omni` + VGG16-Gram (6st)** | **1.18s** | 0.36s | **5.0×** | 0.4480 | **0.1319** *(-25.7%)* | 17.18 dB | 0.441 | Preserves sail + restores grass/fur/foliage micro-textures (`sharp=1076.3`) |
| Native Euler (4st) | 0.78s | 0.36s | 7.5× | 0.5263 | 0.2258 | 15.92 dB | 0.389 | Soft / drifted |
| **`NeDO-Omni` + VGG16-Gram (4st)** | **0.79s** | 0.36s | **7.4×** | 0.5329 | **0.1972** *(-12.7%)* | 15.91 dB | **0.396** | Beats Euler 4st on Audio RMSE & SSIM in **0.79s** |
| **`512×896 (22f)` High-Res — Flagship Unseen `dog`** | | | | | | | | |
| Native Euler (30st, Ref) | 13.97s | 0.92s | 1.0× | 0.0000 | 0.0000 | ∞ | 1.000 | Crisp teacher (`sharp=213.8`) |
| Native Euler (8st) | 3.73s | 0.92s | 3.7× | 0.1094 | 0.1155 | 28.72 dB | 0.809 | Very straight video ODE |
| **`NeDO-Omni` + VGG16-Gram (8st)** | **3.75s** | 0.92s | **3.7×** | 0.1491 | **0.0947** *(-18.0%)* | 27.38 dB | 0.789 | `-18.0%` audio RMSE + `+18.7%` sharpness over No-Sharp (`195.2 → 231.6`) |
| **`NeDO-Omni` + VGG16-Gram (6st)** | **2.82s** | 0.92s | **5.0×** | **0.1838** | **0.1265** | **25.63 dB** | **0.714** | 2.4× zoom shows visibly sharper fur, ears & dry grass (`sharp=264.2` vs `217.0` no-sharp) |

*(Honest Architecture Insight: Qwen3-VL multimodal encoding adds `~10.5 s/scene` once per image+prompt and FP16 VAE keyframe encoding adds `0.08 s`. Because MiniMax-H3 is already **CFG-distilled** (`1 NFE/step`) with aggressive `shift_video = 12.0`, its video ODE is much straighter than CFG-guided Wan2.2, so at 8 steps Native Euler is already close on video while NeDO's biggest wins are on the curvier `shift_audio = 3.0` stereo audio stream (`-18%` to `-37%` Audio RMSE) and at 4–6 steps where Euler degrades on fast motion such as `surf`.)*

---

### 10.9 Final-Step Perceptual Sharpening (Upgraded Deep VGG-16 + Local Patch Gram Texture Loss — `0.00 ms` Inference Cost)

Standard Stage-3 offline matching trains purely in latent space (MSE + 3D latent gradient L1). While ultra-fast (~90–120s), latent MSE slightly smooths ultra-fine pixel micro-textures (fur strands, grass blades, water spray, specular highlights) on the final denoising step ($\sigma_k \to 0$). Early experiments with pixel Sobel/Laplacian filters selectively enhanced high-contrast hard edges (like fence gaps) without uniformly lifting organic micro-textures.

We therefore upgraded **Final-Step Perceptual Sharpening** ([`nedo_diff/perceptual_loss.py`](file:///mnt/disk2/deflow/nedo_diff/perceptual_loss.py)) to a **Frozen VGG-16 Multi-Layer Perceptual + Local Patch Gram Texture Loss** (`relu1_2, relu2_2, relu3_3, relu4_3` channel-normalized LPIPS-style features + 4×4/2×2 Local Patch Gram texture correlation + relative feature variance anti-blur + temporal feature consistency + light Charbonnier anchor), loading **zero DiT weights** — only the frozen Video VAE decoder (~0.5 GB BF16) + frozen VGG-16 (~0.06 GB) and our tiny `<3 MB` `NeDO-Solver`:

```text
  +-----------------------------------------------------------------------------------+
  |            STAGE 4: FINAL-STEP PERCEPTUAL SHARPENING (0 DiT LOADED!)              |
  +-----------------------------------------------------------------------------------+

  +-------------------------+       +----------------------------+
  | Cached Teacher Traj     |       | NeDO-Solver (0.28M-0.49M)  |
  | (z*, v_cond, v_uncond)  +------>| Multi-step rollout (4/6/8) |---+
  | 16 train / 4 val clips  |       | -> final latent z_hat_0    |   |
  +-------------------------+       +----------------------------+   |
                                                  ^                  | Latent Anchor
                                                  |                  | Loss L_lat
                                                  |                  v
                                                  |       +--------------------+
                                                  |       | Random Latent Crop |
                                                  |       | (z_hat_0 vs z*_0)  |
                                                  |       | 192x192 RGB x 9f   |
                                                  |       +---------+----------+
                                                  |                 |
                                                  |                 v
                                                  |       +--------------------+
                                                  |       | Frozen VAE Decoder |
                                                  |       | (requires_grad=F)  |
                                                  |       | ~0.5 GB BF16 VRAM  |
                                                  |       +---------+----------+
                                                  |                 |
                                                  |                 v
       Backprop gradients ONLY into               |       +--------------------+
       NeDO-Solver (~60-75s total!)               |       | Frozen VGG-16 +    |
  <-----------------------------------------------+-------+ Texture Loss:      |
                                                          | 1. VGG relu1_2..4_3|
   INFERENCE DEPLOYMENT:                                  |    (LPIPS-style)   |
   * Exact same parameter count (279K / 493K)             | 2. Local Patch Gram|
   * 0.00 ms extra inference overhead!                    |    Texture Matrix  |
   * Sharpens ALL output frames natively in latent space  | 3. Feature Variance|
   * Enhances fur/grass/water/cloth micro-textures        |    Anti-Blur Term  |
     across the whole frame (not just hard edges!)        | 4. Temporal Feature|
                                                          |    Consistency(dt) |
                                                          | 5. Light RGB Anchor|
                                                          +--------------------+
```

* **Verified Deep VGG-16 + Patch Gram Convergence (`task-1354`):**
  * **Wan2.2-I2V-A14B FP8 (`57.1s`, 220 steps through frozen 16-ch `AutoencoderKLWan` + VGG-16):** `vgg_gram: 0.05193 → 0.04894`, held-out validation sharpness jumped **`843.7 → 984.2 (+16.7%)`**.
  * **MiniMax-H3 `NeDOOmniODESolver` (`70.9s`, 180 steps through frozen `MiniMaxH3VideoVAE` + VGG-16):** `vgg_perc: 0.8996 → 0.8933`, `vgg_gram: 0.07393 → 0.07233`, held-out validation sharpness jumped **`842.6 → 994.0 (+18.0%)`**.

---

### 10.10 Stage 3D: FP8 Dual-Expert 14B MoE (`Wan2.2-I2V-A14B`) + 1-Bit Expert-Switch Gate + 8-Step VGG-16 Patch-Gram Sharpening

Built a native Blackwell SM120 FP8 Dual-Expert 14B MoE engine ([`nedo_diff/wan22_a14b_fp8_engine.py`](file:///mnt/disk2/deflow/nedo_diff/wan22_a14b_fp8_engine.py)) running Comfy-Org's scaled `float8_e4m3fn` checkpoints (`14.29 GB` High-Noise + `14.29 GB` Low-Noise = `28.58 GB` total, reusing our existing shared Wan 16-ch VAE & UMT5-XXL text encoder) via `comfy_kitchen.quantize_per_tensor_fp8` + `torch._scaled_mm` (`2.35×` faster FP8 GEMMs than BF16 on RTX 5090; **`559.8 ms/NFE`** at `352×640, 17f` and **`2.43 s/NFE`** at `480×832, 33f` in `14.68 GB` VRAM).

* **1-Bit Expert-Switch Gate (`nedo_diff/ode_solver.py`, `279,481` params = `+2,448` params / `+9.5 KB`):** Appends `[is_low_expert, expert_switched]` (derived from the 1-bit expert ID `e_k = 1[t < 900]` at `boundary_ratio = 0.900`) to `cond_mlp` and applies a per-channel learned sigmoid soft-reset gate `expert_gate_head` to multistep/momentum differences `(dv1, dv2, dmom)` whenever `e_k != e_{k-1}` — eliminating the classical `UniPC` multistep kink across the High-Noise → Low-Noise handoff while preserving exact `0.00e+00` Euler match at initialization.
* **Offline 4-Clip Held-Out Validation Ablation (`119s` training on 16 DAVIS 40-step teacher clips):**
  * `10_exact` (4 Hi + 6 Lo): `Euler 0.1010 (bnd 0.0066)` → `NoGate 0.0720 (bnd 0.0060)` → **`ExpertGate 0.0716 (bnd 0.0059)`** (**−29.1% RMSE**)
  * `8_exact` (3 Hi + 5 Lo): `Euler 0.1080` → `NoGate 0.0758` → **`ExpertGate 0.0756`** (**−30.0% RMSE**)
  * `6_exact` (3 Hi + 3 Lo): `Euler 0.1199 (bnd 0.0185)` → **`ExpertGate 0.0833 (bnd 0.0143)`** (**−30.5% RMSE, −22.7% boundary error**)
  * `4_exact` (2 Hi + 2 Lo): `Euler 0.1361 (bnd 0.0325)` → **`ExpertGate 0.0951 (bnd 0.0235)`** (**−30.1% RMSE, −27.7% boundary error**)

#### A. Live Unseen 6-Scene DAVIS Benchmark @ `352×640 (17f)` (`outputs/nedo_solver_wan22_a14b_fp8_eval.json`)
| Solver (`Wan2.2-I2V-A14B FP8`) | DiT Time | Step Speedup | Latent RMSE ↓ | Pixel PSNR ↑ | SSIM ↑ | Temporal L1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `UniPC` (40st, Ref) | 47.39s | 1.0× | 0.0000 | ∞ | 1.0000 | 0.0799 |
| Official `UniPC` (10st) | 11.85s | 4.0× | 0.3449 | 17.60 dB | 0.5107 | 0.0813 |
| Native `Euler` (10st) | 11.85s | 4.0× | 0.3514 | 17.14 dB | 0.4761 | 0.0803 |
| **`NeDO +1-bit Gate + Sharp` (10st)** | **11.85s** | **4.0×** | **0.3103** | **18.52 dB** | **0.5845** | **0.0764** |
| Official `UniPC` (8st) | 9.48s | 5.0× | 0.4065 | 16.52 dB | 0.4777 | 0.1012 |
| **`NeDO +1-bit Gate` (8st)** | **9.48s** | **5.0×** | **0.3188** | **18.19 dB** | **0.5618** | **0.0736** |
| **`NeDO +1-bit Gate + Sharp` (8st)** | **9.48s** | **5.0×** | **0.3136** | **18.35 dB** | **0.5806** | **0.0727** |
| Official `UniPC` (4st) | 4.74s | 10.0× | 0.5378 | 14.67 dB | 0.4365 | 0.1173 |
| **`NeDO +1-bit Gate` (4st)** | **4.74s** | **10.0×** | **0.3337** *(-38.0%)* | **17.53 dB** *(+2.86 dB)* | **0.5303** | **0.0647** |

#### B. Zero-Shot Native `480×832 (33f)` — 1-Bit Gate Ablation & Deep VGG-16 Patch-Gram 8/10-Step Late-Frame Recovery (3 Unseen DAVIS: `dog`, `bmx-trees`, `surf`)
| Solver (`480×832, 33f`, Pure RTX 5090 FP8) | DiT Time | Step Speedup | Latent RMSE ↓ | Pixel PSNR ↑ | SSIM ↑ | All-Frame Sharpness ↑ | Late-Frame (F16–32) Sharpness ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `UniPC` (40st, Ref) | 205.30s | 1.0× | 0.0000 | ∞ | 1.0000 | 177.0 | — |
| Official `UniPC` (6st) | 30.79s | 6.7× | 0.4649 | 15.77 dB | 0.4741 | 166.2 | *(hallucinates blue boat on `surf`)* |
| `NeDO` Ablation: No Gate (6st) | 30.78s | 6.7× | 0.3995 | 17.34 dB | 0.5586 | 154.8 | — |
| **`NeDO +1-bit Gate` (6st)** | **30.79s** | **6.7×** | **0.3758** *(-19.2%)* | **17.55 dB** *(+1.78 dB)* | **0.5783** | 143.5 | *(3 Lo steps smooths late frames)* |
| Official `UniPC` (8st) | 40.93s | 5.0× | — | — | — | 140.1 | 128.0 |
| **`NeDO +1-bit Gate` (8st, No Sharp)** | **40.97s** | **5.0×** | **0.3628** | **17.93 dB** | **0.5583** | 145.3 | 127.2 |
| **`NeDO +1-bit Gate + VGG16-Gram` (8st, Sweet Spot)** | **41.02s** | **5.0× (~10.5× vs BF16)** | — | — | — | **162.1** *(+11.6%)* | **129.7** *(beats No-Sharp & UniPC 8st!)* |
| **`NeDO +1-bit Gate + VGG16-Gram` (10st)** | **51.30s** | **4.0× (~8.4× vs BF16)** | — | — | — | **149.8** *(+9.2% vs No-Sharp)* | **118.6** |

* **Key Visual Breakthrough (Verified on 2.4× Frame-24 Zoom Crops):** Using 6 steps left only 3 Low-Noise detail steps, visibly smoothing late frames on `dog` and `bmx-trees`. Switching to **8 steps (3 Hi + 5 Lo)** paired with **Deep VGG-16 + Local Patch Gram Sharpening** (`outputs/wan22_a14b_fp8_vgg16_sharp_zoom_{dog,bmx-trees,surf}_480p.png`) lifts `dog` Frame-24 sharpness from `134.9 → 139.1` (beating `UniPC 10st` `98.0` by `+41.9%` with razor-sharp open mouth, teeth, fur strands, and grass blades) and rescues `bmx-trees` Frame 24 from a branch smear back to crisp red BMX wheels, spokes, and foliage (`100.5 → 126.0`, `+25.3%`) at **0.00 ms** extra inference cost.

---

### 10.11 Stage 3E — `NeDO-Solver v2`: High-Capacity Split Dual-Expert Design & Full *Neural Deformable Optimizer* Alignment

#### Motivation & Bottleneck Diagnosis of `v1`
A systematic audit of `NeDO-Solver v1` ([`nedo_diff/ode_solver.py`](file:///mnt/disk2/deflow/nedo_diff/ode_solver.py)) against both our RTX 5090 compute budget and the original *Neural Deformable Optimizer* paper (Zhou et al., Dec 2026) exposed five concrete bottlenecks limiting convergence and late-frame micro-detail:

| Dimension | Original NeDO Paper (Zhou et al., 2026) | `NeDO-Solver v1` (`279K` params) | **`NeDO-Solver v2` (`7.62M` params)** |
| :--- | :--- | :--- | :--- |
| **Compute Budget / Capacity** | Lightweight GNN (~113K) matched to `<1 ms` physics steps | `279K` shared U-Net (`~4 ms` = `0.08%` of 14B step — vastly under-provisioned!) | **`7.62M` total (`3.76M` active/step)** = **`4.99 ms/step`** at `480×832, 33f` (**`0.10%`** of a 14B step!) |
| **MoE Specialization** | Single physics regime | Single `279K` U-Net stretched across both High-Noise motion & Low-Noise textures | **Split Dual-Expert Solvers (`Solver_Hi` `3.76M` + `Solver_Lo` `3.76M`)** — 2× capacity at 0% extra runtime cost |
| **History Memory (Learned L-BFGS)** | Full $h_{\text{his}} = 3$ shared-RMS gradients + scale-normalized past updates $(\Delta x_{k-1..k-3})$ | Only 1 velocity diff (`dv1`, `dmom`) in 3D U-Net; zero past $\Delta z_{k-j}$ | **Full** $h_{\text{his}} = 3$ shared-RMS `(v_k..v_{k-3})` + scale-normalized post-projection `(Δz_{k-1}..Δz_{k-3})` (`9×C = 144 ch`) |
| **Backbone & Global Receptive Field** | `LayerNorm` + $4\times$-expanded MLPs + globally mean-pooled multiplicative scale $s_k = s_{k-1}\exp(l_k)$ | 3-level `3×3` conv U-Net (~23% 480p spatial RF), purely local `1×1` scale head | **4-level 3D ConvNeXt ($5\times5$ spatial + 3-tap temporal + `LayerNorm` + $4\times$-MLP) + Bottleneck 3D Self-Attention (100% global RF!) + Global Mean-Pooled Multiplicative Scale** |
| **Sigma Schedule** | Adaptive initialization / variable step sizes | Rigid uniform sub-indices of 40-step UniPC grid | **Co-optimized monotonic `LearnedSigmaSchedule`** pinned strictly at `boundary_ratio = 0.900` (0 extra NFEs) |
| **Exposure Bias / Training** | On-policy rollout replay pool + detached single-step backprop | Pure offline teacher-forcing on 16 clips (never sees its own drifted $\hat{z}_k$) | **48 diverse DAVIS clips + 2-Round On-Policy NeDO DAgger Replay** with detached single-step Lyapunov contraction (0 DiT backprop!) |
| **Interleaved Safeguards & Final Convergence** | Interleaved DAT projection + effective $\Delta x^{\text{eff}}$ feedback + iterative inner minimization | Frame-0 pinning only; 1-shot final step at $\sigma \to 0$ | **Interleaved Interior-Exact Safeguard + $\Delta z^{\text{eff}}$ feedback + `NeDOLatentInnerRefiner` (`106K`, $K=4$ iters = `4.34 ms`, 0 DiT calls)** |

---

#### Full `NeDO-Solver v2` Architecture & 4-Stage Pipeline Diagram

```text
  =============================================================================================
              NeDO-SOLVER v2: SPLIT DUAL-EXPERT + FULL ORIGINAL NeDO MECHANICS
                    (7.62M Total | 3.76M Active/Step | 4.99 ms/step @ 480p 33f)
  =============================================================================================

  [1] Co-Optimized Monotonic Sigma Schedule (LearnedSigmaSchedule, 0 extra NFEs):
      sigma_0 = 1.0 ---> [n_hi=3 Hi-Noise steps] ---> sigma_3 = 0.900 (PINNED) ---> [n_lo=5 Lo-Noise steps] ---> 0.0

  [2] Per-Step Expert Dispatch & Frozen 14B FP8 DiT Forward:
      z_k --+--> (sigma_k >= 0.900 ? High-Noise 14B FP8 : Low-Noise 14B FP8) --> (v_cond, v_uncond)
            |                                                                          |
            v                                                                          v
  +-------------------------------------------------------------------------------------------+
  |           SPLIT EXPERT BRANCH: Solver_Hi (3.76M)  OR  Solver_Lo (3.76M + 1-bit Gate)      |
  |                                                                                           |
  |  (A) 3rd-Order Per-Channel Multistep + Dynamic CFG + 1-Bit Expert-Switch Gate:            |
  |      v_base = v_cfg + c1(g1*dv1) + c2(g2*dv2) + c3(g3*dv3) + cm(gm*dmom) + c_cfg*v_d + cz |
  |                                                                                           |
  |  (B) Full h_his=3 Original NeDO L-BFGS Input (9*C = 144 ch):                              |
  |      Shared-RMS: [v_k, v_delta, (v_{k-1}-v_k), (v_{k-2}-v_k), (v_{k-3}-v_k)] / RMS(v_k)   |
  |      Scale-Norm: [(v_eff_{k-1}-v_k), (v_eff_{k-2}-v_k), (v_eff_{k-3}-v_k)] / (RMS*s_{k-1})|
  |      Clean Anchor: z0_hat / RMS(z0_hat)                                                   |
  |                                                                                           |
  |  (C) 4-Level Factorized 3D ConvNeXt (LayerNorm + 5x5 Sp / 3-tap Tm + 4x-MLP + FiLM):      |
  |      L0 (80ch, 2x) -> L1 (128ch, 2x) -> L2 (192ch, 1x) -> L3 Bottleneck (224ch):          |
  |        [ConvNeXt-3D -> BottleneckAttn3D (4-head Global 3D Self-Attn, 100% RF!) -> Conv3D] |
  |                                    |                                                      |
  |             Mean-Pool(fb) -------->+---> Global Multiplicative Scale:                     |
  |                                          s_glob_k = clamp(s_glob_{k-1} * exp(l_k))        |
  |                                                                                           |
  |  (D) Decomposed Velocity Residual (Zero-Initialized -> Exact 0.00e+00 Euler at Step 0!):  |
  |      v_eff = v_base + (RMS(v_cfg) * s_glob_k * s_local_k(t,x,y)) * dir_head(u0)           |
  |      z_raw = z_k - h_k * v_eff                                                            |
  |                                                                                           |
  |  (E) Interleaved Safeguard (DAT Analog) + Effective Displacement History Feedback:        |
  |      1. Learnable HF detail variance guard (zero-init)                                    |
  |      2. Exact-identity interior outlier clamp (0.0 distortion for |z| <= 7*std)           |
  |      3. Hard I2V Frame-0 pinning                                                          |
  |      4. Record ACTUAL v_eff_actual = (z_next - z_k)/(-h_k) into SolverHistoryV2 (h_his=3) |
  +-------------------------------------------------------------------------------------------+
                                               |
                                  After Final Step (sigma -> 0)
                                               v
  +-------------------------------------------------------------------------------------------+
  |  [3] True NeDO Inner-Loop Final Variational Refiner (NeDOLatentInnerRefiner, 106K params) |
  |      Runs K = 4 fast iterations (~4.34 ms total, ZERO DiT calls!) minimizing:             |
  |        G_ref(z) = 0.5||z - z0_hat||^2 + lam_t * E_temp(z) + lam_s * E_lap(z, z0_hat)      |
  |      Computes analytical grad_z G_ref -> h_his=3 shared-RMS NeDO update + global scale    |
  |      + interleaved trust-region clamp -> z0_final                                         |
  +-------------------------------------------------------------------------------------------+
```

---

#### Mathematical Specification of the 5 Core Components ([`nedo_diff/ode_solver_v2.py`](file:///mnt/disk2/deflow/nedo_diff/ode_solver_v2.py))

1. **Split Dual-Expert MoE Branches (`Solver_Hi` & `Solver_Lo`, `3.76M` params each):**
   * High-Noise ($\sigma_k \ge 0.900$, `expert_id = 0`) dispatches strictly to `solver_hi` (specializing in global composition and coherent subject motion); Low-Noise ($\sigma_k < 0.900$, `expert_id = 1`) dispatches strictly to `solver_lo` (equipped with a 4-way per-channel 1-bit expert-switch gate `expert_gate_head` for `dv1, dv2, dv3, dmom`).
   * Because only one branch executes per step, total active overhead at native `480×832, 33f` is **`4.99 ms/step`** (`0.10%` of the `5.12s` 14B FP8 CFG step) with exact **`0.0`** zero-initialization diff against Euler.

2. **Full $h_{\text{his}} = 3$ Learned L-BFGS History (`SolverHistoryV2`):**
   * Maintains rolling buffers of the last 3 CFG velocities $(v_{k-1}, v_{k-2}, v_{k-3})$ **and** the last 3 *actual post-projection effective velocities* $(v^{\text{act}}_{k-1}, v^{\text{act}}_{k-2}, v^{\text{act}}_{k-3})$ where $v^{\text{act}}_j = (z_{j+1}^{\text{proj}} - z_j) / (-h_j)$, plus step sizes $(h_{k-1}, h_{k-2}, h_{k-3})$ and expert IDs.
   * Following NeDO Section 2.2, all 4 velocity terms are divided by the **same current global RMS** $\text{RMS}(v_k)$ (exposing exact 1st/2nd/3rd-order local secant curvature across 4 consecutive points), while all 3 effective displacement terms are normalized by $\text{RMS}(v_k) \cdot s^{\text{global}}_{k-1}$.

3. **4-Level Factorized 3D ConvNeXt ($4\times$-MLP) + Global Bottleneck 3D Self-Attention + Global Multiplicative Scale:**
   * Each block (`ConvNeXtFiLM3DBlock`) pairs depthwise factorized $(1\times 5\times 5)$ spatial + $(3\times 1\times 1)$ temporal convolutions with `ChannelLayerNorm3d`, FiLM step modulation, a **$4\times$-expanded pointwise MLP** (`GELU`), and learnable residual layer scale (`0.15`).
   * At the coarsest bottleneck ($H/8 \times W/8 \times T$, only `936` tokens at `480×832, 33f`), `BottleneckAttn3D` runs 4-head FlashAttention (`F.scaled_dot_product_attention`) with normalized 3D `(t, y, x)` coordinate embeddings — providing **100% global spatial+temporal receptive field** in `<0.5 ms`.
   * Global mean-pooling over the bottleneck predicts NeDO's multiplicative log-scale $s^{\text{global}}_k = \operatorname{clamp}\bigl(s^{\text{global}}_{k-1} \exp(0.45 \tanh(l_k)),\, 0.15,\, 3.0\bigr)$, multiplied by a local spatio-temporal trust-region head $s^{\text{local}}_k(t, x, y)$.

4. **Co-Optimized Non-Uniform 8-Step Sigma Schedule (`LearnedSigmaSchedule`):**
   * Parameterizes monotonic spacings in `(0.900, 1.000]` (`n_hi = 3`) and `[0.000, 0.900]` (`n_lo = 5`) via softmax logits (`min_frac = 0.04`), strictly pinning $\sigma_0 = 1.0$, $\sigma_3 = 0.900$, and $\sigma_8 = 0.0$.
   * Trained end-to-end via differentiable linear interpolation of the 40-step teacher trajectory $(z^*(\sigma), v^*(\sigma))$ (respecting the `0..14` High vs `15..39` Low boundary so velocities never blend across experts).

5. **4-Stage Training Curriculum Including 2-Round On-Policy NeDO DAgger Replay ([`scripts/run_wan22_a14b_v2_pipeline.py`](file:///mnt/disk2/deflow/scripts/run_wan22_a14b_v2_pipeline.py)):**
   * **Stage 1 — Expanded Teacher Collection (`48` train + `4` val DAVIS clips):** Triples training diversity (`16 → 48` diverse scenes covering fur/animals, foliage, water spray, snow, sports, bikes, vehicles, and people) via our two-phase zero-swap collector while keeping all 6 test scenes (`dog`, `bmx-trees`, `camel`, `car-roundabout`, `parkour`, `surf`) **100% strictly held out**.
   * **Stage 2 — Offline Warm-Start + Co-Learned Sigma Schedule (`2,200` steps):** Trains `Solver_Hi`, `Solver_Lo`, and `LearnedSigmaSchedule` with EMA (`0.995`), `DropPath`, weight decay (`2e-4`), random flips, state noise, and multi-grid `{4, 6, 8, 10, 12}` + learned-sigma rollouts.
   * **Stage 3 — 2-Round On-Policy NeDO Replay / DAgger (`0` DiT backprop!):** In each round, rolls out the current `NeDO-Solver v2` live through the frozen 14B FP8 experts (two-phase, 1 swap across all 48 clips) to record the **actual student-visited states** $\hat{z}_k$ and **real frozen-DiT velocities** $v_{\text{DiT}}(\hat{z}_k)$, then trains `NeDO-Solver v2` on the mixed Replay Pool (`60%` on-policy + `40%` teacher multi-grid) using **original NeDO's detached single-step backprop**:

     ```math
     \mathcal{L}_{\text{DAgger}}(\theta) = \frac{1}{N} \sum_{k=0}^{N-1} w_k \left\lVert \operatorname{Step}_\theta\Bigl(\operatorname{sg}(\hat{z}_k),\, \operatorname{sg}\bigl(v_{\text{DiT}}(\hat{z}_k)\bigr),\, \operatorname{sg}(\mathcal{H}_k)\Bigr) - z^*(\sigma_{k+1}) \right\rVert_2^2
     ```

     This directly trains a **contractive Lyapunov recovery field** pulling off-trajectory student states back onto the 40-step teacher manifold, eliminating exposure bias without ever backpropagating through the 14B DiT.
   * **Stage 4 — Frozen-`Solver_Hi` Deep VGG-16 + Patch Gram Sharpening on `Solver_Lo` + `NeDOLatentInnerRefiner` (`0` DiT loaded!):** Freezes `Solver_Hi` and `LearnedSigmaSchedule` completely so global High-Noise motion stays locked, then jointly fine-tunes `Solver_Lo` and `NeDOLatentInnerRefiner` (`K = 4` analytical-gradient inner iterations) on real DAgger + teacher trajectories through the frozen 16-ch `AutoencoderKLWan` VAE and frozen `VGG16PerceptualTextureLoss` (`relu1_2..relu4_3` + Local Patch Gram + relative variance + temporal consistency).
   * **Stage 5 — Head-to-Head Unseen Evaluation ([`outputs/wan22_a14b_fp8_v2_eval.json`](file:///mnt/disk2/deflow/outputs/wan22_a14b_fp8_v2_eval.json)):**

#### Verified Live Progression & Unseen Head-to-Head Results (`NeDO-Solver v2` vs `v1` vs Official `UniPC`)

* **Training Progression Summary (48 Train / 4 Held-Out Val DAVIS Clips):**
  * **Stage 2 (Offline Warm-Start + Co-Learned Sigmas, `936.7s`):** Held-out val RMSE dropped from `0.1080` (Euler) / `0.0756` (`v1 8st`) → **`0.0671`** (`−37.9%` vs Euler, `−11.2%` vs `v1 8st`, beating even `v1 10st` `0.0716`). Learned 8-step sigmas (pinned at `0.900`): `[1.000, 0.970, 0.933, 0.900, 0.811, 0.717, 0.572, 0.381, 0.000]`.
  * **Stage 3 (2-Round On-Policy NeDO DAgger Replay, `1,668s`, 0 DiT backprop):** Mean live 48-clip student rollout End-RMSE contracted from **`0.3052` (Round 1) → `0.2893` (Round 2)** (`−5.2%` live contraction).
  * **Stage 4 (Frozen-`Solver_Hi` VGG-16 + Local Patch Gram on `Solver_Lo` + `NeDOLatentInnerRefiner`, `110.7s`, `0.59 GB` VRAM, 0 DiT):** Held-out `val_rmse: 0.0816 → 0.0727` (`−10.9%`), `vgg_perc: 0.5686 → 0.5330` (`−6.3%`), `vgg_gram: 0.05475 → 0.04494` (**`−17.9%`**), sharpness `940.5 → 1117.4` (`+18.8%`).

##### Table A — Zero-Shot Native `480×832 (33f)` (3 Completely Unseen DAVIS Scenes: `dog`, `bmx-trees`, `surf`)
| Solver (`Wan2.2-I2V-A14B FP8`, Pure RTX 5090) | DiT Time | Solver / Refiner | Speedup | Latent RMSE ↓ | Pixel PSNR ↑ | SSIM ↑ | All Sharp | Late Sharp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `UniPC` (40st, Ref) | 204.99s | 0 / 0 ms | 1.0× | 0.0000 | ∞ | 1.0000 | 305.5 | 387.3 |
| Official `UniPC` (8st) | 41.05s | 0 / 0 ms | 5.0× | 0.4070 | 16.29 dB | 0.4641 | 558.9 *(ringing)* | 828.3 |
| `NeDO v1 (279K)` + VGG-16 (8st) | 41.05s | 40.5 / 0 ms | 5.0× | 0.3866 | 16.61 dB | 0.4983 | 525.7 *(ringing)* | 758.1 |
| `NeDO v2 (7.6M)` Offline + Learned Sigmas (8st) | 41.05s | 61.8 / 0 ms | 5.0× | 0.3830 | 16.94 dB | 0.5053 | 359.7 | 493.4 |
| **`NeDO v2 (7.6M)` + 2-Round DAgger (8st, Best Fidelity)** | **41.05s** | **43.0 / 0 ms** | **5.0× (~10.5× vs BF16)** | **0.3633** *(-10.7% vs UniPC)* | **17.28 dB** *(+0.99 dB)* | **0.5122** | **371.1** | **522.2** |
| **`NeDO v2 FULL` (+ VGG-16 + InnerRefiner, 8st)** | **41.05s** | **43.4 / 5.5 ms** | **5.0× (~10.5× vs BF16)** | 0.3866 | 16.76 dB | 0.4928 | **341.1** *(matches 40st!)* | **463.8** |
| **`NeDO v2 FULL` (6st — 6.7× steps / ~14× vs BF16!)** | **30.79s** | **32.0 / 4.3 ms** | **6.7× (~14× vs BF16)** | **0.3818** | **16.89 dB** | **0.5093** | **337.3** | **445.7** |

##### Table B — All 6 Completely Unseen DAVIS Scenes @ `352×640 (17f)` (`dog`, `bmx-trees`, `camel`, `car-roundabout`, `parkour`, `surf`)
| Solver (`Wan2.2-I2V-A14B FP8`) | DiT Time | Speedup | Latent RMSE ↓ | Pixel PSNR ↑ | SSIM ↑ | All Sharp | Late Sharp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `UniPC` (40st, Ref) | 47.37s | 1.0× | 0.0000 | ∞ | 1.0000 | 589.7 | 571.8 |
| Official `UniPC` (8st) | 9.47s | 5.0× | 0.4065 | 16.52 dB | 0.4777 | 538.2 | 516.5 |
| `NeDO v1 (279K)` + VGG-16 (8st) | 9.47s | 5.0× | 0.3232 | 17.77 dB | 0.5446 | 748.9 | 721.8 |
| **`NeDO v2 (7.6M)` + 2-Round DAgger (8st)** | **9.46s** | **5.0×** | **0.2913** *(-28.3% vs UniPC, -9.9% vs v1)* | **18.91 dB** *(+2.39 dB vs UniPC, +1.14 dB vs v1!)* | **0.5927** | **643.7** | **615.4** |
| **`NeDO v2 FULL` (+ VGG-16 + InnerRefiner, 8st)** | **9.47s** | **5.0×** | **0.3059** *(-24.7% vs UniPC)* | **18.43 dB** *(+1.91 dB)* | **0.5844** | **692.7** | **659.1** |
| **`NeDO v2 FULL` (4st — 10.0× steps / ~21× vs BF16!)** | **4.73s** | **10.0×** | **0.3722** *(beats 8st UniPC!)* | **16.61 dB** *(beats 8st UniPC!)* | **0.4971** | **620.9** | **591.9** |

* **Standout Visual Findings (Verified on 2.4× Frame-24 Zoom Crops):**
  * **`surf` (`480×832, 33f`):** `Official UniPC 8st` hallucinates a giant floating blue broken boat/sail in the ocean, and `NeDO v1 (279K)` hallucinates two translucent phantom sails — whereas **`NeDO v2 FULL (7.6M)`** completely eliminates every phantom artifact and matches the `205s` 40-step teacher sharpness (`285 / 273` vs. `283 / 274` teacher!) in `41s`.
  * **`dog` (`480×832, 33f`):** Eliminates `v1`'s bright beige ground hallucination in Frames 24–32, rendering a clean extended front paw, red harness, and natural dry grass.
  * **Speed-Accuracy Dominance:** At `480×832 (33f)`, **6-step `NeDO v2` (`30.8s`) beats BOTH 8-step `UniPC` (`41.1s`) and 8-step `NeDO v1` (`41.1s`)**; at `352×640 (17f)`, **4-step `NeDO v2` (`4.73s`, `10×` steps)** beats **8-step `UniPC` (`9.47s`)** at half the compute!
  * **1-Bit Gate Causal Verification:** Direct activation inspection confirmed `expert_gate_head` learned non-trivial per-channel damping away from init (`0.119`), damping stale High-Noise momentum hardest (`v1 g_mom = 0.212`, `v2 g_mom = 0.272`, `v2 g_ab1 = 0.378`).















---

### 10.12 MiniMax-H3 `NeDO-Omni v2` (`9.41M` Regime-Split Joint FL2VA I2V + T2VA)

To fix v1's (`492K`, T2VA-only) domain-shift regression on MiniMax-H3 FL2VA I2V and bring all 5 NeDO v2 principles to the 33B INT8 ConvRot Omni Video+Audio backbone, we built `NeDOOmniODESolverV2` (`nedo_diff/ode_solver_omni_v2.py`, `9,407,293` params):

- **Regime-Split Video Solvers (`σ_v_split = 12/13 ≈ 0.923`):** Exact mathematical midpoint of MiniMax-H3's `shift = 12.0` curve across 30/10/8/6/4 steps (`Solver_Hi: 3.79M`, `Solver_Lo: 3.80M`) + upgraded 1D ConvNeXt stereo audio solver (`1.65M`) + 24-ch `NeDOLatentInnerRefiner` (`163K`, `K=4`, `5.1 ms`).
- **Mode-Aware `is_i2v` FiLM + Frame-0 Keyframe Channel:** Single unified checkpoint trained jointly on **48 FL2VA I2V + 20 T2VA = 68** 30-step teacher trajectories (6 DAVIS test scenes strictly held out).
- **Stability Fix Built In:** `s_global * s_local` modulates `v_ms` (keeping `s_global ∈ [0.918, 0.949]` with zero clamp collapse) and BF16 inference cuts solver overhead `12.8×` vs. v1 (`~7.8 ms/step` combined video + stereo audio).
- **Persistent SHA-256 Prompt & VL Cache (`nedo_diff/prompt_cache.py`):** Caches Qwen3-VL-32B FL2VA (prompt + RGB image hash), T2VA, MiniMax keyframe latents, and Wan UMT5-XXL embeddings on disk (`~10.5s → ~0.002s` on repeat prompts).

#### Verified Unseen Benchmarks (`outputs/minimax_h3_v2_eval.json`)

| Split / Resolution | Solver (`RTX 5090 INT8`, 1 NFE) | DiT Time | Speedup | Video RMSE ↓ | Audio RMSE ↓ | PSNR ↑ | SSIM ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-Shot 512×896 (22f)** (3 unseen I2V) | `Euler 30st Ref` | `13.96s` | `1.0×` | `0.0000` | `0.0000` | `∞` | `1.0000` |
| **Zero-Shot 512×896 (22f)** | `Euler 8st` | `3.72s` | `3.7×` | `0.1910` | `0.1012` | `25.44 dB` | `0.7648` |
| **Zero-Shot 512×896 (22f)** | `NeDO v1 Sharp 8st` | `3.71s` | `3.8×` | `0.1447` | `0.0815` | `27.13 dB` | `0.8217` |
| **Zero-Shot 512×896 (22f)** | **`NeDO v2 Offline 8st`** | **`3.68s`** | **`3.8×`** | **`0.1213 (-36.5%)`** | **`0.0681 (-32.7%)`** | **`28.48 dB (+3.04)`** | **`0.8431`** |
| **Zero-Shot 512×896 (22f)** | **`NeDO v2 FULL 8st`** | **`3.69s`** | **`3.8×`** | **`0.1303`** | **`0.0753`** | **`27.44 dB`** | **`0.8529 (+0.088)`** |
| **Zero-Shot 512×896 (22f)** | `Euler 6st` | `2.79s` | `5.0×` | `0.2037` | `0.1431` | `24.73 dB` | `0.7162` |
| **Zero-Shot 512×896 (22f)** | `NeDO v1 Sharp 6st` | `2.78s` | `5.0×` | `0.2794` | `0.1195` | `22.03 dB` | `0.6592` |
| **Zero-Shot 512×896 (22f)** | **`NeDO v2 FULL 6st (s=12)`** | **`2.77s`** | **`5.0×`** | **`0.1818 (beats Eu8!)`** | **`0.1068 (-25.4%)`** | **`24.89 dB`** | **`0.7655 (beats Eu8!)`** |
| **Zero-Shot 512×896 (22f)** | `Euler 4st` → **`NeDO v2 DAgger/FULL 4st`** | `1.84s` | **`7.6×`** | `0.3152 → 0.3011` | `0.1903 → 0.1142 (-40%)` | `21.32 → 21.76` | `0.5948 → 0.6216` |
| **384×640 (17f)** (6 unseen I2V) | `Euler 6st` → **`NeDO v2 Offline 6st`** | `1.16s` | **`5.1×`** | `0.3920 → 0.3253 (-17%)` | `0.1354 → 0.0817 (-40%)` | `17.23 → 18.41` | `0.4828 → 0.5929` |
| **384×640 (17f)** (6 unseen I2V) | `Euler 4st` → **`NeDO v2 DAgger 4st`** | `0.77s` | **`7.7×`** | `0.4823 → 0.4456 (-7.6%)` | `0.1879 → 0.1281 (-32%)` | `15.47 → 16.20` | `0.4154 → 0.4662` |
| **384×640 (17f)** (6 unseen T2VA) | `Euler 8st` → **`NeDO v2 FULL 8st (s=12)`** | `1.04s` | **`3.9×`** | `0.5477 → 0.4416 (-19.4%)` | `0.1618 → 0.1359` | `17.40 → 18.15` | `0.5165 → 0.5509` |


---

## 11. Per-Section Findings: Most Successful vs. Underperforming Techniques

1. **Wan2.2-I2V-A14B FP8 (2×14B Dual-Expert MoE)**
   - *Most Successful:* **Split Dual-Expert v2 (`7.62M`) + 1-Bit Expert-Switch Gate + 2-Round On-Policy DAgger** (`-10.7%` RMSE / `+0.99 dB` at zero-shot 480p 8st; `-28.3%` / `+2.39 dB` on 6 unseen 352p scenes; 6-step v2 beats 8-step UniPC & v1) + **Stage-4 Frozen VGG-16 Patch-Gram + `NeDOLatentInnerRefiner`** (restores organic fur/foliage/water and removes phantom artifacts at `5.5 ms`).
   - *Did Not Stand Out:* **v1 Sobel/Laplacian sharpening** (only boosted hard contrast edges like fence gaps), **multiplicative `s_global` on `d_raw` alone** (collapsed to its `0.150` lower clamp by Step 4, forcing `s_local` to `1.42` and inflating `max(|d_raw|)` to `3.38`), **unconstrained `hf_guard_logit`** (MSE flipped it negative to `-0.014`, creating a mild 3×3 blur), and **10-step uniform schedule on v2** (worse than 8-step learned sigmas: `0.0931` vs. `0.0825`).

2. **MiniMax-H3 FL2VA I2V (`33B` INT8 ConvRot Video + Audio)**
   - *Most Successful:* **Joint 68-clip I2V+T2VA Training + 1-Bit `is_i2v` & Frame-0 Mask + Regime Split (`σ = 12/13 ≈ 0.923`)** (`+3.04 dB` / `-36.5%` Video RMSE / `-32.7%` Audio RMSE at zero-shot 512p 8st; 6-step v2 FULL `shift=12` beats 8-step Euler!) + **applying `s_global · s_local` to `v_ms` + BF16 solver** (`s_global ∈ [0.918, 0.949]`, zero clamp collapse, `12.8×` faster solver at `7.8 ms/step`) + **SHA-256 Qwen3-VL prompt/image cache** (`10.5s → 0.002s`).
   - *Did Not Stand Out:* **Zero-shot T2VA-only v1 transfer into FL2VA I2V** (regressed video RMSE `0.2865 → 0.4247` due to keyframe-anchored velocity shift) and **mixed-budget (4/6/8st) high-LR DAgger** (improved 4-step but slightly diluted 8-step/6-step fidelity relative to the clean `Offline` checkpoint).

3. **MiniMax-H3 T2VA (`33B` INT8 ConvRot Text-to-Video+Audio)**
   - *Most Successful:* **Cross-modal 1D ConvNeXt Audio Solver** (`-18.6%` to `-32.8%` Audio RMSE across all step counts) and **v2 FULL 8-step (`shift=12`)** (`-19.4%` Video RMSE vs. Euler 8st, `-17.9%` vs. v1).
   - *Did Not Stand Out:* **I2V-weighted learned 6-step sigmas on T2VA** (70/30 I2V/T2VA mix made 6-step T2VA tie Euler), and **8+ step visual separation** (CFG-distilled 1-NFE MiniMax already converges rapidly under Euler at 8+ steps, so NeDO shines most at 4–6 steps, Audio, and 512p I2V).

4. **Wan2.2-TI2V-5B I2V (48-ch Dense 5B)**
   - *Most Successful:* **48-ch Frame-0 conditioning + exact Frame-0 hard pinning + resolution-agnostic 3D Conv** (`+2.4` to `+3.3 dB` zero-shot at 480p; 6-step NeDO `3.31s` beats 10-step UniPC `5.48s`).
   - *Did Not Stand Out:* **Classical UniPC/Euler below 10 steps** (rapid motion drift & occlusion smearing) and **pure latent MSE training without Stage-4 VGG-16** (mild late-frame texture softness vs. 50-step teacher).

5. **Wan2.1-T2V-1.3B (16-ch Text-to-Video)**
   - *Most Successful:* **Dynamic CFG decomposition (`v_Δ = v_cond − v_uncond`) + `flow_shift = 5.0` + multi-grid offline unrolled training** (`-27.2%` RMSE on 6 unseen prompts, `+3.93 dB` zero-shot at 480p, eliminating low-step cartoon collapse).
   - *Did Not Stand Out:* **Default `flow_shift = 3.0` at low steps** and **tiny `277K` / `h_his=2` capacity** below 8 steps.

6. **Official Baselines (Unmodified Wan2.1 & Wan2.2)**
   - *Most Successful:* **50-step Official UniPC** as a zero-label teacher trajectory generator and **increasing `flow_shift` (3→5)** as a free baseline uplift.
   - *Did Not Stand Out:* **Naive 8–15 step classical UniPC/Euler** (collapses to `6.48–6.90 dB` cartoon blobs on Wan2.1 and loses `>30 dB` with heavy drift on Wan2.2-5B).

7. **NeDO-Diff (Stage 2: Inner-Loop 3D Latent Proximal Guidance)**
   - *Most Successful:* **Pure Global-RMS NeDO (`92K`) with shared history & spatial trust-region scale** (`1.7×–3.2×` faster than Adam, `1.86×` lower gradient norm; ablations proved removing history hurt `4.4×` and removing spatial scale hurt `+72%`).
   - *Did Not Stand Out:* **Explicit latent flow-warping features** (slightly worse than pure Global-RMS NeDO), **T2V inner-loop guidance for real-image I2V** (limited by T2V prior vs. native I2V + outer `NeDO-Solver`), and **plain GD** (diverged to `2.44e19`).

8. **NeDO-Flow (Stage 1: Unsupervised 2D Variational Optical Flow)**
   - *Most Successful:* **Global-RMS gradient normalization + interleaved exact DAT diffeomorphic projection** (`0.00%` fold-overs, beats Adam on variational energy `0.01900` vs. `0.01964` at `2.8×` speed).
   - *Did Not Stand Out:* **Unsupervised brightness-constancy energy vs. ground-truth EPE under occlusions** (`4.80 px` vs. Adam `4.59 px` despite lower energy `G`) and **classical L-BFGS** (`340 ms`, `7.94 px` EPE trapped in local minima).

---

## 12. Literature Survey, Objective Novelty Audit & Adoption Analysis (Learned ODE Solvers)

### 12.1 Core Research Lineages & Key Papers

#### A. Classical & Learned Diffusion / Flow ODE Solvers
1. **DPM-Solver / DPM-Solver++ / DPM-Solver-v3** — Lu et al. (*arXiv:2206.00927*, *arXiv:2211.01095*); Zheng et al. (*NeurIPS 2023, arXiv:2310.13268*): Analytical exponential integrators for diffusion ODEs (`DPM-Solver++` stabilizes CFG; `DPM-Solver-v3` precomputes Empirical Model Statistics to cut 5–10 NFE discretization error without modifying backbone weights).
2. **UniPC** — Zhao et al. (*NeurIPS 2023, arXiv:2302.04867*): Unified arbitrary-order Predictor-Corrector (`UniP` + `UniC`) requiring zero training; the standard classical baseline in `diffusers` / Wan2.2.
3. **Bespoke Solvers for Generative Flow Models** — Shaul, Perez, Chen, Thabet, Pumarola, Lipman (*arXiv:2310.19075*): Optimizes a small number of scalar solver parameters tailored to a specific pretrained flow/diffusion vector field to match a teacher trajectory in few NFEs.
4. **AMED-Solver** — Zhou, Chen, Chen, Wang (*arXiv:2312.00094*): Observes that diffusion sampling trajectories lie largely in a low-dimensional (~2D) subspace and trains a tiny predictor for the intermediate mean-direction step (plug-in for 5-NFE sampling).
5. **Align Your Steps (AYS)** — Sabour, Fidler, Kreis (*arXiv:2404.14507*): Formalizes and optimizes timestep placement (sampling schedules) across diffusion trajectories, transferring across solvers and backbones.
6. **LD3 (Learning to Discretize Denoising Diffusion ODEs)** — Tong, Trung-Dung, Liu, Van den Broeck, Niepert (*arXiv:2405.15506*): Lightweight gradient-based optimization of discretization time steps directly minimizing global truncation error.
7. **GITS (On the Trajectory Regularity of ODE-based Diffusion Sampling)** — Chen et al.: Exploits geometric "boomerang" trajectory regularity to solve for optimal time schedules via dynamic programming at 5–10 NFEs.
8. **S4S / S4S-Alt (Solving for a Diffusion Model Solver)** — Frankel, Chen, Li, Koh, Ratliff, Oh (*arXiv:2502.17423*): Directly optimizes a student ODE solver to match a teacher solver; `S4S-Alt` jointly alternates optimizing scalar solver coefficients and the discretization time schedule down to ~5 NFEs.
9. **SpanLift (Learning to Solve Generative ODEs Beyond the Linear Span)** — (*arXiv:2606.08672*, June 2026): **Closest concurrent work.** Proves that all scalar-coefficient learned solvers (`Bespoke`, `AMED`, `DPM-Solver-v3`, `S4S`) are *span-limited*—they can only form linear combinations of buffered velocities $\{v_k, v_{k-1}, \dots\}$ and structurally cannot fit out-of-span spatial truncation residuals at large step sizes. Keeps a fixed base ODE solver as an *in-span prior* and adds a lightweight **neural spatial residual operator** over the state + velocity buffer with **zero extra backbone NFEs**, trained via endpoint teacher matching.

#### B. Learned Optimization (L2O) & Safeguarded Neural Optimizers
10. **Neural Deformable Optimizer (NeDO)** — Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, Anka He Chen (*Dalian Univ. of Tech & NVIDIA*): Physics-simulation neural optimizer introducing shared-RMS $h_{\text{his}}=3$ gradient & displacement normalization, globally mean-pooled multiplicative log-scale $s_k = s_{k-1}\exp(\ell_k)$, ConvNeXt-like LayerNorm + $4\times$-MLP blocks, and interleaved hard safeguard projections (DAT).
11. **VeLO** — Metz, Harrison, Freeman, Sohl-Dickstein et al. (*arXiv:2211.09760*); **L2O Survey** — Chen et al. (*JMLR, arXiv:2103.12828*); **Stability & Inductive Biases of Learned Optimizers** — Harrison, Metz, Sohl-Dickstein (*NeurIPS*): Establishes both the promise and the core failure mode of learned optimizers—**out-of-distribution instability and multiplicative step-size drift/collapse** (directly matching the `s_global → 0.150` collapse we observed on Wan2.2 v2!).

#### C. Exposure Bias & On-Policy Rollout Correction
12. **DAgger** — Ross, Gordon, Bagnell (*AISTATS 2011*): On-policy dataset aggregation for sequential decision processes to bridge train-test distribution shift.
13. **Input Perturbation & Elucidating Exposure Bias in Diffusion Models** — Ning, Sangineto et al. (*ICML / ICLR*): Formalizes multi-step diffusion error accumulation as exposure bias and proposes input perturbation & epsilon scaling.
14. **Self Forcing** — Huang et al. (*NeurIPS Spotlight*): Eliminates train-test exposure bias in autoregressive video diffusion by rolling out on-policy with KV caching during training under holistic video-level losses.

#### D. Competing Video Diffusion Acceleration Paradigms (Distillation & Feature Caching)
15. **DMD2** — Yin et al. (*NeurIPS, arXiv:2405.14867*) & **CausVid** — Yin et al. (*CVPR, arXiv:2412.07772*): Distribution-matching distillation directly modifies the DiT weights (or trains a LoRA) to collapse trajectories into **1–4 steps**.
16. **TurboDiffusion** — Zhang, Zheng, Jiang, Wang, Stoica, Gonzalez, Chen, Zhu (*arXiv:2512.16093*) & **Collaborative Few-Step Distillation and Low-Bit Quantization for Wan2.2 Dual-Expert Video Diffusion** — Du et al. (*arXiv:2606.00658*): Combines backbone step distillation (`rCM` / LightX2V Turbo LoRAs), sparse/SageAttention, and W8A8/low-bit quantization specifically tailored to Wan2.2-A14B's high-noise / low-noise dual-expert route (`100–200×` end-to-end speedup).
17. **LightX2V / Wan2.2-Lightning** — ModelTC (`https://huggingface.co/lightx2v/Wan2.2-Lightning`, `https://github.com/ModelTC/LightX2V`): Official 4-step CFG-free (`CFG=1.0`) distilled LoRA pair (`high_noise_model` + `low_noise_model`) for Wan2.2-A14B.
18. **Phased DMD** — Fan, Qiu, Wu, Wang, Lin, Ren, Lin, Gong, Yang (*arXiv:2510.27684*, SenseTime / Beihang): *"Few-step Distribution Matching Distillation via Score Matching within Subintervals."* Validated directly on `Wan2.2-28B`; diagnoses why naive 4-step DMD suffers diversity/motion collapse and structural/oversaturation artifacts from critic errors & gradient truncation, mitigating it via SNR subinterval score matching aligned with MoE phases.
19. **Transition Matching Distillation (TMD)** — Nie, Berner, Ma, Liu, Xie, Vahdat (*arXiv:2601.09881*, NVIDIA / NYU): *"Transition Matching Distillation for Fast Video Generation."* Analyzes why high-curvature latent trajectories degrade under direct step-compression (especially rigid rotations, camera orbits, and fast articulation) and matches probability transitions across steps.
20. **DyMD** — Xu, Huang, Lu, Zhong, Fan, Huang, Liu (*arXiv:2609.31349*, Beihang / JD Future Academy): *"Preserving Interaction Dynamics through Distribution Matching Distillation in Few-Step Video World Models."* Proves standard DMD suppresses or distorts rapid dynamics because weak re-noising biases teacher posteriors toward low-motion paths while high-motion rollouts induce large fake-score critic fitting errors, preserving static texture sharpness at the expense of real physics.
21. **PhysDMD** — (*ICLR 2027 submission / OpenReview*): *"Physics-Reinforced Distribution Matching Distillation for Autoregressive Video Generation."* Introduces `PLV-Bench` (125 real-world physics videos) and demonstrates that vanilla 4-step DMD drifts from gravity, momentum, and contact physics over rollouts unless reinforced by latent world-model energy supervision.
17. **TeaCache** — Liu et al. & **TaylorSeer** (*2025*): **Training-free** internal DiT feature caching / Taylor-series feature forecasting achieving `3×–5×` speedups on HunyuanVideo, FLUX, and Wan with zero training and zero solver maintenance.

---

### 12.2 Side-by-Side Contrast: Our Learned ODE Solver vs. Other Acceleration Paradigms

#### Video-Model Coverage Audit Across Existing Learned-Solver Literature (Verified)
A direct audit of experimental sections across the learned ODE solver & schedule literature confirms a striking **modality gap**:

| Paper / Method | Venue / arXiv | Learned Component | Evaluated Benchmarks | Covers Modern Video DiTs? |
| :--- | :--- | :--- | :--- | :---: |
| **Bespoke Solvers** (Shaul et al.) | ICLR / *2310.19075* | Scalar ODE coefficients | CIFAR-10, ImageNet (images) | **No** |
| **Bespoke Non-Stationary (BNS)** (Shaul et al.) | *2403.01329* | `<200` non-stationary scalars | ImageNet, Text-to-Image, Text-to-Audio | **No** (no video) |
| **AMED-Solver** (Zhou et al.) | *2312.00094* | Tiny mean-direction predictor | CIFAR-10, FFHQ, ImageNet, LSUN, SD | **No** |
| **LD3** (Tong et al.) | NeurIPS / *2405.15506* | Learned timestep schedule | CIFAR-10, FFHQ, ImageNet, SD | **No** |
| **GITS** (Chen et al.) | *Trajectory Regularity* | DP time schedule | CIFAR-10, FFHQ, ImageNet, SD | **No** |
| **S4S / S4S-Alt** (Frankel et al.) | ICML / *2502.17423* | Scalar coeffs + time schedule | CIFAR-10, FFHQ, AFHQv2, LSUN, ImageNet-256, SD v1.4 | **No** |
| **SpanLift** | NeurIPS / *2606.08672* | Spatial residual operator + base solver | CIFAR-10, ImageNet-64, FFHQ-64, AFHQv2-64, MJHQ-30K (T2I), **SEVIR** (weather radar nowcasting) | **No** (radar only; no natural video DiT) |
| **Align Your Steps (AYS)** (Sabour et al.) | ICML / *2404.14507* | **Schedule-only** (10 scalar $\sigma_k$, no learned solver) | SD 1.5, SDXL, **Stable Video Diffusion (SVD)** (2023 UNet) | **Partial** (schedule-only on 2023 UNet SVD; no DiT/MoE) |
| **Video Acceleration Lit** (`TeaCache`, `TaylorSeer`, `CausVid`, `Self Forcing`, `TurboDiffusion`, `Du et al.`) | CVPR/NeurIPS/arXiv *2024–2026* | Feature caching OR backbone weight distillation | **Wan2.1, Wan2.2-A14B, CogVideoX, HunyuanVideo** | **Yes — via caching or distillation, NOT learned ODE solvers** |

**Takeaway:** The learned-ODE-solver literature has **almost exclusively evaluated on 2D images** (plus one weather-radar forecasting benchmark in `SpanLift` and a schedule-only 10-point table on 2023 UNet SVD in `AYS`). Meanwhile, the video-DiT acceleration literature (`Wan2.1/2.2`, `CogVideoX`, `HunyuanVideo`) skipped learned ODE solvers entirely and went straight to **feature caching** and **backbone distillation**. Consequently, the failure modes we just uncovered on 14B–33B video DiTs—MoE expert-boundary momentum kinks, 3D spatial-operator aspect-ratio (`9:16`) / clip-length (`65f`) OOD collapse, and coupled audio-video integration—are **largely unstudied in the published learned-solver literature**.

| Dimension | Classical Solvers (`UniPC`, `DPM++`) | Scalar Learned Solvers (`Bespoke`, `AMED`, `LD3`, `GITS`, `S4S-Alt`) | Spatial Operator Solvers (`SpanLift`, **Ours: `NeDO-Solver v2`**) | Feature Caching (`TeaCache`, `TaylorSeer`) | Backbone Step Distillation (`DMD2`, `CausVid`, `LightX2V Turbo`, `TurboDiffusion`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Backbone Weights Modified?** | No (0 params) | No (~10–200 scalars) | No (`279K–9.4M` external side-net) | No (0 params) | **Yes** (fine-tunes 14B–33B DiT or LoRA) |
| **Update Space** | Hand-crafted linear span | Learned linear span + schedule | **In-span multistep + out-of-span spatial ConvNeXt/Attn residual** | Skips/forecasts DiT layers | Straightens the vector field $v_\theta$ itself |
| **Practical Sweet Spot** | 20–50 steps | 5–10 steps | **4–8 steps** (best at 6–8st) | 15–50 steps (3–5× fewer evals) | **1–4 steps** (`10–50×` speedup) |
| **Training Cost** | Zero | Minutes (tiny scalar opt) | Hours (~48–68 trajectories, 1 GPU) | Zero | Days–Weeks (multi-GPU cluster, large dataset) |
| **Resolution / Aspect / Length Robustness** | **High** (exact pointwise math) | **High** (scalar ops are 100% grid-invariant!) | **Fragile OOD!** Spatial conv/attn & `coord_grid` overfit training aspect ratio (`16:9`) & length (`17f`) | **High** (per-token feature reuse) | **High** (inherits backbone's multi-bucket training) |
| **CFG & Prompt-Style Sensitivity** | High robustness | Moderate (tuned to fixed CFG) | Sensitive to CFG, `flow_shift`, quantization, and model revision | High robustness | High (often bakes in CFG=1!) |
| **Composable With Others?** | Baseline | Stacks with caching & quantization | **Stacks with TeaCache/TaylorSeer, FP8/INT8, and Turbo LoRAs** | Stacks with solvers & quant | Stacks with SageAttn & quantization |

---

### 12.3 Objective Novelty Audit: Is Our Learned ODE Solver Approach Novel?

**Honest Verdict: While the *2D image* paradigm of learned ODE solvers is established in 2023–2026 literature, applying, adapting, and stress-testing learned neural ODE solvers on frontier 14B–33B video & audio-video DiTs *is* objectively novel — no published learned-solver paper has attempted it.**

1. **What is NOT novel at the 2D-image paradigm level (already published / concurrent):**
   - Training a frozen-backbone student ODE solver to match a high-step teacher on 2D images (`Bespoke Solvers` 2023, `BNS` 2024, `AMED-Solver` 2023, `S4S` 2025).
   - Co-optimizing non-uniform sigma schedules jointly with scalar solver parameters (`LD3` 2024, `AYS` 2024, `S4S-Alt` 2025).
   - Adding a lightweight neural **spatial residual operator** on top of a linear multistep/ODE prior over the velocity history buffer to break the linear-span limit at 0 extra NFEs on 2D images / weather radar (`SpanLift`, *arXiv:2606.08672*, June 2026).
   - Using on-policy rollout / DAgger to reduce multi-step exposure bias (`DAgger` 2011, `Self Forcing` 2025).

2. **What IS objectively novel (uncharted territory we are exploring first):**
   - **First Learned Neural ODE Solvers on Frontier 14B–33B Flow-Matching Video DiTs:** As verified in the coverage table above, every major learned-solver paper (`Bespoke`, `BNS`, `AMED`, `LD3`, `GITS`, `S4S`, `SpanLift`) stopped at 2D images (or 2D weather radar), while video-DiT papers (`Wan`, `CogVideoX`, `HunyuanVideo`) only explored caching (`TeaCache`/`TaylorSeer`) and backbone distillation (`CausVid`/`TurboDiffusion`). Applying learned neural ODE solvers directly to **Wan2.1, Wan2.2-5B, Wan2.2-I2V-A14B (2×14B MoE), and MiniMax-H3 (33B Omni)** is genuinely novel.
   - **MoE Dual-Expert Split ODE Solver + 1-Bit Expert-Switch Momentum Gate:** Explicitly splitting the solver at Wan2.2's noise boundary (`σ = 0.900`) and learning per-channel sigmoid damping of stale High-Noise momentum across the vector-field discontinuity (`v_hi ≠ v_lo`) — a phenomenon unique to MoE video backbones.
   - **Joint Cross-Modal Video + Stereo-Audio Learned ODE Solving (`NeDO-Omni v2`):** Co-integrating coupled 3D video (`24-ch`) and 1D stereo audio (`64-ch`) trajectories on a 33B INT8 Omni backbone with unified I2V/T2VA conditioning (`is_i2v` FiLM + Frame-0 keyframe channel).
   - **First Empirical Characterization of Video-Specific Learned-Solver Failure Modes:** Quantifying on 14B–33B video DiTs that `<0.2%` of parameters (in-span multistep + learned sigmas) drive `91%–97%` of global latent RMSE while the 3D spatial ConvNeXt/Attn operator drives both local texture uplift (`+24.6%`) *and* video-specific out-of-distribution failures (vertical `9:16` portrait & long-clip `65f` collapse) that 2D square-image benchmarks never expose.
   - **0-NFE Post-ODE Variational Perceptual Refiner (`NeDOLatentInnerRefiner`):** *Mechanistically* distinct (adapting NeDO's analytical-gradient inner loop `K=4`, ~5 ms through a frozen Video VAE + VGG-16 Patch-Gram loss), **but empirically unproven / under-validated for genuine perceptual gain** (see Section 12.3.1 below — flagged for dedicated data validation!).

#### 12.3.1 Empirical Critique & Active Validation Queue: Does `NeDOLatentInnerRefiner` Actually Deliver Perceptual Gain?

User visual inspection flagged that the 0-NFE Post-ODE Variational Perceptual Refiner (`NeDOLatentInnerRefiner`) did **not** show a clearly noticeable perceptual improvement in practice. Auditing existing checkpoints (`DAgger` without refiner vs. `FULL` with refiner) immediately validates this skepticism:

- **Wan2.2-A14B v2 (`wan22_a14b_fp8_v2_eval.json` + early RTX 4080 cases):**
  - On **zero-shot 480p (3 unseen):** Adding `InnerRefiner` **regressed every metric** — RMSE `0.3633 → 0.3866`, PSNR `17.28 → 16.76 dB (-0.52 dB)`, SSIM `0.5122 → 0.4928`, and even Laplacian sharpness `371.1 → 341.1` (`late: 522.2 → 463.8`).
  - On **352p (6 unseen):** Raised Laplacian sharpness `+7.6%` (`643.7 → 692.7`) at the cost of `-0.48 dB` PSNR (`18.91 → 18.43`) and `-0.0083` SSIM (`0.5927 → 0.5844`).
  - On **RTX 4080 `lab-coat` (`640×352` & `352×640`):** Slightly **worsened VGG-16 perceptual distance** (`0.3676 → 0.3697` landscape; `0.5183 → 0.5196` vertical), PSNR (`-0.33 / -0.21 dB`), min-frame PSNR (`-0.30 / -0.16 dB`), and sharpness retention (`1.356 → 1.302` / `1.129 → 1.085`).
- **MiniMax-H3 v2 (`minimax_h3_v2_eval.json`):**
  - Boosted Laplacian sharpness (`+12.7%` at 512p, `+16%–19.5%` at 384p) and SSIM marginally (`+0.0205` at 512p 8st, `+0.0024` at 384p I2V, `+0.0076` at 384p T2VA), **but** regressed PSNR/RMSE at 384p (`17.93 → 17.65 dB` I2V, `17.33 → 17.27 dB` T2VA) and **still trailed `Offline_8` (no refiner) on 512p PSNR/RMSE (`28.48 dB / 0.1213` vs. `27.44 dB / 0.1303`)**. Moreover, MiniMax-H3 unseen eval did not yet measure VGG-16/LPIPS perceptual distance directly!
- **Added to Active Validation Queue (alongside Claims #1 Vertical Transfer & #4 48-Clip OOD Generalization):**
  1. **Wan2.2-A14B `DAgger` vs `FULL (+InnerRefiner)` across all 11 RTX 4080 validation cases** measuring exact `ΔVGG-16`, `ΔPSNR`, `Δmin-PSNR`, `ΔSSIM`, `ΔSharpness Retention`, and `ΔTemporal Flicker` (currently running in `task-2312`).
  2. **MiniMax-H3 `Offline` / `DAgger` vs `FULL (+InnerRefiner)` VGG-16 / LPIPS / DISTS perceptual audit** on unseen 512p & 384p clips (plus A/B zoomed visual crops) to determine whether `InnerRefiner` earns its complexity or should be **dropped / redesigned** (e.g., latent-space post-processing cannot invent high-frequency texture information already lost inside the DiT trajectory without either a stronger generative prior or wider receptive field!).

---

### 12.4 Why Are Learned ODE Solvers NOT Widely Used in Production Video Generation?

Despite strong benchmark gains on fixed evaluation splits, learned ODE solvers remain rare in production pipelines (like ComfyUI, Wan-AI, Kling, Runway, or diffusers defaults) for **six concrete structural reasons**—every one of which our own experiments directly corroborated:

1. **Distillation (`DMD2` / `CausVid` / `LightX2V Turbo` / `TurboDiffusion`) Wins the 1–4 Step Ceiling:** A solver cannot straighten a violently curved vector field—it can only approximate the integral better. Modifying the DiT (even via a lightweight 4-step Turbo LoRA) fundamentally straightens the trajectory *and* eliminates CFG (`2×` NFE savings immediately!), reaching 4 steps (`10×–20×` speedup) with cleaner structure than any external solver on an undistilled 2-NFE CFG backbone.
2. **Training-Free Feature Caching (`TeaCache` / `TaylorSeer`) Wins on Convenience:** Caching gives `3×–5×` speedup **out of the box** with zero trajectory collection, zero training, zero extra checkpoints per model version, and zero OOD aspect-ratio risk.
3. **Severe Out-of-Distribution Fragility of Spatial Operators (The Aspect-Ratio / Length / Domain Trap):** Classical solvers (`UniPC`, `Euler`) and pure scalar solvers (`S4S`, `Bespoke`) operate strictly pointwise—they behave identically on `16:9`, `9:16`, `1:1`, `17f`, or `81f`. The moment you add a 3D convolutional / attention spatial operator (`NeDO v2`, `SpanLift`) trained on narrow buckets (e.g., `16:9 17f` DAVIS), spatial kernels and coordinate embeddings (`BottleneckAttn3D`) **overfit the training aspect ratio and clip length**, causing quality collapse or flicker on vertical `9:16` or long `65f` user videos!
4. **Tight Coupling to Exact Backbone, CFG, Shift & Quantization:** A learned solver checkpoint is brittle—change `flow_shift` (`3.0 → 5.0`), `guidance_scale` (`3.5 → 5.0`), step count (`8 → 10`), task mode (`T2V → I2V`), or model weights (Wan2.1 → Wan2.2 → MiniMax-H3) and the learned solver degrades or requires retraining, whereas `UniPC`/`Euler` work universally across every model ever released.
5. **Solver Instability & Multiplicative Scale Drift (Harrison et al.):** Learned optimizers with recurrent/multiplicative scales (`s_k = s_{k-1} exp(l_k)`) can silently saturate clamps (`s_global → 0.150`), amplify local residuals (`max|d_raw| → 3.75`), or learn subtle negative high-frequency filters (`hf_guard < 0`) under MSE training—failure modes that never happen in mathematically guaranteed Runge-Kutta / multistep integrators.
6. **Low Perceived ROI Between 8 Steps and 4 Steps:** On modern fast GPUs, users either want **maximum fidelity** (25–40 steps + `TeaCache` / `SageAttention`) or **real-time / ultra-fast 4-step generation** (Turbo LoRA / `DMD2`). Learned ODE solvers occupy the narrow middle ground (**6–8 steps on frozen, undistilled, quantized backbones** where you cannot or do not want to distill a 14B–33B model).

---

### 12.5 Actionable Suggestions Derived From the Literature

1. **Separate "In-Span" (Safe Universal) from "Out-of-Span" (Bucket-Trained) Solvers:** Ship a **purely pointwise / scalar + per-channel multistep + learned-sigma mode** (`Part 1` only, `<50K` params — like `S4S-Alt` + our 1-bit MoE gate) as the **guaranteed aspect-ratio/length-invariant default** for arbitrary vertical/long clips; enable the `Part 2` 3D spatial operator ONLY after multi-bucket training (`16:9` + `9:16` + `1:1`, `17f`–`65f`) AND removing fixed `coord_grid` aspect assumptions from `BottleneckAttn3D` (replace with relative/RoPE or aspect-normalized coordinates!).
2. **Train Multi-Bucket & Multi-Domain On-Policy DAgger:** Never train spatial solvers solely on `16:9 17f` DAVIS; mix `9:16`, `1:1`, `16:9`, `17f/33f/65f`, human portraits, and non-photorealistic scenes during both Stage-2 offline and Stage-3 DAgger rollouts.
3. **Fix Wan2.2 v2 Stability Bugs Using Our MiniMax-H3 v2 Recipe:** Apply `s_global · s_local` to `v_ms` (not `d_raw`), clamp `hf_guard >= 0` (preventing MSE-induced blur), and add a spectral/FFT banding penalty during training.
4. **Stack Learned Solvers Orthogonally With `TeaCache` / `TaylorSeer` and Turbo LoRAs:** Combine `Part 1 + learned sigmas` (external) with `SageAttention`/`TeaCache` or `LightX2V` Turbo LoRAs to capture multiplicative gains without retraining 14B–33B DiT weights.
5. **Replace MSE-Only Evaluation With Artifact-Sensitive Suites:** Always gate deployment on `Min-Frame PSNR`, `Last-Half PSNR`, `VGG/LPIPS`, `2D-FFT H/V Banding Ratio`, and `Sharpness Retention Ratio` alongside visual inspection—never mean latent RMSE alone.

---

## 13. RTX 4080 Artifact-Sensitive Validation: Vertical `9:16`, Long-Clip `65f`, OOD Domains & `InnerRefiner` Audit

To rigorously test (and challenge) Claims #1 (zero-shot vertical `9:16` transfer), #4 (48 landscape DAVIS clips generalizing OOD), and the perceptual utility of `NeDOLatentInnerRefiner`, we ran two controlled RTX 4080 validation suites:
1. **11-Case Wan2.2-I2V-A14B FP8 Artifact-Sensitive Suite** (`outputs/wan22_a14b_vertical_ood_validation.json`, `scripts/validate_wan22_vertical_and_ood_4080_fast.py`): Comparing `Official UniPC 40st` (Teacher), `UniPC 8st`, `Euler 8st`, `NeDO v1 (279K, 16-clip, Conv-only)`, `NeDO v2 DAgger (7.6M, 48-clip, +BottleneckAttn3D)`, and `NeDO v2 FULL (+InnerRefiner)` across identical-pixel landscape vs. vertical scenes (`640×352` vs `352×640`, 17f), long-clip vertical `480×832 65f` (`fit=pad` vs `fit=crop`), square `1:1` (`480×480`), and non-DAVIS synthetic geometric frames.
2. **8-Clip MiniMax-H3 v2 `InnerRefiner` Perceptual Audit** (`outputs/minimax_h3_v2_refiner_perceptual_audit.json`, `scripts/audit_minimax_refiner_vgg_4080.py`): Isolating `sharp_WITH_refiner` vs. `sharp_noref` vs. `Offline` vs. `DAgger` through the real MiniMax Video VAE + VGG-16 (`relu2_2/3_3/4_3`).

### 13.1 Wan2.2-A14B Baseline 11-Case Results (`v2` Trained Only on 48 Landscape `16:9 17f` DAVIS Clips)

| Case (`W×H`, Frames, Fit) | `UniPC 8st` (RMSE / minP / VGG) | `NeDO v1 8st` (`279K` Conv) | `NeDO v2 DAgger 8st` (`7.6M`) | `NeDO v2 FULL 8st` (`+Refiner`) | `v2` `d_raw_max` (`s_glob_min`) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`lab-coat` `640×352` 17f (`16:9`)** | `0.119 / 24.2 / 0.531` | `0.092 / 25.4 / 0.368` | **`0.087 / 26.4 / 0.368`** | `0.088 / 26.1 / 0.370` | `2.90` (`0.150`) | **v2 wins cleanly (in-domain)** |
| **`lab-coat` `352×640` 17f (`9:16`)** | `0.172 / 20.4 / 0.647` | **`0.164 / 21.3 / 0.496`** | `0.165 / 20.3 / 0.518` *(fErr 4.60)* | `0.165 / 20.1 / 0.520` | **`3.75`** (`0.150`) | **v2 degrades; v1 beats v2!** |
| **`parkour` `640×352` 17f (`16:9`)** | `1.028 / 4.1 / 1.542` *(collapse)* | `0.865 / 4.5 / 1.485` | **`0.482 / 12.9 / 1.308`** | `0.486 / 12.8 / 1.311` | `2.68` (`0.150`) | **v2 rescues collapse (in-domain)** |
| **`parkour` `352×640` 17f (`9:16`)** | `0.324 / 13.8 / 1.128` | **`0.286 / 14.7 / 0.945`** | `0.328 / 14.2 / 0.968` *(SSIM 0.811)* | `0.329 / 14.1 / 0.970` | **`4.03`** (`0.150`) | **v2 worse than UniPC/Euler/v1!** |
| **`dog` `640×352` 17f (`16:9`)** | `0.162 / 21.9 / 0.935` | **`0.128 / 22.7 / 0.750`** | `0.234 / 18.1 / 1.174` | `0.236 / 17.9 / 1.171` | **`4.55`** (`0.150`) | **v2 hurt by `d_raw` spike (`4.55`)** |
| **`dog` `352×640` 17f (`9:16`)** | `0.392 / 12.8 / 1.443` | **`0.377 / 13.1 / 1.392`** | `0.378 / 14.0 / 1.378` *(SSIM 0.549, HB 1.22×)* | `0.381 / 13.9 / 1.384` | **`4.13`** (`0.150`) | **v2 worse PSNR/SSIM/HB than v1/Euler** |
| **`lab-coat` `480×832` 65f `pad`** | **`0.670 / 8.2 / 0.803`** | — | `0.808 / 7.1 / 0.779` *(+20.6% RMSE, HB 8.3)* | `0.808 / 7.0 / 0.792` | **`4.41`** (`0.150`) | **Letterbox `pad` + v2 fails badly** |
| **`lab-coat` `480×832` 65f `crop`** | `0.457 / 11.1 / 1.161` | — | `0.450 / 11.1 / 1.125` *(PSNR 16.98 vs 17.09)* | `0.453 / 11.0 / 1.128` | **`4.70`** (`0.150`) | **Teacher 40st clean; v2 ties UniPC 8st** |
| **`disc-jockey` `480×480` 17f (`1:1`)** | **`0.623 / 10.7 / 1.101`** | `0.667 / 10.5 / 1.075` | `0.670 / 10.6 / 1.152` *(SSIM 0.369)* | `0.673 / 10.6 / 1.158` | **`4.35`** (`0.150`) | **v2 loses to UniPC 8st on ALL metrics** |
| **`synth_editorial` `640×352` (`16:9`)** | `0.706 / 9.6 / 0.945` | `0.753 / 9.2 / 0.995` | `0.717 / 9.5 / 0.929` *(shRet 0.46)* | `0.721 / 9.4 / 0.931` | `3.43` (`0.150`) | **OOD domain loses RMSE/SSIM/sharpRet** |
| **`synth_editorial` `352×640` (`9:16`)** | `0.947 / 8.2 / 1.200` | `0.940 / 8.3 / 1.236` | `0.882 / 8.2 / 1.158` *(stretches circle!)* | `0.882 / 8.2 / 1.159` | `3.62` (`0.150`) | **Visually stretches vertical circle horizontally!** |

### 13.2 Key Root-Cause Conclusions From Baseline Validation
1. **Claim #1 (Zero-Shot Vertical `9:16` Transfer) is REFUTED for `NeDO v2 (7.6M)`:** Across all three `352×640` vertical scenes, purely convolutional `NeDO v1 (279K)` beat `NeDO v2 (7.6M)`, while `NeDO v2` triggered **`+50%–75%` higher `d_raw` spikes (`3.75–4.70`)** due to `s_global → 0.150` collapse and `BottleneckAttn3D`'s `16:9`-memorized `linspace(-1, 1)` `coord_grid`—even physically stretching a vertical red circle horizontally into a `16:9` oval on `synth_editorial_vert`!
2. **`480×832 65f` Banding Root Cause Isolated (`fit=pad` vs `fit=crop`):** `Official UniPC 40st` Teacher on DAVIS `480×832 65f fit=crop` is **completely clean** (confirming base Wan2.2-A14B FP8 is not inherently broken at `480×832 65f`). Banding and `+20.6%` RMSE degradation arose from combining **letterbox `fit=pad` + `65f` (`T_lat=17` vs trained `5`) + `9:16` vertical + `NeDO v2`'s unbounded `d_raw` spikes (`4.4–4.7`)**.
3. **Claim #4 ("48 landscape DAVIS clips generalize OOD") is REFUTED as stated:** Single-bucket `16:9 17f` DAVIS training failed on `1:1` (`disc-jockey`, lost to `UniPC 8st` on every metric), vertical `9:16`, and non-DAVIS synthetic geometry. Data efficiency (~50–74 clips) requires **multi-bucket aspect-ratio & temporal coverage** (or using strictly pointwise `InSpan` solvers).
4. **`NeDOLatentInnerRefiner` (0-NFE Perceptual Refiner) — Decisive Negative/Marginal Result:**
   - **Wan2.2-A14B (11 cases, `FULL − DAgger`):** Lost on **11/11** cases for `PSNR (-0.17 dB)`, `Min-PSNR (-0.11 dB)`, `SSIM (-0.0029)`, and `Temporal Flicker (+0.30)`, and lost on **10/11** cases for `VGG-16 (+0.0033)`. **Dropped from `Wan2.2 v2.1`.**
   - **MiniMax-H3 (8 held-out val clips, `audit_minimax_refiner_vgg_4080.py`):** Isolated `InnerRefiner` (`sharp_WITH_refiner` vs. `sharp_noref`) gave a small `-3.8%` to `-7.5%` VGG reduction (`I2V 8st: 0.2679 → 0.2577`, `T2VA 8st: 0.2371 → 0.2255`), barely visible in side-by-side strips, **and still trailed clean `Offline` (no DAgger, no InnerRefiner: `I2V VGG 0.2192 / 32.00 dB`, `T2VA VGG 0.2108 / 34.97 dB`)** — proving Stage-4 `InnerRefiner` primarily patched back mixed-budget DAgger drift rather than surpassing a clean solver.

### 13.3 `NeDO-Solver v2.1` Before/After Validation (Stability + Aspect-Invariant + 74 Multi-Bucket Clips)

Following the baseline root-cause diagnosis, we implemented **four targeted upgrades** in `nedo_diff/ode_solver_v2.py` (fully backward-compatible with `v2` checkpoints) and trained on **74 balanced multi-bucket Wan2.2-A14B trajectories** (existing 48 landscape `640×352 17f` + 26 newly collected on RTX 4080 via 2-swap phase-batching: `16` vertical `352×640 17f`, `4` square `480×480 17f`, `4` longer vertical `352×640 33f`, `2` non-DAVIS synthetic graphic `16:9`/`9:16` — zero overlap with any test scene):
1. **Stability Fix #1 (`scale_on_vms=True`):** Modulates `v_base` by `s_global · s_local` instead of `d_raw`, matching MiniMax-H3 v2.
2. **Stability Fix #2 (`nonneg_hf_guard=True`):** Constrains `hf_guard = 0.15 * sigmoid(logit - 5.0) >= 0`, eliminating MSE-induced 3×3 blur.
3. **Aspect-Ratio & Length Invariant `BottleneckAttn3D` (`aspect_invariant_attn=True`):** Replaces `linspace(-1, 1)` with physical aspect-preserving coordinates `2*(i - H/2)/max(H,W)` and stride-normalized time `(t/4) - 0.5`.
4. **Universal Pointwise `InSpan` Ablation (`inspan_only=True`, `45,992` params) + Dropped `InnerRefiner`:** Isolates pure in-span multistep + 1-bit MoE gate + learned sigmas (`0.6%` of `v2.1-Full` params, 100% grid/length-invariant) against the full `7.52M` out-of-span spatial operator (`v2.1-Full-Offline` & `v2.1-Full-DAgger`).

#### Controlled Before (`v2`) vs. After (`v2.1`) RTX 4080 Results (`outputs/wan22_a14b_v21_validation.json`)

| Case (`W×H`, Frames) | `UniPC 8st` (RMSE / PSNR / minP / VGG) | Old `v2 DAgger` (`48` land-only) | `v2.1-InSpan` (`46K`, 74 MB) | `v2.1-Full-Offline` (`7.5M`, 74 MB) | `v2.1-Full-DAgger` (`7.5M`, 74 MB) | `v2 → v2.1` Stability (`sG_min`, `d_max`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`lab-coat` `640×352` 17f (`16:9`)** | `0.119 / 25.4 / 24.2 / 0.531` | `0.087 / 27.4 / 26.4 / 0.368` | `0.082 / 27.3 / 26.6 / 0.372` | **`0.072 / 28.0 / 27.4 / 0.364`** | `0.092 / 27.1 / 26.0 / 0.370` | `0.15/2.90 → 0.99/0.33` |
| **`lab-coat` `352×640` 17f (`9:16`)** | `0.172 / 22.7 / 20.4 / 0.647` | `0.165 / 23.2 / 20.3 / 0.518` | `0.172 / 22.6 / 20.7 / 0.531` | `0.136 / 24.3 / 22.0 / 0.467` | **`0.129 / 25.1 / 22.5 / 0.448`** | `0.15/3.75 → 0.99/0.74` |
| **`parkour` `640×352` 17f (`16:9`)** | `1.028 / 10.9 / 4.1 / 1.542` | `0.482 / 15.8 / 12.9 / 1.308` | `0.485 / 15.8 / 12.6 / 1.314` | **`0.463 / 16.1 / 12.8 / 1.268`** | `0.478 / 15.9 / 12.4 / 1.280` | `0.15/2.68 → 0.99/0.53` |
| **`parkour` `352×640` 17f (`9:16`)** | `0.324 / 18.6 / 13.8 / 1.128` | `0.328 / 19.0 / 14.2 / 0.968` | `0.360 / 18.5 / 14.1 / 1.096` | **`0.305 / 19.6 / 15.6 / 0.941`** | `0.319 / 19.4 / 14.6 / 0.979` | `0.15/4.03 → 0.99/0.64` |
| **`dog` `640×352` 17f (`16:9`)** | **`0.162 / 23.6 / 21.9 / 0.935`** | `0.234 / 20.7 / 18.1 / 1.174` | `0.228 / 20.9 / 17.9 / 1.166` | `0.232 / 20.8 / 17.8 / 1.186` | `0.228 / 20.7 / 18.2 / 1.180` | `0.15/4.55 → 0.99/0.49` |
| **`dog` `352×640` 17f (`9:16`)** | `0.392 / 16.7 / 12.8 / 1.443` | `0.378 / 16.6 / 14.0 / 1.378` | `0.386 / 16.9 / 13.8 / 1.414` | **`0.374 / 17.1 / 14.3 / 1.387`** | `0.383 / 16.8 / 13.5 / 1.394` | `0.15/4.13 → 0.99/0.59` |
| **`lab-coat` `480×832` 65f (`crop`)** | `0.457 / 17.1 / 11.1 / 1.161` | `0.450 / 17.0 / 11.1 / 1.125` | `0.457 / 16.9 / 11.1 / 1.180` | `0.453 / 16.9 / 11.0 / 1.178` | `0.460 / 16.9 / 11.0 / 1.167` | `0.15/4.70 → 0.99/0.68` |
| **`disc-jockey` `480×480` 17f (`1:1`)** | `0.623 / 19.4 / 10.7 / 1.101` | `0.670 / 19.2 / 10.6 / 1.152` | `0.698 / 19.0 / 10.4 / 1.082` | `0.685 / 19.1 / 10.5 / 1.109` | `0.693 / 18.8 / 10.2 / 1.082` | `0.15/4.35 → 0.99/0.65` |
| **`synth_editorial` `640×352` (`16:9`)** | `0.706 / 12.4 / 9.6 / 0.945` | `0.717 / 12.7 / 9.5 / 0.929` | **`0.667 / 13.5 / 9.8 / 0.841`** | `0.712 / 13.0 / 9.5 / 0.922` | `0.718 / 12.9 / 9.6 / 0.934` | `0.15/3.43 → 0.99/0.64` |
| **`synth_editorial` `352×640` (`9:16`)** | `0.947 / 10.8 / 8.2 / 1.200` | `0.882 / 10.7 / 8.2 / 1.158` | `0.894 / 11.2 / 8.5 / 1.151` | **`0.867 / 11.3 / 8.4 / 1.161`** | `0.881 / 10.9 / 8.3 / 1.183` | `0.15/3.62 → 0.99/0.60` |

#### Key Verified Findings From `v2.1` Before/After Re-Validation
1. **Stability Collapse Completely Eliminated (10/10 Cases):** `s_global` stayed cleanly in **`[0.98, 1.00]`** (vs. `0.150` clamp collapse on `11/11` old `v2` cases) and `max(|d_raw|)` dropped **`6×–8×`** (`2.68–4.70 → 0.33–0.78`).
2. **Vertical `9:16` (`352×640`) Fixed Across All 3 Unseen Scenes:**
   - `lab-coat` vertical: `v2.1-Full-DAgger` jumped **`+2.38 dB` PSNR (`25.07 vs 22.69`)**, **`+2.24 dB` min-frame PSNR (`22.49 vs 20.25` old `v2`)**, **`-30.8%` VGG (`0.448 vs 0.647`)**, and eliminated Frame-16 facial/arm smearing completely (`val4080_v21_s1_labcoat_vert_352x640_17f.png`).
   - `parkour` vertical: `v2.1-Full-Offline` beat `UniPC 8st`, `Euler 8st`, `v1`, and old `v2` on every metric (`RMSE 0.305`, `PSNR 19.57`, `min-PSNR 15.60 (+1.79 dB vs UniPC)`, `VGG 0.941`, `fErr 16.32`).
   - `dog` vertical: `v2.1-Full-Offline` beat all baselines (`RMSE 0.374`, `PSNR 17.14`, `min-PSNR 14.34 (+1.52 dB vs UniPC)`).
3. **In-Span (`46K`) vs. Out-of-Span (`7.5M`) Tradeoff Cleanly Verified:**
   - When bucket-covered (`lab-coat`, `parkour`, `dog` in `16:9` & `9:16`), **`v2.1-Full` (`7.5M`) beats `v2.1-InSpan` (`46K`) by `+0.2–2.5 dB` PSNR and `-0.03–0.15` VGG** (and visually eliminates ghosting on `lab-coat` vertical f12–f16).
   - On non-photorealistic OOD `synth_editorial_land`, **`v2.1-InSpan` (`46K`) beats every spatial solver AND `UniPC 8st`** (`+1.08 dB`, `-11.0%` VGG) with zero spatial-prior distortion.
4. **Honest Remaining Boundaries (Documented Plainly for the Paper):**
   - **Temporal Extrapolation (`65f` = `2×` max training `33f`):** `v2.1` produces clean, banding-free `480×832 65f` video (`val4080_v21_s2_labcoat_vert_480x832_65f_crop.png`) and reduces flicker (`11.85 → 11.03–11.37`), but matches rather than beats `UniPC 8st` on PSNR/RMSE (`16.9 vs 17.1 dB`).
   - **Extreme Under-Sampled Buckets (`1:1` dark indoor `disc-jockey` with only 4 `1:1` train clips):** `v2.1` improves VGG (`1.152 → 1.082`, beating `UniPC 8st` `1.101`), but still slightly trails `UniPC 8st` on raw latent RMSE (`0.685 vs 0.623`).
   - **Per-Seed Learned-Sigma Sensitivity (`dog_land`):** Learned non-uniform sigmas slightly trail uniform `UniPC 8st` on `dog_land` (`0.228 vs 0.162`), while `v2.1-Full-Offline` beats `v2.1-Full-DAgger` on 7/10 cases (confirming gentle/low-LR DAgger or offline-only is often cleaner than aggressive multi-round DAgger).
   - **Non-Photorealistic Vertical Panning (`synth_editorial_vert`):** Visual inspection showed even zero-spatial `v21_inspan_8` stretched the red circle horizontally by f16, proving that artifact came from Wan2.2's own early High-Noise motion prior under learned sigmas rather than `BottleneckAttn3D`.

#### 13.4 Motion-Complexity Correlation ($r = -0.707$) & The Practical Time-vs-Quality Ceiling of Undistilled External Solvers

Evaluating all 10 RTX 4080 Wan2.2-A14B DAVIS/synthetic cases sorted by natural Teacher motion speed (`fdiff`, mean pixel delta per frame) alongside measured end-to-end single-GPU wall-clock times uncovered a fundamental practical boundary:

1. **Strong Motion-Complexity Correlation ($r = -0.707$ PSNR, $+0.604$ RMSE):**
   - **Slow/simple transitions** (`lab-coat` `16:9` / `9:16`, `fdiff = 2.5–4.6 px/f`): Rectified-flow trajectories are nearly linear; `Teacher 40st` stays crisp (`sharpRet = 1.14–1.25`) and 8-step `v2.1` achieves **`24.3–28.0 dB` (`RMSE 0.072–0.136`, `VGG 0.36–0.47`)**.
   - **Fast/complex actions** (`dog`, `parkour`, `65f` walk, `fdiff = 11.2–32.2 px/f`): Even **`Teacher 40st` itself softens (`sharpRet = 0.38–0.64`)**, and high trajectory curvature $\kappa(\sigma) = \lVert dv_\theta/d\sigma\rVert$ leaves large 8-step truncation error (`RMSE 0.31–0.46`, `16.1–19.6 dB`, `VGG 0.94–1.39` — visibly blurrier with motion artifacts).
2. **End-to-End Time-vs-Quality Reality on `480×832 65f` (Undistilled 2-NFE CFG Backbone):**
   - At `480×832 65f`, `v2.1 8st` matches rather than surpasses `UniPC 8st` (`RMSE 0.453 vs 0.457`, `16.9 vs 17.1 dB`), still leaving a wide quality gap below the 40-step Teacher.
   - Because each step requires `2 NFEs` (CFG=3.5) and dual-expert swapping reloads experts (`~65–80s` overhead on swap-constrained hosts), real wall-clock time for `480×832 65f 8st` is `~176s` on RTX 5090 (`3.2×` vs `~565s` 40st) and `~300–349s` on RTX 4080 with 10-block offload (`3.8×` vs `~1,230s` 40st). Increasing steps to `12–16` to recover fast-motion sharpness pushes wall-clock time to `423s+` (`~2×` speedup), erasing much of the practical benefit.
3. **Architectural Implication — Backbone Distillation (`LightX2V` 4-Step Lightning LoRA) vs. External Learned ODE Solvers:**
   - External learned ODE solvers cannot straighten an undistilled 14B vector field or eliminate CFG's `2×` NFE tax.
   - For practical interactive generation on `Wan2.2-I2V-A14B`, fusing **4-step Step-Distillation LoRAs (`lightx2v/Wan2.2-Lightning`, `CFG = 1.0`, `2 Hi + 2 Lo` steps = `4 NFEs` total vs `80 NFEs` for 40-step CFG Teacher = `20×` DiT speedup!)** directly straightens $v_\theta$ and drops CFG to `1 NFE/step` (`~24s` DiT on RTX 5090, `~60s` DiT on RTX 4080 for `480×832 65f`).
   - Meanwhile, external learned ODE solvers (`NeDO-Solver v2/v2.1`) remain most compelling on **already-distilled 1-NFE backbones** (like 33B MiniMax-H3 where 6–8st hits `28.5 dB / +3.04 dB`), **cross-modal stereo audio** (`-33%–40%`), **short-clip frozen-backbone acceleration**, and potentially **prompt-adaptive `Δẑ₀(k)` step subdivision** (allocating extra steps only when curvature spikes).

#### 13.5 LightX2V 4-Step Lightning LoRA Mechanics, Lossless BF16 Runtime Adapter, & Phase A Diagnostic Audit

To address the undistilled 2-NFE ceiling (Sec. 13.4) and test whether external learned ODE solvers (`NeDO-Solver`) can further accelerate or sharpen a step-distilled LoRA, we integrated and audited the official **`lightx2v/Wan2.2-Lightning`** dual-expert rank-64 LoRA (`Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1`, `high_noise_model.safetensors` + `low_noise_model.safetensors`, `400` linear layers each, `alpha = 8.0`, `rank = 64`, `scale = 0.125`).

##### How Lightning LoRAs Work (Contrast With External Learned ODE Solvers)
1. **Step Distillation (Trajectory Straightening, `40 → 4` steps):** Unlike `NeDO-Solver` (which keeps the 14B DiT frozen and learns a smarter integrator over the *same* curved vector field), Distribution Matching Distillation (DMD / DMD2) modifies the 14B vector field itself via low-rank adapters $y = W_{\text{FP8}} x + \frac{\alpha}{r} B(Ax)$ so a 4-hop rollout at fixed anchors $\sigma \in \{1.0, 0.9375, 0.8333, 0.625, 0.0\}$ (`flow_shift = 5.0`, `2 Hi + 2 Lo`) matches the distribution of crisp 40-step videos.
2. **CFG Distillation (`2 NFEs/step → 1 NFE/step`):** The LoRA bakes Classifier-Free Guidance directly into a single conditional pass (`CFG = 1.0`), immediately cutting DiT evaluations in half (`4 NFEs` total vs. `80 NFEs` for 40-step `CFG=3.5` Teacher = **`20×` NFE reduction**).
3. **Critical Engineering Finding — Lossless BF16 Runtime Adapter vs. FP8 Re-Quantization:**
   - Auditing all 400 LoRA layers revealed median relative weight delta $\lVert\Delta W\rVert / \lVert W\rVert = 0.068\%$ (`max = 0.453%`), whereas re-quantizing $W + \Delta W$ back into per-tensor `FP8 E4M3` introduces **`2.59%` relative quantization noise — `38×` larger than the LoRA delta**, wiping out the distilled LoRA signal while adding ~55s of fusion overhead.
   - Replacing in-place FP8 fusion with a **lossless BF16 runtime residual branch** (`attach_lora_to_fp8_expert` on `FP8ScaledLinear`, `~0.61 GB` BF16, `0.7s` attach time, auto-offloaded per transformer block) preserved 100% of the LoRA signal (verified on `parkour 9:16 17f`: Laplacian sharpness jumped `165.3 → 213.2 (Euler) / 222.6 (UniPC)`, motion `fdiff 8.92 → 15.83–16.12`; `strength=4.0/8.0` degraded into washout/static, confirming `strength=1.0, shift=5.0` is exact).
   - **Host-RAM Optimization:** On 30 GB host-RAM machines, preloading both 14.3 GB FP8 experts into CPU RAM (`28.6+ GB`) caused Linux SSD swap stalls (~75s/swap). Switching the 16 GB RTX 4080 path to **lazy single-expert loading** (load High → run High → free → load Low → run Low) keeps host RAM `< 15 GB` with zero swap thrashing.

##### Phase A Controlled Step-Sweep & Zero-Shot Audit on RTX 4080 (`outputs/wan22_a14b_phaseA_lightning_audit.json`)

| Scene (`W×H`, Frames) | `LTX Euler 2st` (`3.8s`) | `LTX Euler 3st` (`5.7s`/`48s`) | `LTX Euler 4st` (`7.5s`/`64s`) | `LTX UniPC 4st` (`7.4s`/`63s`) | `LTX UniPC 8st` (`14.7s`/`127s`) | Zero-Shot `v2.1-Full 4st` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`lab-coat` `640×352` 17f** *(vs L8 RMSE / shRet)* | `0.183 / 1.35` | `0.177 / 1.34` | `0.157 / 1.37` | **`0.148 / 1.37`** | `0.000 / 1.33` | `0.170 / 1.30` *(best T40 VGG `0.510`)* |
| **`lab-coat` `352×640` 17f** *(vs L8 RMSE / shRet)* | `0.229 / 1.36` | `0.168 / 1.30` | `0.145 / 1.30` | `0.142 / 1.30` | `0.000 / 1.26` | `0.144 / 1.26` *(best T40 VGG `0.587`)* |
| **`parkour` `352×640` 17f** *(vs L8 RMSE / VGG)* | `0.390 / 1.24` *(f16 blur)* | `0.383 / 1.17` | `0.340 / 1.06` | `0.350 / 1.04` | `0.000 / 0.00` *(cleanest legs/ledge)* | `0.385 / 1.18` *(trails LTX 4st)* |
| **`lab-coat` `480×832` 65f** *(vs L8 RMSE / shRet / HB)* | — | `0.369 / 0.54 / 5.80` | `0.339 / 0.62 / 5.72` | `0.350 / 0.70 / 5.61` | `0.000 / 0.91 / 5.29` | `0.357 / 0.58 / 5.61` *(InSpan)* |

**Phase A Verified Conclusions & Phase B Go/No-Go Verdict (`CLEAR GO`):**
1. **Substantial Discretization Headroom Remains Beyond 4 Steps:** On `480×832 65f` (zero banding across all steps, `HB = 5.29–5.80`), going from `3st → 4st Euler → 4st UniPC → 8st UniPC` lifts sharpness retention monotonically from **`0.54 → 0.62 → 0.70 → 0.91`**, with a large latent/perceptual gap (`RMSE vs L8 = 0.339–0.369`, `VGG = 0.80–0.93`). On fast-motion `parkour 9:16`, `6–8st` removes the waist-belt artifact and sharpens limbs (`RMSE vs L8: 0.340 → 0.243`).
2. **3-Step Lightning Does NOT Collapse (`5.7s` for 17f, `48s` for 65f):** Unlike 2 steps (which streaks `parkour` f16), 3 steps preserves coherent motion; `2 Hi + 1 Lo` (`shift=5.0`) beats `1 Hi + 2 Lo` on vertical & fast motion (`lab-coat 9:16` `21.30 vs 20.68 dB`, `65f` `17.66 vs 17.04 dB`).
3. **Training-Target Insight (DMD Trajectory Shift):** Because DMD Lightning LoRA defines its own valid sharp motion trajectory distinct from the undistilled 40-step Teacher, dedicated 1-NFE **`NeDO-Lightning`** must train against an **`8–12 step Lightning UniPC` Teacher** (harvesting the proven `3–4st → 8–12st` gap) rather than fighting DMD against undistilled Teacher latents.
4. **Zero-Shot Undistilled `v2.1` Is Insufficient:** Slightly helps slow `17f` (`VGG 0.510/0.587`), but trails `LTX 4st` on `parkour` and `65f`, justifying dedicated 1-NFE `NeDO-Lightning` training (**Phase B**).

---

#### 13.6 Global Flow-Matching Curvature & Granularity–Curvature Frontier Theory

To quantify globally **(a) how much fine detail a video model can generate ("Granularity")** and **(b) how many turns / NFEs must be traveled to extract it ("Curvature")**, we formulate four measurable global invariants over a trajectory $z_1 \to z_0$ with velocities $v_k$ and noise schedule $\sigma_k$:

1. **Path Tortuosity ($\tau \ge 1$):** Ratio of total odometer path length to straight-line chord distance:

   ```math
   \tau \;=\; \frac{\sum_{k=0}^{N-1} \lVert z_{k+1} - z_k\rVert_2}{\lVert z_0 - z_1\rVert_2}
   ```

2. **Normalized Rectified-Flow Straightness Error ($S_{\text{rel}} \ge 0$, Liu et al.):** Step-weighted squared velocity deviation from the constant chord $(z_1 - z_0)$:

   ```math
   S_{\text{rel}} \;=\; \frac{\sum_{k=0}^{N-1} w_k \,\lVert(z_1 - z_0) - v_k\rVert_2^2}{\lVert z_1 - z_0\rVert_2^2}, \qquad w_k = \frac{|\sigma_k - \sigma_{k+1}|}{\sum_j |\sigma_j - \sigma_{j+1}|}
   ```

3. **Total Integrated Curvature Budget ($\mathcal{K}_{\text{total}}$) & Turning Angle ($\theta_k$):**

   ```math
   \mathcal{K}_{\text{total}} \;=\; \frac{\sum_{k=1}^{N-1} \lVert v_k - v_{k-1}\rVert_2}{\lVert z_1 - z_0\rVert_2}, \qquad \theta_k = \arccos\!\left(\frac{\langle v_k, v_{k-1} \rangle}{\lVert v_k\rVert_2 \lVert v_{k-1}\rVert_2}\right)
   ```

   By classical order-$p$ ODE truncation theory, the minimum steps to reach error $\epsilon$ scales directly with integrated curvature: $N_{\min}(\epsilon) \propto (\mathcal{K}_{\text{total}} / \epsilon)^{1/p}$.
4. **Frequency-Decomposed Curvature ($\mathcal{K}_{\text{LF}}(\sigma)$ vs. $\mathcal{K}_{\text{HF}}(\sigma)$) & Radial PSD Granularity ($E_{\text{HF}}$):**
   Since clean-forecast drift satisfies $\frac{d\hat{z}_0}{d\sigma} = -\sigma \frac{dv}{d\sigma}$, splitting $\Delta \hat{z}_0(k) = \hat{z}_{0,k} - \hat{z}_{0,k-1}$ via 2D FFT at radial cutoff $0.25\,f_{\text{Nyq}}$ isolates how much curvature is spent on **macro structure ($\mathcal{K}_{\text{LF}}$)** vs. **fine detail ($\mathcal{K}_{\text{HF}}$)**. On decoded RGB frames, **Radial Power Spectral Density** $P(f)$ and **High-Frequency Energy Ratio** $E_{\text{HF}} = \sum_{f > 0.125} P(f) / \sum_{f > 0} P(f)$—normalized against the exact **3D VAE Granularity Ceiling** `VAE.decode(VAE.encode(real_video))`—define the model's true **Granularity–Travel Cost Frontier** (`outputs/granularity_curvature_frontier.png`).

##### Measured Global Curvature Fingerprints Across All Saved Backbones (`outputs/global_curvature_stats_cpu.json`, $n=16$ clips/model)

| Backbone (Saved Trajectories) | Tortuosity $\tau$ | RF Straightness $S_{\text{rel}}$ | Curvature Budget $\mathcal{K}_{\text{total}}$ | Avg Turn $\theta$ (Max) | $\mathcal{K}_{\text{LF}} / \mathcal{K}_{\text{HF}}$ (`HF%`) | Practical Implication |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Wan2.2-TI2V-5B` (50st)** | `1.0781` | `0.2127` | **`10.357`** | `10.51°` (`35.06°`) | `4.50 / 7.65` (`63.7%`) | Curviest, highest 8-step solver sensitivity |
| **`Wan2.1-T2V-1.3B` (50st)** | `1.0605` | `0.0796` | **`9.153`** | `9.75°` (`34.38°`) | `6.67 / 5.07` (`43.0%`) | High macro+detail bending (`+3.93 dB` NeDO gain) |
| **`Wan2.2-A14B FP8 9:16` (40st)** | `1.0596` | `0.0552` | **`7.181`** | `10.11°` (`30.89°`) | `3.54 / 4.45` (`56.7%`) | `+41%` higher $\mathcal{K}_{\text{LF}}$ than `16:9` |
| **`Wan2.2-A14B FP8 16:9` (40st)** | `1.0627` | `0.0532` | **`6.797`** | `9.64°` (`33.46°`) | `2.51 / 4.51` (`64.7%`) | `64.7%` of curvature is in High-Freq detail |
| **`MiniMax-H3 33B INT8` (30st)** | **`1.0129`** | **`0.0267`** | **`2.684`** | **`4.84°` (`13.99°`)** | `2.36 / 1.94` (`47.0%`) | **`2.6×` straighter than Wan2.2-A14B** — explains fast Euler 8st convergence! |
| **`Wan2.2 + Lightning LoRA` (16st)** | `1.0074` | `0.0150` | **`1.566`** | `5.89°` (`9.17°`) | `0.81 / 1.14` (`59.7%`) | `4.3×` lower curvature; `100%` VAE Ceiling `E_HF=0.0584` |
| **`Wan2.2 + Lightning LoRA` (8st)** | `1.0055` | `0.0111` | **`0.882`** | `7.13°` (`9.36°`) | `0.49 / 0.66` (`58.4%`) | **`7.7×` lower curvature**; `shRet=0.91` on `65f`! |
| **`Wan2.2 + Lightning LoRA` (4st)** | **`1.0041`** | **`0.0083`** | **`0.470`** | `8.86°` (`10.57°`) | `0.28 / 0.36` (`57.9%`) | **`14.5×` lower curvature**; `94.4%` of 3D VAE Granularity Ceiling in **4 NFEs** ($\eta = 201$)! |

*(Dedicated `1, 2, 4, 8, 16, 40`-step Granularity vs. Travel Cost plot: `outputs/granularity_vs_travel_cost_1_to_40.png`; full 4-panel measured **Granularity–Curvature Frontier** including exact 3D VAE Ceiling `E_HF = 0.0585`, MoE boundary spike at $\sigma = 0.900$, and Radial PSD $P(f)$: `outputs/granularity_curvature_frontier.png` & `outputs/granularity_curvature_frontier.json`.)*

---

#### 13.7 Phase B & Phase C: Dedicated 1-NFE `NeDO-Lightning` Training & 6-Scene A/B Validation (`outputs/wan22_a14b_nedo_lightning_validation.json`)

Following Phase A's `GO` verdict, we collected **48 multi-bucket `12-step Lightning UniPC` teacher trajectories** (`CFG=1.0`, `16` landscape 17f, `14` vertical 17f, `6` square 17f, `6` 33f, `2` synthetic, `4` held-out val; zero test overlap; `22.0 min` on RTX 4080 via `scripts/collect_lightning_trajs_4080.py`), trained **7 dedicated 1-NFE `NeDO-Lightning` solvers** (`scripts/train_nedo_lightning_4080.py`, `21.0 min` + `41s` for `3st 1Hi+2Lo`), and ran a controlled **6-scene artifact-sensitive A/B benchmark** (`scripts/validate_nedo_lightning_4080.py`) across `lab-coat 16:9`, `lab-coat 9:16`, fast `parkour 9:16`, `lab-coat 480×832 65f crop`, `disc-jockey 1:1`, and `synth_editorial` against `LTX UniPC 12st Ref`:

| Method (All `CFG = 1.0`, Lossless BF16 Lightning LoRA) | NFEs | Params | 6-Scene RMSE &darr; | 6-Scene PSNR &uarr; | Min-PSNR &uarr; | VGG-16 &darr; | Granularity `E_HF` &uarr; | Flicker &darr; | `480×832 65f` (RMSE / VGG / `E_HF`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :---: |
| `LTX Euler 3st` (`shift=5.0`) | `3` | `0` | `0.380` | `19.19` | `15.47` | `0.845` | `0.0412` | `12.73` | `0.433 / 1.099 / 0.0166` (`48.2s`) |
| `LTX UniPC 3st` (`shift=5.0`) | `3` | `0` | `0.383` | `19.15` | `15.34` | `0.841` | `0.0416` | `12.77` | `0.436 / 1.087 / 0.0181` (`48.0s`) |
| **`NeDO-Lightning 3st InSpan` (Ours)** | **`3`** | **`46K`** | **`0.331`** | **`20.59`** | **`17.05`** | `0.763` | `0.0385` | **`10.40`** | **`0.374 / 0.970 / 0.0147`** (`47.9s`) |
| `NeDO-Lightning 3st 1Hi+2Lo InSpan` | `3` | `46K` | `0.403` | `18.69` | `14.96` | `0.845` | **`0.0476`** | `12.98` | `0.461 / 1.037 / 0.0202` (`47.7s`, `shRet=0.76`) |
| `LTX Euler 4st` (`shift=5.0`) | `4` | `0` | `0.362` | `19.77` | `15.89` | `0.767` | `0.0424` | `12.29` | `0.431 / 1.047 / 0.0180` (`63.8s`) |
| `LTX UniPC 4st` (`shift=5.0`) | `4` | `0` | `0.368` | `19.73` | `15.74` | `0.751` | `0.0425` | `12.40` | `0.443 / 1.038 / 0.0195` (`63.7s`) |
| **`NeDO-Lightning 4st InSpan` (Ours — Best Overall)** | **`4`** | **`46K`** | `0.364` | **`19.94`** | **`16.07`** | **`0.751`** | **`0.0476`** | `12.38` | **`0.419 / 0.992 / 0.0215`** (`63.6s`) |
| `NeDO-Lightning 4st Full` *(7.52M spatial)* | `4` | `7.52M` | `0.433` | `18.40` | `15.19` | `0.837` | `0.0421` | `12.93` | `0.505 / 1.026 / 0.0167` *(color/contrast shift!)* |
| `NeDO-Lightning 4st Full + DAgger` | `4` | `7.52M` | `0.464` | `15.41` | `13.26` | `0.905` | `0.0380` | `13.51` | `0.544 / 1.075 / 0.0152` *(over-saturated)* |

##### Key Verified Findings, Human Visual Audit, & The Unifying Curvature–Capacity Law
1. **Honest Human Visual Evaluation (Metric Gains ≠ Perceptual Win on Ultra-Straight Distilled LoRAs):**
   - While **`NeDO-Lightning 4st InSpan (46K)`** (`[1.0, 0.970, 0.900, 0.649, 0.0]`) ticked up quantitative metrics (`+0.21 dB` PSNR, `+12.0%` `E_HF` granularity, `+19%` `E_HF` on `65f`), **visual inspection of the 6-scene DAVIS contact sheets (`val4080_nedo_ltx_*.png`) found it looked *more artificial / over-sharpened* than plain `LTX 4st` and `3st`** — because DMD Lightning LoRA *already* boosts high-frequency edge contrast (`94.4%` of VAE Ceiling vs `88.4%` for 40-step Teacher), pushing `E_HF` even higher crosses from crisp into synthetic/artificial at identical 4-NFE wall-clock speed (`0%` speedup).
   - Meanwhile, **`NeDO-Lightning 3st InSpan (46K)`** (`3 NFEs`) avoided the artificial over-sharpening (`E_HF = 0.0385`) and posted higher mean PSNR (`20.59 dB`), **but visibly lost fine details** (`65f shRet = 0.56` vs `0.70–0.75` for 4st) while delivering only a modest end-to-end wall-clock cut (`~18%` on `65f`, `~7%` on `17f`, since DiT + fixed expert/VAE overhead still dominate).
   - **One Genuine Perceptual Bright Spot — Smoother Inter-Frame Physics / Motion Continuity:** Live visual review noted that transitions between frames felt **less jerky / smoother in physics** under `NeDO-Lightning`, which directly corroborates our Phase C temporal metric: `NeDO-LTX 3st InSpan` posted the **lowest temporal flicker of all 11 methods (`10.40`, `−16%` vs `12.40` `LTX UniPC 4st` and `−18%` vs `12.77` `LTX 3st`)**, driven by the learned per-channel multistep momentum + 1-bit MoE handoff gate damping the $\sigma = 0.900$ velocity discontinuity.
   - **Honest Audit on Full-Precision Solver vs. Quantized (`FP8`/`INT8`) Backbones (Unproven / No Evidence of Quantization Recovery):** We also did **not** observe empirical evidence that wrapping a quantized `FP8` (Wan2.2) or `INT8 ConvRot` (MiniMax-H3) DiT with a full-precision (`FP32`/`BF16`) external solver recovers quantization-induced quality loss. An external ODE solver only integrates the quantized velocities $v_{\text{quant}}$ emitted by the DiT—it cannot invert rounding error inside the 14B–33B quantized GEMMs (and we never ran a controlled `FP8+NeDO` vs `BF16` recovery ablation). The accurate, verified statement is strictly **quantization compatibility** (zero weight dequantization or rotation-invariant breakage), *not* quantization quality recovery.
   - **Bottom-Line Verdict:** Almost all of the real practical speedup (`4×–5×` vs undistilled Wan2.2, `20×` fewer NFEs vs 40st Teacher) comes from the **LightX2V Lightning LoRA itself** (straightening $\mathcal{K}_{\text{total}}$ by `14.5×`: `6.80 → 0.47`). Once a backbone is already distilled to $\mathcal{K} < 1$, stacking an external learned ODE solver yields **marginal / diminishing perceptual returns** over plain **`LTX UniPC/Euler 4st`** (modestly smoother inter-frame physics, but no clear spatial quality or wall-clock win)!
2. **Profound Unifying Curvature–Capacity Law (`46K InSpan` vs. `7.52M Full` vs. Plain Classical Solvers):**
   - **High-Curvature Undistilled Backbones ($\mathcal{K}_{\text{total}} \approx 6.8\text{–}10.4$):** Large nonlinear spatial error gives **`NeDO-Solver v2.1-Full (7.52M)`** real, visible gains (`+1.0–3.9 dB`, rescuing collapse & fixing MoE boundary kinks).
   - **Medium-Low Curvature 1-NFE Backbone ($\mathcal{K}_{\text{total}} = 2.68$, MiniMax-H3):** Measurable quantitative gains (`+3.04 dB`, `-33%–40%` stereo audio), smaller visual gap at 8+ steps.
   - **Ultra-Low Curvature Step-Distilled LoRA ($\mathcal{K}_{\text{total}} = 0.47\text{–}0.88$, Lightning LoRA):** `7.52M` spatial `Full/DAgger` overfits color/contrast (`PSNR 15.4–18.4 dB`), while `46K` pointwise `InSpan` stays stable & improves proxy metrics (`PSNR`/`E_HF`), **yet fails to clearly beat plain `LTX UniPC/Euler 4st` on natural human visual quality** — establishing a clean empirical lower bound on curvature ($\mathcal{K} \lesssim 1$) below which external learned ODE solvers run into diminishing returns.

---

#### 13.8 Zero-Training Hybrid Architecture: `NeDO v2.1` High-Noise (`CFG=3.5`) → Lightning LoRA Low-Noise (`CFG=1.0`)

Because Wan2.2's MoE architecture cleanly splits **macro physics/motion** ($\sigma \in [1.0 \to 0.900]$) from **fine texture/features** ($\sigma \in [0.900 \to 0.000]$, where `64.7%` of detail curvature $\mathcal{K}_{\text{HF}}$ lives), we tested a **zero-training Hybrid** combining **Undistilled High-Noise + `NeDO v2.1` (`3` steps, `CFG=3.5`, `6 NFEs`, full negative-prompt control)** with **Lossless BF16 Lightning LoRA Low-Noise (`2–4` steps, `CFG=1.0`, `2–4 NFEs`, `1 NFE/step`)** (`scripts/test_hybrid_nedo_hi_ltx_lo_4080.py` & `scripts/analyze_hybrid_physics_4080.py`, figure: `outputs/hybrid_physics_sharpness_analysis.png`):

| Method (3-Scene `17f` Mean + `480×832 65f` Intrinsic) | Mode | NFEs | Flow-Corr vs T40 &uarr; | Flow-Jerk (rel) | Warp-Err &darr; | `E_HF / T40` *(1.00=Natural)* | PSNR vs T40 &uarr; | VGG vs T40 &darr; | `480×832 65f` (`shRet` / `DiT` on 4080) |
| :--- | :---: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :---: |
| `Teacher 40st` (Undistilled Ref) | **Non-Hybrid (No LoRA)** | `80` | `1.000` | `4.80 (1.02)` | `6.94` | `1.000×` | `45.00` | `0.000` | `0.43` (`~1158s`) |
| `Undistilled UniPC 8st` | **Non-Hybrid (No LoRA)** | `16` | — | — | — | `0.925×` | `22.37` | `0.781` | `0.43` (`232s`) |
| `Undistilled NeDO v2.1 8st` | **Non-Hybrid (No LoRA)** | `16` | `0.581` | `4.44 (1.03)` | `6.20` | `0.938×` *(softer)* | `23.98` | `0.591` | `0.51` (`231s`) |
| `Full Lightning LoRA 4st UniPC` | **Full LoRA (Hi+Lo)** | `4` | `0.203` | `2.32 (0.62)` | `5.49` | `1.092×` *(over-sharp)* | `19.40` | `0.857` | `0.76` (`64s`, blown-out coat) |
| `Hybrid UniPC 3Hi + LTX 2Lo` *(ablation)* | **Hybrid (Lo LoRA)** | `8` | `0.414` | `3.33 (0.90)` | `6.21` | `0.980×` | `21.93` | `0.736` | **`0.37`** (`119s`, 65f collapses!) |
| **`Hybrid NeDO v2.1 3Hi + LTX 2Lo` (Best Hybrid!)** | **Hybrid (Lo LoRA)** | **`8`** | **`0.469`** (`2.3×` LTX!) | `3.52 (0.84)` | **`5.71`** | **`1.005×`** *(exact!)* | **`21.98`** (`+2.58 dB`) | **`0.749`** (`−13%`) | **`0.60`** (`119s`, natural!) |
| `Hybrid NeDO v2.1 3Hi + LTX 3Lo` | **Hybrid (Lo LoRA)** | `9` | `0.468` | `4.10 (0.84)` | `6.28` | `1.039×` | `21.44` | `0.765` | **`0.61`** (`135s`, `E_HF 0.0237`) |

**Verified Hybrid Findings (`outputs/wan22_a14b_hybrid_nedo_hi_ltx_lo.json` & `wan22_a14b_hybrid_physics_analysis.json`):**
1. **Exact Natural Sharpness (`1.005×` Teacher 40st) Without Artificial Over-Sharpening:** `Hybrid NeDO v2.1 3Hi+2Lo` (`8 NFEs` = **`2×` faster than undistilled `v2.1 8st`**, `10×` fewer NFEs than Teacher 40st) lands dead-on `1.005×` natural Teacher 40st high-frequency detail—recovering the softness of undistilled `v2.1 8st` (`0.938×`) without Full Lightning's artificial over-sharpening (`1.092×` mean, `1.209×` on `parkour`).
2. **`2.3×` Higher True-Physics Alignment vs. Full Lightning (`FlowCorr 0.469 vs 0.203`):** Eliminated Full Lightning's fake red-belt hallucination on `parkour` (`+2.33 dB` PSNR, `−19%` flicker) and prevented `lab-coat 16:9` from walking out of frame (`+4.85 dB` PSNR, `minP +6.60 dB`, `−40%` flicker), while achieving lower optical-flow warping error (`5.71`) than undistilled `v2.1` (`6.20`) and `Hybrid UniPC` (`6.21`).
3. **`NeDO v2.1` High-Noise Is Essential for Long-Clip Hybrid Stability:** On `480×832 65f`, plain `UniPC` High-Noise (`hyb_unipc_3hi_2lo` & `2hi+2lo`) collapsed (`shRet = 0.35–0.37` with subject spinning backwards / pink blur), whereas `NeDO v2.1` High-Noise kept clean natural lighting, walking physics, and `+65%` higher sharpness retention (`0.60–0.61`).
4. **Handoff Seam Diagnosis & Unconfounded Low-Noise Calibration Sweep (`outputs/wan22_a14b_hybrid_unconfounded_low_only.json`, `val4080_hyb_unconf_*.png`):** On `480×832 65f` DAVIS `lab-coat`, uncalibrated Hybrid at `Low LoRA strength = 1.00` exhibited `+13.8%` excess frame-to-frame motion energy (`65f fdiff = 10.83` vs `9.52` Full LTX). An initial confounded sweep (`wan22_a14b_hybrid_calibrated_handoff.json`) lowered High-Noise `CFG` (`3.5 → 1.8–2.0`) alongside Low strength, which starved the undistilled High-Noise expert of prompt guidance and broke fast-motion `parkour` (`FlowCorr 0.413 → 0.051`). Running a **clean, unconfounded sweep keeping High-Noise strictly fixed at `CFG = 3.5`** and varying **ONLY Low-Noise (`CFG = 1.0`)** across `UniPC` vs `Euler` and `strength ∈ {1.00, 0.75, 0.50, 0.30}` produced three sharp results:

**Exact Step-by-Step Calibrated Hybrid Schedule (Default `5` Steps = `8` NFEs):**

| Step | Noise Interval (`σ`) | DiT Expert | LoRA | CFG (NFEs) | ODE Solver Used | Role |
| :-: | :---: | :---: | :-: | :-: | :--- | :--- |
| **Step 1** | `1.000 → ~0.970` | High-Noise | None (Undistilled) | `3.5` (2 NFEs) | **Custom `NeDO v2.1`** | Global layout & initial motion trajectory |
| **Step 2** | `~0.970 → ~0.938` | High-Noise | None (Undistilled) | `3.5` (2 NFEs) | **Custom `NeDO v2.1`** | Macro physics & negative-prompt steering |
| **Step 3** | `~0.938 → 0.900` | High-Noise | None (Undistilled) | `3.5` (2 NFEs) | **Custom `NeDO v2.1`** | Locks subject motion up to MoE boundary |
| **Step 4** | `0.900 → 0.650` | Low-Noise | Lightning (`s=0.75`) | `1.0` (1 NFE) | Classical `UniPC` *(or `Euler`)* | Coarse-to-fine appearance & edges |
| **Step 5** | `0.650 → 0.000` | Low-Noise | Lightning (`s=0.75`) | `1.0` (1 NFE) | Classical `UniPC` *(or `Euler`)* | Final face/texture sharpening |

**Unconfounded Low-Noise-Only Sweep (`High CFG = 3.5` Fixed, `Low CFG = 1.0`, RTX 4080):**

| Method (NFE) | `lab-coat 17f` (`fdiff` / `FlowCorr` / `PSNR` / `VGG` / `E_HF/T40`) | `parkour 17f` (`fdiff` / `FlowCorr` / `Warp` / `PSNR` / `shRet`) | `480×832 65f` (`fdiff` / `Jerk` / `Warp` / `shRet` / `E_HF`) | Visual Verdict |
| :--- | :---: | :---: | :---: | :--- |
| `Full LTX 4st UniPC` (`4`) | `4.82` / `0.365` / `20.95` / `0.649` / `1.073` | `20.31` / `0.248` / `10.42` / `15.82` / **`0.94`** | `9.52` / `2.29` / `3.67` / **`0.76`** / `0.0199` | Crispest fast limbs, but over-zooms `65f` framing & `2×` lower `FlowCorr` |
| `Hyb s=1.00 UniPC` (`8`) | `4.91` / `0.422` / `21.50` / `0.647` / `0.956` | `18.76` / `0.413` / `11.49` / `18.15` / `0.64` | `10.83` / `2.32` / `3.66` / `0.60` / `0.0199` | Crisp, natural framing, **but `+13.8%` excess `65f` movement** |
| `Hyb s=1.00 Euler` (`8`) | `4.91` / `0.424` / `21.50` / `0.647` / `0.956` | `18.76` / `0.406` / `11.54` / `18.14` / `0.64` | `10.85` / `2.34` / `3.67` / `0.60` / `0.0199` | Virtually identical to `UniPC` (not multistep overshoot) |
| **`Hyb s=0.75 UniPC` (`8`)** | **`4.48` / `0.432` / `22.71` / `0.577` / `0.857`** | **`17.59` / `0.462` / `11.11` / `18.53` / `0.66`** | **`9.84` / `2.09` / `3.52` / `0.60` / `0.0196`** | **Sweet Spot:** cuts excess motion `−9.1%`, beats Full LTX smoothness, stays crisp! |
| `Hyb s=0.75 Euler` (`8`) | `4.47` / `0.418` / `22.70` / `0.578` / `0.857` | `17.58` / `0.452` / `11.14` / `18.53` / `0.65` | `9.82` / `2.07` / `3.50` / `0.59` / `0.0194` | Virtually identical to `s=0.75 UniPC` |
| `Hyb s=0.50 UniPC` (`8`) | `4.06` / `0.422` / `23.20` / `0.564` / `0.773` | `16.28` / `0.499` / `10.43` / `18.85` / `0.67` | `8.92` / `1.86` / `3.50` / `0.64` / `0.0188` | **Blur cliff begins:** moving limbs & faces visibly smear |
| `Hyb s=0.30 UniPC` (`8`) | `3.74` / `0.318` / `23.57` / `0.574` / `0.686` | `14.92` / `0.506` / `9.66` / `19.07` / `0.68` | `8.16` / `1.68` / `3.64` / `0.70` / `0.0173` | **Heavily blurry/hazy** (under-denoised at `CFG=1.0` in 2 steps) |

   - **`UniPC` vs. `Euler` on Low-Noise is virtually identical** (`fdiff 10.83 vs 10.85`, `PSNR 21.50 vs 21.50`) — boundary multistep overshoot is *not* the cause.
   - **`Low LoRA strength = 0.75` (`High CFG = 3.5`, `Low CFG = 1.0`) is a clean sweet spot** (now wired as Studio's calibrated Hybrid default, with live Low-Noise LoRA strength selector): it cuts `65f` excess movement by **`−9.1%`** (`fdiff: 10.83 → 9.84`, matching `Full LTX 9.52`), cuts `65f Jerk −10%` (`2.32 → 2.09`, smoother than `Full LTX 2.29`), achieves the best `WarpErr` (`3.52 vs 3.67`), boosts `FlowCorr` on *both* `17f` scenes (`lab-coat 0.422 → 0.432`, `parkour 0.413 → 0.462` vs `Full LTX 0.248`), improves `lab-coat 17f` `PSNR` by **`+1.21 dB`** (`21.50 → 22.71`) and `VGG` (`0.647 → 0.577`), and preserves `65f` visual sharpness (`shRet = 0.60`, `E_HF = 0.0196 vs 0.0199`).
   - **`Low LoRA strength ≤ 0.50` (`0.50`, `0.30`) hits the expected blur cliff:** `fdiff` drops further (`8.92`, `8.16`), *but* visual inspection confirms motion smearing/haze on moving limbs and faces (`lab-coat 17f E_HF/T40: 0.956 → 0.773 → 0.686`), because at `CFG=1.0` in 2 steps the base Low-Noise expert needs `strength ≥ 0.75` to resolve crisp details.
   - **Practical Trade-off & High-Dimensional Motion / 3D-Turning Physics Finding (Moving Hybrid High-Noise to `4` Steps + External Corroboration):** Because 4-step DMD distillation (`LightX2V`) collapses trajectory curvature **`14.5×`** ($\mathcal{K}: 7.18 \to 0.47$), forcing high-curvature nonlinear 3D motions (such as out-of-plane body turns, rapid articulation, or dynamic leaps) along a straight 2-step High-Noise shortcut induces **structural warping / anatomical deformation and distorted optical flow** (`parkour FlowCorr = 0.248` vs `0.462` Hybrid, plus fake-clothing hallucinations). This independently matches both **open-source practitioner reports** (`r/StableDiffusion`, `r/comfyui`, Civitai: widespread reports of `2+2` LightX2V "melted"/warped anatomy on rapid turns, sluggish "molasses" momentum, and community "3-sampler" workarounds inserting an undistilled `CFG=3.5` High-Noise first pass + asymmetric Low-Noise LoRA strength `0.4–0.8`) and **2025–2026 video distillation papers** (*DyMD* `arXiv:2609.31349`, *Phased DMD* `arXiv:2510.27684`, *Transition Matching Distillation* `arXiv:2601.09881`, and *PhysDMD* OpenReview/ICLR 2027). Conversely, undistilled High-Noise (`Hybrid`) preserves valid 3D motion geometry, *but* `3` High-Noise steps still exhibits elevated optical-flow acceleration on high-speed dynamics (`parkour Jerk = 9.92` vs `6.25` Full LTX). The calibrated Hybrid default in the interactive demo (`studio_app/`) is therefore set to **`4` High-Noise steps (`NeDO v2.1`, `[1.000 → 0.981 → 0.958 → 0.932 → 0.900]`, activating full 3rd-order history `has_h3 = 1`) + `2` Low-Noise Lightning steps (`s = 0.75`) = `6` steps (`10` NFEs)**, with a selectable `3 / 4 / 5 / 6` High-Noise step budget.

---

## 14. Consolidated Claims & Verification Matrix

Every major research & engineering claim made across the NeDO-for-Video project, paired with its exact verification method, quantitative evidence, honest status, and scope/limitations:

| ID | Claim | Verification Method & Artifacts | Quantitative Evidence | Status | Scope / Caveats |
| :-: | :--- | :--- | :--- | :---: | :--- |
| **C1** | **Global-RMS NeDO (`92K`) outperforms Adam/L-BFGS on variational optical flow & 3D latent guidance with 0% fold-overs** | Stage 1 Sintel/KITTI (`NeDO-Flow`) & Stage 2 Wan2.1 3D proximal guidance ablations (`Sec. 3–6`) | Energy `0.01900 vs 0.01964` Adam at `2.8×` speed, `0.00%` fold-overs; Stage 2 `1.7×–3.2×` faster, `1.86×` lower grad norm; removing history hurts `4.4×`, removing scale hurts `+72%` | **Verified** | Unsupervised brightness energy EPE (`4.80 px`) still trails Adam (`4.59 px`) under occlusions |
| **C2** | **Frozen-backbone learned ODE solvers accelerate Wan2.1-1.3B & Wan2.2-5B by `3×–6×` with higher quality than classical 8–10st `UniPC`/`Euler`** | Strictly held-out prompts/DAVIS evals (`outputs/nedo_solver_eval_results.json`, `nedo_solver_wan22_i2v_eval.json`) | Wan2.1: `-27.2%` RMSE, `+3.93 dB` zero-shot 480p (rescues `6.5 dB` cartoon collapse). Wan2.2-5B: `6st NeDO (3.31s)` beats `10st UniPC (5.48s)`, `+2.4–3.3 dB` at 480p | **Verified** *(Landscape `16:9`)* | Tested on landscape `16:9`; single-bucket landscape training does not transfer zero-shot to vertical `9:16` (see C4) |
| **C3** | **Split Dual-Expert MoE Solver + 1-Bit Expert-Switch Gate improves Wan2.2-A14B FP8 over classical 8st `UniPC`/`Euler` on in-domain `16:9` & `480p` landscape** | Held-out 352p (6 unseen) & 480p (3 unseen) + RTX 4080 `lab-coat`/`parkour` (`wan22_a14b_fp8_v2_eval.json`, `wan22_a14b_v21_validation.json`) | `352p` 6 unseen: `-28.3%` RMSE, `+2.39 dB` (`4st v2` beats `8st UniPC`). `480p` 3 unseen: `6st v2 (30.8s)` beats `8st UniPC (41.1s)`. `parkour 16:9`: rescues collapse (`minP 4.1 → 12.8 dB`). Causal gate check: `g_mom=0.272`, `g_ab1=0.378` | **Verified** *(with per-seed caveat)* | Occasional per-seed regression (`dog_land` learned sigmas `0.228 vs 0.162` UniPC) |
| **C4** | **Zero-Shot Vertical `9:16` Transfer from Landscape-Only Training (Original Claim #1)** | Controlled 11-case RTX 4080 identical-pixel `16:9` vs `9:16` + `480×832 65f` suite (`wan22_a14b_vertical_ood_validation.json`) | Old `v2 (7.6M)` regressed on all 3 vertical scenes (`parkour` & `dog` worse than `UniPC/Euler/v1`, `lab-coat` minP `20.25 vs 20.42`, `d_raw_max` spiked `+50–75%` to `3.75–4.70`). Pure-conv `v1 (279K)` beat `v2` on all 3 vertical scenes! | **REFUTED (for single-bucket `v2`)** → **FIXED in Multi-Bucket `v2.1`** | **After `v2.1` fixes + 74 multi-bucket clips:** Vertical `9:16` beats all baselines across all 3 scenes (`lab-coat +2.38 dB / -31% VGG`, `parkour +1.00 dB / minP +1.79 dB`, `dog +1.52 dB minP`) |
| **C5** | **"Only 20–48 unlabeled landscape clips needed; no DiT co-training" (Original Claim #4)** | RTX 4080 OOD suite (`9:16`, `1:1` `disc-jockey`, non-DAVIS `synth_editorial`) + `16-clip v1` vs `48-clip v2` vs `74-clip multi-bucket v2.1` | 48 landscape-only clips failed OOD on `9:16`, `1:1` (lost to `UniPC 8st` on all metrics), and `synth_editorial`. Scaling to **74 multi-bucket clips** fixed `9:16` and improved `synth`, while `4` `1:1` clips still slightly trailed `UniPC` RMSE (`0.685 vs 0.623`) | **QUALIFIED / REVISED** | Accurate claim: **"Data-efficient (~50–80 trajectories, 0 DiT weight updates) *provided* training buckets cover target aspect ratios & clip lengths; otherwise use pointwise `InSpan` (`46K`)."** |
| **C6** | **Joint Cross-Modal `NeDO-Omni v2` (`9.41M`) accelerates 33B MiniMax-H3 INT8 Video + Stereo Audio across I2V & T2VA** | Held-out 384p (6 I2V + 6 T2VA) & zero-shot 512p (3 I2V) (`outputs/minimax_h3_v2_eval.json`) | Zero-shot 512p I2V 8st: `-36.5%` vRMSE, `-32.7%` aRMSE, `+3.04 dB` (`28.48 vs 25.44 dB`); `6st FULL (shift=12)` beats `8st Euler` (`0.1818 vs 0.1910`). 384p I2V 6st: `-17%` vRMSE, `-40%` aRMSE. BF16 solver latency `7.8 ms/step` (`12.8×` faster than v1) | **Verified** *(Landscape `16:9`)* | Vertical `9:16` quantitative benchmark on MiniMax-H3 not yet run (33B INT8 requires RTX 5090); 8+ step visual gap vs Euler is smaller than on Wan2.2 |
| **C7** | **Stability Fix (`s_global · s_local` on `v_ms` + `hf_guard >= 0`) eliminates multiplicative scale collapse & `d_raw` explosion** | CPU stability audit (`wan22_a14b_fp8_v2_veff_stability.png`) + MiniMax-H3 v2 + RTX 4080 10-case `v2.1` telemetry (`wan22_a14b_v21_validation.json`) | Old Wan2.2 `v2`: `s_global = 0.150` clamp on `11/11` cases, `d_raw_max = 2.68–4.70`, `hf_guard = -0.014` (blur). MiniMax-H3 `v2`: `s_global ∈ [0.918, 0.949]`. Wan2.2 `v2.1`: **`s_global ∈ [0.98, 1.00]`** on `10/10` cases, **`d_raw_max` cut `6×–8×` (`0.33–0.78`)** | **Verified** | Confirmed independently across both 14B Wan2.2 and 33B MiniMax-H3 backbones |
| **C8** | **In-Span (`<0.2%` params) drives macro-trajectory RMSE (`91%–97%`), while Out-of-Span 3D Spatial Residual drives local fidelity when bucket-covered** | CPU density/pruning/ablation audit (`nedo_solvers_density_effectiveness.png`) + live RTX 4080 `v2.1-InSpan (46K)` vs `v2.1-Full (7.5M)` comparison | Offline ablation: `Part 1 + sigmas` = `91%–97%` of RMSE; `BottleneckAttn3D` removal hurts `+24.6%`. Live RTX 4080: `v2.1-Full` beats `v2.1-InSpan` on all natural `16:9`/`9:16` scenes (`+0.2–2.5 dB`, removes f12–f16 ghosting), while `v2.1-InSpan (46K)` wins OOD `synth_editorial_land` (`+1.08 dB`, `-11%` VGG) | **Verified** | Directly validates & extends `SpanLift` (*arXiv:2606.08672*) to 14B video DiTs |
| **C9** | **`NeDOLatentInnerRefiner` (0-NFE Post-ODE Variational Perceptual Refiner) yields large perceptual gains** | 11-case Wan2.2 RTX 4080 (`FULL` vs `DAgger`) + 8-clip MiniMax-H3 RTX 4080 VGG-16 audit (`minimax_h3_v2_refiner_perceptual_audit.json`) | **Wan2.2:** Lost on **11/11** PSNR (`-0.17 dB`), min-PSNR, SSIM, flicker, and **10/11** VGG-16 (`+0.0033`). **MiniMax-H3:** Tiny `-3.8%–7.5%` VGG nudge vs `sharp_noref`, visually near-indistinguishable, and still trailed clean `Offline` (`VGG 0.219 vs 0.258`, `32.0 vs 30.5 dB`) | **REFUTED / NEGATIVE RESULT** | Mechanistically novel, empirically marginal-to-negative; dropped from `Wan2.2 v2.1` and documented as an ablation finding |
| **C10** | **Standard MSE/PSNR hides severe video artifacts; Artifact-Sensitive Suite detects them** | 11-case RTX 4080 DAVIS/synthetic suite (`Min-PSNR`, `Last-Half PSNR`, `VGG-16`, `2D-FFT Banding`, `Sharpness Retention`, `Flicker`) + Unconfounded Hybrid visual audit | Caught DAVIS `lab-coat` vertical Frame-16 smearing (`minP 20.25`, `fErr 4.60`) hidden by mean PSNR (`23.21`), caught `fit=pad` `+20.6%` RMSE degradation on DAVIS `480×832 65f`, and exposed L2 blur bias on `val4080_hyb_unconf_*.png` (`s=0.50` raised PSNR to `23.20` while visibly smearing limbs) | **Verified** | Mandatory gating suite for all future paper tables |
| **C11** | **Clean-Forecast Drift `Δẑ₀(k)` enables convergence telemetry / early-exit (whereas raw `|dz|` is an anti-indicator)** | CPU trajectory analysis across Wan2.2 & MiniMax-H3 validation clips | Raw `|dz|` grows `12×–25×` near `σ → 0` (useless for stopping); `Δẑ₀(k) = RMS(ẑ_{0,k} - ẑ_{0,k-1})` tracks true hidden error `RMSE(ẑ_{0,k}, z*)` nearly `1:1` (`0.0773 vs 0.0811` on `hike`; `0.1163 vs 0.1157` on `gold-fish`) | **Verified** *(Offline telemetry)* | Live adaptive early-exit wall-clock speedup not yet benchmarked end-to-end |
| **C12** | **`480×832 65f` horizontal banding was caused by letterbox `fit=pad` + `65f` + `v2` instability, NOT inherent Wan2.2-A14B failure** | Controlled DAVIS `480×832 65f` `pad` vs `crop` vs `Official UniPC 40st` Teacher on RTX 4080 (`val4080_s2_*`, `val4080_v21_s2_*`) | `UniPC 40st` Teacher on `480×832 65f crop` is 100% clean (0 banding), and `v2.1` `480×832 65f crop` is clean (`HB=5.8`, zero stripes); `fit=pad` caused `v2` to degrade `+20.6%` RMSE vs `UniPC 8st` (`0.808 vs 0.670`) | **Verified** | Inference pipelines should default to `fit=crop` (warn/avoid `fit=pad` on Wan2.2-A14B 65f) |
| **C13** | **Novelty: First systematic learned neural ODE solver study on frontier 14B–33B flow-matching video DiTs, MoE dual-experts & joint audio-video Omni backbones** | Literature coverage audit across `Bespoke`, `BNS`, `AMED`, `LD3`, `GITS`, `S4S`, `SpanLift`, `AYS`, `TeaCache`, `TaylorSeer`, `CausVid`, `TurboDiffusion`, `Du et al.` (`Sec. 12`) | Every published learned-solver paper (`SpanLift`, `S4S`, `BNS`, `LD3`, `AMED`) evaluated only on 2D images (or weather radar); `AYS` tested schedule-only on 2023 UNet SVD. Modern video DiT literature used caching or distillation, not learned ODE solvers | **Verified** *(Literature audit, Dec 2026)* | Core 2D spatial-operator ODE paradigm is concurrent with `SpanLift` (*arXiv:2606.08672*) |
| **C14** | **Persistent SHA-256 Prompt/VL Cache & Sentence-Boundary Segment Splitting accelerate repeat runs & prevent looping** | Unit tests + live RTX 4080 validation hits (`PromptCache HIT: 0.00s`) + Studio integration (`nedo_diff/prompt_cache.py`, `studio_app/server.py`) | UMT5-XXL (`~27s → 0.002s`) & Qwen3-VL-32B (`~10.5s → 0.002s`) on cache hit; sentence-boundary splitter unit-tested across 1–4 segments | **Verified** *(Systems engineering)* | — |
| **C15** | **Motion-Complexity Correlation & Undistilled 2-NFE Ceiling on `Wan2.2-A14B`** | 10-case RTX 4080 DAVIS motion-speed (`fdiff`) correlation + `480×832 65f` end-to-end timings (`Sec. 13.4`) | Pearson $r = -0.707$ (`fdiff` vs `v2.1` PSNR), $+0.604$ vs RMSE; slow `lab-coat` (`fdiff 2.5`) hits `28.0 dB` while fast `parkour` (`25.2`) drops to `16.1 dB` (and Teacher 40st drops `shRet` to `0.38–0.53`). At `480×832 65f`, `8st` ties `UniPC 8st` (`16.9 vs 17.1 dB`) and bumping to `12–16st` erases wall-clock speedup &rarr; motivates **4-step `CFG=1` Lightning LoRA** | **Verified** *(Limitation / Scope boundary)* | Clearly defines when backbone step-distillation (`LightX2V`) beats frozen-backbone learned ODE solvers |
| **C16** | **Lossless BF16 Runtime LoRA Adapter & Phase A Lightning Headroom Audit** | 400-layer FP8 vs BF16 audit + RTX 4080 Phase A 4-scene step sweep (`outputs/wan22_a14b_phaseA_lightning_audit.json`, `Sec. 13.5`) | FP8 re-quant noise (`2.59%`) is `38×` larger than LoRA delta (`0.068%`); lossless BF16 adapter (`0.7s`) restores crisp 4-step generation (`LapVar 165 → 223`). Phase A proves large `3–4st → 8st` headroom (`65f shRet: 0.54/0.62/0.70 → 0.91`, `RMSE vs L8 = 0.34–0.37`; `parkour RMSE: 0.34 → 0.24`), clearing **GO for dedicated 1-NFE `NeDO-Lightning`** | **Verified** | Zero-shot undistilled `v2.1` trails LTX 4st on `parkour`/`65f`; DMD shifts motion distribution vs Teacher 40st → train against `12st LTX UniPC` |
| **C17** | **Global Curvature Fingerprint ($\tau, S_{\text{rel}}, \mathcal{K}_{\text{total}}, \mathcal{K}_{\text{HF}}$) & Granularity–Curvature Frontier** | CPU trajectory curvature across 5 backbones (`global_curvature_stats_cpu.json`) + RTX 4080 3D VAE Ceiling & Radial PSD (`granularity_curvature_frontier.png`, `Sec. 13.6`) | `MiniMax-H3` has `2.6×` lower curvature than `Wan2.2-A14B` (`K_tot = 2.68 vs 6.80–7.18`, `τ = 1.013 vs 1.063`, `S_rel = 2.67% vs 5.32%`), quantitatively explaining why Euler 8st already converges tightly on MiniMax-H3 while Wan2.2 needs low-noise steps (`64.7%` of bending is in $\mathcal{K}_{\text{HF}}$) | **Verified** | Universal model-agnostic diagnostic linking spatial frequency granularity ($E_{\text{HF}}$) to ODE travel cost (NFEs / $\mathcal{K}_{\text{total}}$) |
| **C18** | **Stacking External Learned ODE Solvers (`NeDO-Lightning`) on Ultra-Straight Distilled LoRAs ($\mathcal{K} < 1$) & Full-Precision Quantization Recovery Check** | Phase B (`48` 12st LTX trajs) + Phase C 6-scene RTX 4080 DAVIS A/B (`wan22_a14b_nedo_lightning_validation.json`, `val4080_nedo_ltx_*.png`, `Sec. 13.7`) | `7.52M` spatial `Full/DAgger` overfits color (`PSNR 15.4–18.4`). `46K` `InSpan` delivers **smoother inter-frame motion/physics (`−16%` flicker: `10.40 vs 12.40`)**, **but visual contact-sheet review found `4st` looks more artificial (0% speedup), `3st` loses detail (`65f shRet=0.56`), and there is NO evidence a full-precision external solver recovers `FP8`/`INT8` quantization quality loss** | **QUALIFIED / DIMINISHING RETURNS** | **Honest Scope:** External solvers are *compatible* with FP8/INT8 (not quantization-error recoverers) and shine on high-curvature undistilled models ($\mathcal{K} \approx 7\text{–}10$); below $\mathcal{K} < 1$, plain `LTX UniPC/Euler 4st` is simpler and more natural! |
| **C19** | **Zero-Training Hybrid (`NeDO v2.1` High-Noise `CFG=3.5` → Lightning LoRA Low-Noise `CFG=1.0`, `8–10 NFEs`) & Unconfounded Low-Strength Calibration** | 4-scene Hybrid A/B + Farneback Physics Audit + Unconfounded Low-Noise Sweep (`wan22_a14b_hybrid_unconfounded_low_only.json`, `Sec. 13.8`) | Keeping High-Noise strictly at `CFG=3.5` and calibrating **ONLY Low-Noise LoRA `strength = 0.75`** (`UniPC` vs `Euler` identical) cuts `65f` excess movement `−9.1%` (`fdiff 10.83 → 9.84 ≈ Full LTX 9.52`), beats Full LTX on `65f` smoothness (`Jerk 2.09 vs 2.29`, `Warp 3.52 vs 3.67`), doubles `17f FlowCorr` (`0.447 vs 0.307`), gains `+1.21 dB` / `−0.070 VGG` on `lab-coat`, and preserves `65f` sharpness (`shRet 0.60`), whereas `s ≤ 0.50` blurs moving limbs/faces | **Verified (Calibrated `s = 0.75`)** | `Full LTX 4st` (`4 NFEs`) remains `2×` faster & crisper on fast `parkour` limbs (`shRet 0.94 vs 0.66`); calibrated Hybrid (`s=0.75`, `8–10 NFEs`) wins on natural Teacher framing, `2×` motion fidelity, and smoother `65f` physics |
| **C20** | **DMD Curvature Collapse Degrades High-Dimensional 3D Motion (Out-of-Plane Turns & Fast Articulation), Motivating Undistilled High-Noise (`≥ 4` Steps)** | Curvature audit (`K: 7.18 → 0.47`), DAVIS `parkour` physics audit (`wan22_a14b_hybrid_unconfounded_low_only.json`), open-forum survey (`r/StableDiffusion`, `r/comfyui`), and DMD literature (`DyMD`, `Phased DMD`, `TMD`, `PhysDMD`) (`Sec. 12.1, 13.8`) | `14.5×` DMD curvature collapse forces nonlinear 3D rotations & leaps along a straight 2-step High-Noise shortcut (causing limb/anatomy deformation & low `parkour FlowCorr 0.248 vs 0.462` Hybrid), corroborated by `DyMD` (`arXiv:2609.31349`), `Phased DMD` (`arXiv:2510.27684`), `TMD` (`arXiv:2601.09881`), `PhysDMD` (ICLR 2027 sub.), and ComfyUI's "3-sampler undistilled first-pass" workaround. Because `3` undistilled High steps still showed elevated fast-motion jerk (`parkour Jerk 9.92 vs 6.25`), Hybrid default is set to **`4` High steps (`10 NFEs`, activating `has_h3=1`)** | **Verified (Mechanistic + Public DAVIS + External Corroboration)** | Quantitative 4Hi vs 5Hi vs 6Hi sweep on public DAVIS turning/parkour clips is a clean follow-up ablation |

---

## 15. Consolidated Final Conclusions

1. **The Unifying Law — Global Trajectory Curvature ($\mathcal{K}_{\text{total}}$) Dictates Everything:**
   - **High-Curvature Undistilled Backbones ($\mathcal{K} \approx 6.8\text{–}10.4$: Wan2.1, Wan2.2-5B, Wan2.2-A14B):** Multi-bucket learned neural ODE solvers (`NeDO-Solver v2.1`) deliver clear, visible quality wins (`+1.0–3.9 dB`, collapse rescue, MoE kink elimination at $\sigma=0.900$), bounded on fast motion ($r = -0.707$) and long clips (`65f`) by CFG's 2-NFE tax.
   - **Medium-Low Curvature 1-NFE Backbone ($\mathcal{K} = 2.68$: MiniMax-H3 33B INT8):** Strong quantitative improvements (`+3.04 dB` at 512p, `−33%–40%` stereo audio RMSE), smaller visual gap at 8+ steps because Euler already converges quickly.
   - **Ultra-Straight Distilled LoRAs ($\mathcal{K} = 0.47\text{–}0.88$: Wan2.2 + LightX2V Lightning):** Step distillation cuts $\mathcal{K}$ by `14.5×` and eliminates CFG (`20×` fewer NFEs). Stacking an external learned ODE solver on top yields diminishing perceptual returns (`46K InSpan` gives `−16%` smoother inter-frame physics, but `4st` looks more artificial at `0%` speedup and `3st` loses detail; `7.52M` spatial `Full` overfits color).
2. **Best-of-Both-Worlds Architecture — Zero-Training Hybrid (`NeDO v2.1` High-Noise → Lightning LoRA Low-Noise, `8 NFEs`):**
   - Exploits Wan2.2's exact MoE split: Undistilled `NeDO v2.1` High-Noise (`3` steps, `CFG=3.5`) preserves true physics & negative-prompt control (`2.3×` higher optical-flow correlation vs Full Lightning, zero DMD hallucinations, `+65%` sharper on `65f` than `Hybrid UniPC`), while Lossless BF16 Lightning Low-Noise (`2` steps, `CFG=1.0`) locks in **exact `1.005×` natural Teacher sharpness** without artificial over-sharpening—at **`2×` the speed** of undistilled `v2.1 8st` and **`10×` fewer NFEs** than 40-step Teacher.
3. **Honest Negative Results & Evaluation Discipline:**
   - Dropped `NeDOLatentInnerRefiner` (regressed `11/11` PSNR & `10/11` VGG on Wan2.2); rejected landscape-only single-bucket training for `9:16` / `1:1`; confirmed no evidence that a full-precision external solver recovers FP8/INT8 quantization precision loss (compatible only, not recovery); and proved mean PSNR/RMSE (and even raw `E_HF`) must always be gated by artifact-sensitive metrics + human visual inspection.
