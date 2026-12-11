# Dataset & Checkpoint Card — `nedo-flow-solver`

This card documents the public generated trajectory datasets, trained solver checkpoints, and full visual evaluation gallery associated with **`nedo-flow-solver`**. Large binary files (`.pt`, `.gif`, bulk `.png`) are kept out of Git and packaged for companion Hugging Face Hub distribution.

**Privacy & Provenance Statement:** Every trajectory, checkpoint, metric JSON, and visual strip listed below is generated exclusively from **public datasets** (DAVIS 2017, MPI Sintel, KITTI, and procedural synthetic scenes). No private local user inputs, outputs, prompts, logs, or prompt-embedding caches (`studio/`, `cache/`) are included.

---

## 1. Trained Solver Checkpoints (`checkpoints/`, ~230 MB deduplicated)

| Checkpoint File | Backbone | Parameters | Size | Notes |
| :--- | :--- | --: | --: | :--- |
| `nedo_solver_v21_wan22_full_offline.pt` | `Wan2.2-I2V-A14B FP8` | `7,516,684` | `28.8 MB` | **Flagship multi-bucket solver** (used in Hybrid High-Noise & Non-Hybrid) |
| `nedo_solver_v21_wan22_full_dagger.pt` | `Wan2.2-I2V-A14B FP8` | `7,516,684` | `28.8 MB` | On-policy DAgger multi-bucket variant |
| `nedo_solver_v21_wan22_inspan.pt` | `Wan2.2-I2V-A14B FP8` | `45,992` | `0.18 MB` | Universal OOD-safe pointwise In-Span solver |
| `nedo_solver_v2_minimax_h3_offline.pt` | `MiniMax-H3 33B INT8` | `9,410,000` | `36.1 MB` | Joint Video + Stereo Audio `NeDO-Omni v2` (best clean perceptual fidelity) |
| `nedo_solver_v2_minimax_h3_dagger.pt` | `MiniMax-H3 33B INT8` | `9,410,000` | `36.1 MB` | On-policy DAgger Omni variant |
| `nedo_solver_v2_minimax_h3_sharp.pt` | `MiniMax-H3 33B INT8` | `9,410,000` | `36.1 MB` | Perceptual-loss ablation variant |
| `nedo_lightning_4st_inspan.pt` | `Wan2.2-A14B + LightX2V` | `45,988` | `0.18 MB` | 1-NFE 4-step In-Span study checkpoint (`C18`) |
| `nedo_lightning_3st_inspan.pt` | `Wan2.2-A14B + LightX2V` | `45,987` | `0.18 MB` | 1-NFE 3-step In-Span study checkpoint (`C18`) |
| `nedo_solver_wan22_i2v_48ch.pt` | `Wan2.2-TI2V-5B` | `679,000` | `2.6 MB` | 48-ch Frame-0-aware solver (`16:9`) |
| `nedo_solver_wan21_t2v_16ch.pt` | `Wan2.1-T2V-1.3B` | `277,000` | `1.1 MB` | 16-ch spatio-temporal solver (`16:9`) |
| `nedo_flow_v4_2d.pt` | Stage 1 Optical Flow | `92,000` | `0.4 MB` | Unsupervised 2D variational flow NeDO (`C1`) |

---

## 2. Generated Teacher Trajectory Datasets (`data/`, ~12.0 GB)

| Dataset Directory | Size | Clips / Format | Used For |
| :--- | --: | :--- | :--- |
| `wan22_a14b_v21_multibucket_trajs/` | `1.9 GB` | 74 multi-bucket DAVIS clips (`16:9`, `9:16`, `1:1`, `33f/65f`, 40st Teacher) | Training `NeDO-Solver v2.1` (`C4, C5, C7, C8`) |
| `wan22_a14b_fp8_trajs/` | `3.4 GB` | 48 landscape DAVIS 40st Teacher trajectories | Initial `v2` & curvature audit (`C3, C17`) |
| `wan22_a14b_v2_dagger/` | `1.8 GB` | On-policy DAgger rollout replay buffers | Stage-3 DAgger fine-tuning |
| `wan22_a14b_lightning_trajs/` | `748 MB` | 48 multi-bucket 12-step LightX2V UniPC trajectories (`CFG=1.0`) | `NeDO-Lightning` Phase B/C study (`C18`) |
| `wan22_phaseA_teacher_cache/` | `3.3 MB` | Cached 40-step Teacher latents (`lab-coat` 16:9/9:16, `parkour` 9:16) | Exact paired evaluation (`C16, C19`) |
| `minimax_h3_trajs/` + `minimax_h3_v2_i2v_trajs/` | `1.3 GB` | Joint video+stereo-audio MiniMax-H3 33B INT8 trajectories | Training & curvature audit for `NeDO-Omni v2` (`C6, C17`) |
| `wan_trajs/` + `wan22_i2v_trajs/` | `3.2 GB` | Wan2.1-1.3B & Wan2.2-5B Teacher trajectories | Stage 3 base solvers (`C2, C17`) |

---

## 3. Upstream Public Datasets & Models (Not Redistributed)
- **DAVIS 2017:** `https://davischallenge.org/davis2017/code.html`
- **Wan2.1 / Wan2.2-I2V-A14B:** `https://huggingface.co/Wan-AI`
- **LightX2V / Wan2.2-Lightning LoRAs:** `https://huggingface.co/lightx2v/Wan2.2-Lightning`
- **MiniMax-H3 Omni:** `https://github.com/MiniMax-AI`
