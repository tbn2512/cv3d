# CV3D Professor Feedback Verification — Results Interpretation & Conclusions

**Source Notebook:** [`cv3d_professor_feedback_verification.ipynb`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/notebooks/cv3d_professor_feedback_verification.ipynb)  
**Results Folder:** [`professor_feedback/`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback)  
**Purpose:** Plain-language interpretation of every verification experiment, hidden confounders uncovered, scientific conclusions, pre-report figure/table fixes, and 3 open team verification questions before writing the IEEE conference paper.

---

## Executive Summary (TL;DR)

Your verification suite did something far more valuable than simply confirming the initial numbers: **it uncovered two major hidden artifacts in the baseline benchmark and refuted one earlier untested hypothesis.** Addressing these openly will make your IEEE paper much stronger and protect it from reviewer criticism:

1. **Why baseline `nerfacto` looked terrible (`11.7–14.4 dB`) & Full 14-Run Aligned `no_app` Rerun:** Baseline `nerfacto` collapsed primarily due to Nerfstudio's default **`use_appearance_embedding=True`** (`SO3xR3` pose drift only cost `~0.7–1.1 dB`). Across all **14 aligned rerun experiments** (`box_1`: 6, `book_stack_1`: 6, `shoe_1 blur`: 2), disabling both lifts `nerfacto` on dense 80-view captures by **+2.89 to +8.33 dB** (pooled aligned 80v mean `14.08 → 19.22 dB`). **`splatfacto` still wins 10/10 aligned dense runs** (`22.88 dB` mean, `+1.80 to +6.85 dB` ahead of fixed `nerfacto`), shrinking the real dense-view gap to **~1.8–6.9 dB** (`3.66 dB` pooled mean). However, under **sparse views (`<=40` views)**, fixed `nerfacto (no_app)` collapses sharply (`19.31 → 10.93 dB`), whereas `splatfacto` remains coherent (`21.58 dB` at 40v).
2. **Why `shoe_1` collapsed to `~10.5 dB` on `orbit`/`spiral` but scored `~23 dB` on `blur` (Updated via Static-Desk Forensics):** Independent static-desk SIFT homography on raw top-down frames ([`scripts/measure_shoe_physical_rotation.py`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/scripts/measure_shoe_physical_rotation.py), `636–1,422` desk inliers on top-ranked `orbit`/`spiral` pairs [`179–1,422` across all 8 matched pairs] at `0.67–1.54 px` RMSE; [`fig_shoe_1_physical_rotation_proof.png`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/fig_shoe_1_physical_rotation_proof.png)) proves the sneaker **physically rotated** on the stationary wooden desk between early `(orbit, spiral)` takes and later `(holdout, blur)` takes (`~18.5°` 3D table-plane yaw / `~0.9 cm` offset, oblique mask IoU `0.52–0.63` vs. `0.85–0.91` on aligned `blur_moderate/heavy`), while unmasked Joint COLMAP accurately locked onto the stationary wooden desk/room (`100%` registration, `1.00–1.01 px` reprojection error).
3. **Joint COLMAP leakage (Point 1):** Pose leakage is negligible (`0.16°`), but shared 3D seed points give `splatfacto` a real **`+1.70 dB`** initialization advantage (`68.9k` vs. `39.2k` points), whereas `nerfacto` shifts by only `0.44 dB`. Rankings remain unchanged.
4. **Motion blur is NOT "free" (Point 2):** Even when PSNR looks flat, **`LPIPS` worsens monotonically on every object (+36% to +53%)** and COLMAP feature observations drop by **30%–59%**. Earlier apparent gains under moderate blur were confounded by closer test-view geometry (`box_1`), ISO 64 vs. ISO 100 sensor noise, and MSE favoring slight smoothing.
5. **Efficiency & 10k vs. 30k iterations (Point 3):** Warmed `splatfacto` renders at **113.5–142.7 FPS** (`1080×1920`, mean `123.63 FPS`) and **225.7–261.9 FPS** (`1080×607`, mean `244.64 FPS`) — **~345×–562× faster** than `nerfacto (no_app)` (`0.22 FPS` at `1080×1920`, `0.71 FPS` at `1080×607`) — while using **2.4×–5.4× less VRAM**. The `~1,117–1,162 s` `splatfacto` outlier time was a first-run CPU/JIT cold-start bottleneck (`16.7%` GPU utilization); steady-state 10k runs take `~526–596 s` (`mean 552.7 s`), matching or beating `nerfacto (no_app)` (`553–585 s`, `mean 568.1 s`). Running `30,000` iterations on `box_1` did **not** improve PSNR or change rankings.
6. **View sparsity `100% → 50% → 25%` (Point 4):** For `splatfacto`, 40 views (`50%`) is a reliable sweet spot (`-0.59` to `-2.13 dB`), and 20 views (`25%`) stays readable on planar text (`book_stack_1`: `20.21 dB`, `-1.91 dB`) while degrading on fine woven texture (`box_1`: `18.86 dB`, `-4.90 dB`, `+124%` floater Gaussians). In contrast, fixed **`nerfacto (no_app)` suffers a sharp volumetric cliff between 80 and 40 views** (`18.61 → 11.04 dB` on `box_1`, `20.02 → 10.82 dB` on `book_stack_1`), confirming that SfM point-cloud initialization provides superior sparse-view stability. Note: `10%` (8 views) remains **unexecuted**.
7. **`book_stack_2` failure hypothesis refuted (Point 5):** Top-35 pruning did **not** drop cross-session edges to zero (`v1_baseline_top35` actually kept 3,651 cross-session edges and registered 100%). Instead, COLMAP's single-model (`multiple_models=0`) initial seed selection is brittle under strict geometric thresholds (`16°`, `30` inliers). Relaxing mapper thresholds (`8°`, `15` inliers) restores **362/362 (100.0%)** registration.

---

## Quick Glossary of Key Metrics

| Metric / Term | What It Measures (Plain English) | Direction |
| :--- | :--- | :---: |
| **FG PSNR (dB)** | Pixel-level accuracy **only inside the foreground object mask** (ignores black background). | Higher ↑ is better |
| **Masked PSNR (dB)** | PSNR over the full image after zeroing out background pixels on both GT and prediction. | Higher ↑ is better |
| **Cropped SSIM** | Structural similarity (edges, contrast, local patterns) inside a tight bounding box around the object. | Higher ↑ is better (max 1.0) |
| **Masked LPIPS** | Perceptual similarity using a neural network (AlexNet); catches blurriness/smearing that PSNR misses. | Lower ↓ is better |
| **Render FPS / ms** | How fast a trained model renders one holdout frame after GPU warmup. | Higher FPS ↑ / Lower ms ↓ |
| **Peak VRAM (MB/GB)** | Maximum GPU memory allocated/used during training or evaluation. | Lower ↓ is better |
| **SfM / COLMAP** | Structure-from-Motion: estimates camera positions/angles and a sparse 3D point cloud from photos. | — |
| **# Gaussians** | Number of 3D Gaussian primitives in `splatfacto` (grows via densification). | Context-dependent |

---

## Detailed Section-by-Section Interpretation

### 1. Critical Discovery #1 — Why Baseline `nerfacto` Looked So Bad (`use_appearance_embedding` vs. Camera Drift)

*Sources:* [`camera_opt_drift_audit.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/camera_opt_drift_audit.csv), [`camera_opt_ablation.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/camera_opt_ablation.csv), [`camera_opt_ablation_book_stack_1.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/camera_opt_ablation_book_stack_1.csv), [`fig_camera_opt_ablation_book_stack_1_f00.png`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/fig_camera_opt_ablation_book_stack_1_f00.png), [`fig_camera_opt_ablation_box_1_f00.png`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/fig_camera_opt_ablation_box_1_f00.png), [`edge_overlay_book_stack_1_orbit_100_nerfacto_cam_opt_off_no_app.png`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/edge_overlay_book_stack_1_orbit_100_nerfacto_cam_opt_off_no_app.png)

#### In Plain English (What Was Tested)
Originally, `nerfacto` scored surprisingly poorly (`11.7–14.4 dB`) and looked washed-out/blotchy compared to `splatfacto` (`22.1–23.8 dB`). We first suspected Nerfstudio's default `SO3xR3` camera-pose optimizer was drifting away from COLMAP poses during training. We audited the learned pose drift across checkpoints and ran a controlled ablation on `box_1` and `book_stack_1` (`orbit_100`) turning off `camera_optimizer` alone, and then turning off **both** `camera_optimizer` and `use_appearance_embedding`.

#### Key Numbers & Visuals

| Object (`orbit_100`) | Variant | FG PSNR (dB) | SSIM ↑ | LPIPS ↓ | Mean Brightness Diff |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `box_1` | `nerfacto` (`SO3xR3` + app emb, baseline) | 14.41 | 0.5186 | 0.1541 | +9.40 |
| `box_1` | `nerfacto` (`cam_opt=off`, app emb ON) | 15.15 (+0.74) | 0.5397 | 0.1380 | +18.99 |
| `box_1` | `nerfacto` (`cam_opt=off`, **`no_app`**) | **18.74 (+4.33)** | **0.6235** | **0.1043** | **+4.26** |
| `box_1` | `splatfacto` (baseline) | **23.76** | **0.6778** | **0.0763** | **-0.32** |
| `book_stack_1` | `nerfacto` (`SO3xR3` + app emb, baseline) | 11.69 | 0.5548 | 0.2224 | -13.83 |
| `book_stack_1` | `nerfacto` (`cam_opt=off`, app emb ON) | 12.82 (+1.13) | 0.6062 | 0.1830 | -14.35 |
| `book_stack_1` | `nerfacto` (`cam_opt=off`, **`no_app`**) | **19.08 (+7.39)** | **0.7756** | **0.0787** | **-4.30** |
| `book_stack_1` | `splatfacto` (baseline) | **22.12** | **0.8187** | **0.0589** | **-4.98** |

- Learned `SO3xR3` pose drift was actually small (`0.45°–0.83°` mean rotation, `0.025°–0.217°` global shift, and `≤ 0.17 dB` gain from 2D shift alignment).
- Visually, disabling `use_appearance_embedding` turned the muddy, unreadable `"Oxford"` spine in `fig_camera_opt_ablation_book_stack_1_f00.png` into crisp, legible typography (`20.43 dB` on frame 0 in `edge_overlay_book_stack_1_orbit_100_nerfacto_cam_opt_off_no_app.png`).

#### Why This Happened (Simple Explanation)
`nerfacto` turns on **per-image appearance embeddings** by default to handle outdoor photos taken under changing sunlight/exposure. During training, each training photo gets its own small latent vector to explain color/brightness tweaks. However, your capture already had **locked manual exposure and fixed indoor lighting**, and **holdout test cameras do not have trained appearance embeddings**—so at test time, Nerfstudio falls back to a generic/zero embedding that mismatches the trained brightness and washes out textures.

#### Takeaway for the IEEE Report
`splatfacto` **still beats even the fixed `nerfacto`** across all 10 aligned dense 80-view runs (`+1.80 to +6.85 dB`, `+3.66 dB` pooled mean). Across the full 14-run aligned sweep ([`nerfacto_no_app_all.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/nerfacto_no_app_all.csv)), `orbit_100` reaches `18.61 dB` (`box_1`) and `20.02 dB` (`book_stack_1`), proving that **+2.89 to +8.33 dB** of baseline `nerfacto`'s dense-view deficit came from Nerfstudio's default `use_appearance_embedding=True` + `SO3xR3`. You **must not** claim a ~10 dB intrinsic advantage over NeRF on dense views.

---

### 2. Critical Discovery #2 — Why `shoe_1` Collapsed on `orbit`/`spiral` (~10.5 dB) but Succeeded on `blur` (~23 dB)

*Sources:* [`efficiency_profile_all.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/efficiency_profile_all.csv), [`shoe_1_metadata.yaml`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/configs/shoe_1_metadata.yaml), [`fig_head_to_head_shoe_1_f00.png`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/fig_head_to_head_shoe_1_f00.png), [`fig_head_to_head_shoe_1_f10.png`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/fig_head_to_head_shoe_1_f10.png), [`edge_overlay_shoe_1_orbit_100_nerfacto.png`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/edge_overlay_shoe_1_orbit_100_nerfacto.png), [`fig_sparsity_strip_shoe_1_splatfacto.png`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/fig_sparsity_strip_shoe_1_splatfacto.png)

#### In Plain English (What Was Tested)
Looking across the 36 runs in `efficiency_profile_all.csv`, `shoe_1` behaved strangely: `splatfacto` scored **`10.47–10.71 dB`** across `orbit_100`, `spiral_100`, `orbit_050`, and `orbit_025` (barely changing even when dropping from 80 to 20 views!), yet suddenly jumped to **`23.14 dB` (SSIM `0.8276`)** on `blur_moderate_100` and **`22.83 dB` (SSIM `0.8207`)** on `blur_heavy_100`.

#### Key Numbers & Visuals
- **Quantitative split:**
  - `orbit_100 / spiral_100 / orbit_050 / orbit_025` (`splatfacto`): `10.49 / 10.47 / 10.50 / 10.71 dB` (SSIM `0.56–0.58`)
  - `blur_moderate_100 / blur_heavy_100` (`splatfacto`): **`23.14 / 22.83 dB`** (SSIM `0.828 / 0.821`)
- **Visual & forensic proof (Corrected via Static-Desk SIFT Homography):**
  - In `fig_head_to_head_shoe_1_f00.png` and `edge_overlay_shoe_1_orbit_100_nerfacto.png`, `splatfacto` reconstructed the shoelaces and suede **crisply**, but the entire rendered shoe is **rigidly shifted/rotated by ~40–60 pixels** relative to the holdout Ground Truth mask.
  - **Static-desk homography proof ([`scripts/measure_shoe_physical_rotation.py`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/scripts/measure_shoe_physical_rotation.py)):** Matching SIFT keypoints strictly on the stationary wooden desk background (`636–1,422` inliers on top-ranked `orbit`/`spiral` pairs [`179–1,422` across all 8 matched pairs], `0.67–1.54 px` RMSE) locks the wooden plank seams and desk markings pixel-for-pixel across takes (`fig_shoe_1_physical_rotation_proof.png`), proving the shoe **physically rotated** on the desk between early `orbit`/`spiral` (`C003` 17:42, `C004` 17:47; oblique mask IoU `0.520–0.631`) and late `holdout`/`blur_heavy`/`blur_moderate` (`C005` 17:51, `C006` 17:55, `C007` 17:57; aligned mask IoU `0.853–0.913`, yaw `−1.9°` to `+0.3°`). This directly matches the `−18.5°` 3D table-plane yaw / `0.9 cm` offset measured in `points3D.bin`.

#### Why This Happened (Simple Explanation)
Because COLMAP ran on **unmasked** full-room frames, it locked accurately onto the rich, stationary wooden desk graffiti and room background (`100%` registration, `1.00–1.01 px` mean reprojection error). When the shoe physically rotated `~18.5°` on the desk between `spiral` and `holdout`, models trained on `(orbit, spiral)` reconstructed the sneaker in its early desk orientation, whereas evaluation rendered from `holdout` poses expecting the late orientation — collapsing foreground-masked PSNR to `~10.5 dB` despite crisp geometry.

#### Takeaway for the IEEE Report
**Do not** average `shoe_1`'s `orbit`/`spiral` scores with `box_1` and `book_stack_1`—doing so corrupts cross-object mean curves. Exclude `shoe_1` `orbit`/`spiral` from pooled accuracy averages and highlight it as a high-value **physical-motion / unmasked-SfM forensic case study**: `100%` registration and `~1.0 px` reprojection error on static backgrounds do *not* detect subtle physical object rotation (`~18.5°`) between takes. Meanwhile, `shoe_1` `blur_moderate`/`blur_heavy` (which share the late orientation with `holdout`) and all `shoe_1` FPS/VRAM efficiency numbers remain valid.

---

### 3. Point 1 — Joint COLMAP vs. Train-Only COLMAP (Leakage Check)

*Sources:* [`sfm_leakage_audit.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/sfm_leakage_audit.csv), [`train_only_colmap_ablation.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/train_only_colmap_ablation.csv)

#### In Plain English (What Was Tested)
The professor warned that running one joint COLMAP reconstruction on all 362 frames (training + holdout) lets holdout test photos help refine camera poses and triangulate 3D seed points—potentially giving `splatfacto` an unfair boost. We audited how many 3D points in `sparse_pc.ply` relied on holdout images, and then built a **strictly train-only COLMAP map** (80 `orbit_` images only, 0% holdout) for `box_1`, localized the holdout test cameras onto that frozen map without touching its poses or points, and re-trained both models.

#### Key Numbers
- **Point-cloud provenance (`sfm_leakage_audit.csv`):** Across all 3 objects, **`35.8%–42.2%`** of `sparse_pc.ply` points are observed by ≥1 holdout camera, and **`57.5%–59.4%`** have `<2` observations in `orbit_` alone (existing only thanks to other takes/holdout).
- **Controlled ablation (`box_1 orbit_100`):**
  - **Pose discrepancy:** Only **`0.1598°`** mean rotation difference and **`0.0029`** normalized translation RMSE between Train-Only and Joint `orbit_` poses.
  - **Initial 3D points:** Dropped `43.1%` (`68,896 → 39,234`).
  - **`nerfacto`:** `14.41 → 13.97 dB` (**`-0.44 dB`**); LPIPS `0.1541 → 0.1544` (virtually unaffected).
  - **`splatfacto`:** `23.76 → 22.06 dB` (**`-1.70 dB`**); SSIM `0.6778 → 0.6492`; LPIPS `0.0763 → 0.0889`; final Gaussians jumped **`+34%`** (`124.3k → 166.8k`).

#### Why This Happened (Simple Explanation)
Pose leakage is negligible because 80 orbit images already constrain camera poses tightly. However, `splatfacto` directly spawns its initial 3D Gaussians from COLMAP's sparse point cloud (`sparse_pc.ply`), whereas `nerfacto` starts from a random neural hashgrid. Removing 43% of seed points forces `splatfacto` to work harder via densification (`+34%` more Gaussians) and costs `1.70 dB` in quality.

#### Takeaway for the IEEE Report
The professor's critique is quantitatively confirmed: Joint SfM gives `splatfacto` a real **`~1.7 dB` initialization bonus**. However, `splatfacto` under strict Train-Only SfM (`22.06 dB`) still outperforms both fixed `nerfacto` (`18.74 dB`, `+3.32 dB`) and baseline `nerfacto` (`13.97 dB`, `+8.09 dB`), so the scientific ranking holds.

---

### 4. Point 2 — Trajectory (Orbit vs. Spiral) & Motion Blur (Observations vs. Confounders)

*Sources:* [`box_1_trajectory_sfm_diagnostics.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/box_1_trajectory_sfm_diagnostics.csv), [`book_stack_1_trajectory_sfm_diagnostics.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/book_stack_1_trajectory_sfm_diagnostics.csv), [`shoe_1_trajectory_sfm_diagnostics.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/shoe_1_trajectory_sfm_diagnostics.csv), [`efficiency_profile_all.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/efficiency_profile_all.csv)

#### In Plain English (What Was Tested)
Earlier, `blur_moderate` matched or slightly beat `orbit_clean` in PSNR, and we hypothesized this was simply because a faster, smoother walk reduced hand micro-shake. To test that rigorously, we measured camera geometry, test-view angular proximity, walking step smoothness (`step_cv`), angular jitter (`ray_jitter`), and COLMAP quality across all takes.

#### Key Numbers (Aligned Objects, `splatfacto`)
1. **Empirical Observations (What Directly Measured Data Shows):**
   - **Orbit vs. Spiral:** Nearly tied (`box_1`: `23.76` vs. `22.79 dB`; `book_stack_1`: `22.12` vs. `22.27 dB`).
   - **PSNR looks flat under blur, but perceptual sharpness (`LPIPS`) and SfM quality drop EVERY time:**
     - **FG PSNR:** `box_1`: `23.76 → 23.50 → 23.73 dB`; `book_stack_1`: `22.12 → 22.41 → 22.29 dB`; `shoe_1` (blur pair): `23.14 → 22.83 dB`.
     - **LPIPS ↓ (worsens monotonically on ALL 3 objects):**
       - `box_1`: `0.0763 → 0.0923 → 0.1168` (**+53% worse**)
       - `book_stack_1`: `0.0589 → 0.0769 → 0.0801` (**+36% worse**)
       - `shoe_1` (blur pair): `0.1042 → 0.1144`
     - **COLMAP observations/image (drops monotonically on ALL 3 objects):** `box_1`: `1,401 → 862 → 572` (and `blur_heavy` dropped 3 frames to `96.2%` registration); `book_stack_1`: `2,777 → 2,225 → 1,935`; `shoe_1`: `2,518 → 2,340 → 1,879`. Reprojection error also worsened by `+0.11` to `+0.14 px` on every object.
     - **Gaussian count drops under blur** (`box_1`: `124k → 113k → 94k`), reflecting loss of fine high-frequency detail.
2. **Confounders Uncovered by Geometric Diagnostics (Hypotheses):**
   - **Test-view proximity confounder on `box_1`:** `orbit` cameras happened to sit **nearly 2× farther in viewing angle** from the holdout test views (`14.61°` mean, `21.97°` p90) than `spiral` (`7.53°`), `blur_moderate` (`7.67°`), and `blur_heavy` (`7.40°`), because `orbit`'s discrete rings straddled the `~31.5°` holdout band ([`fig_box_1_polar_coverage.png`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/fig_box_1_polar_coverage.png)).
   - **Walking smoothness (`step_cv`) nuance:** `blur_moderate` *was* smoother than `orbit` on `box_1` (`0.487` vs. `0.711`) and `shoe_1` (`0.545` vs. `0.746`), **but NOT on `book_stack_1`** (`0.427` vs. `0.415`; nearly identical `ray_jitter` `0.1158` vs. `0.1141`).

#### Why This Happened (Simple Explanation)
PSNR measures average squared pixel error (MSE), which barely penalizes slight texture softening—so a camera trajectory that passes closer to the test viewpoints (`box_1` blur) or shoots at lower sensor noise (**ISO 64** for blur vs. **ISO 100** for clean) can tie in PSNR even though fine weave/text details are visibly smeared (`LPIPS` +36%–53% worse, SIFT keypoints down 30%–59%). Furthermore, because `book_stack_1` showed identical walking cadence smoothness between `orbit` and `blur_moderate`, the earlier "smooth walk vs. jittery slow walk" claim cannot be presented as the sole cause—it must be framed as one hypothesis alongside viewpoint proximity and ISO/low-pass smoothing.

#### Takeaway for the IEEE Report
Strictly separate **Observations** (PSNR stays flat ~22–23.7 dB, **but LPIPS and COLMAP feature density degrade monotonically under blur**) from **Confounders/Hypotheses** (test-view proximity, walking cadence `step_cv`, ISO 64 vs. 100, and MSE tolerance for blur).

---

### 5. Point 3 — Computational Efficiency, VRAM, Wall-Clock Anomaly & 10k vs. 30k Check

*Sources:* [`config_audit.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/config_audit.csv), [`efficiency_profile_all.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/efficiency_profile_all.csv), [`clean_train_benchmark.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/clean_train_benchmark.csv), [`convergence_10k_vs_30k.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/convergence_10k_vs_30k.csv)

#### In Plain English (What Was Tested)
We audited all 36 saved configs to verify iteration counts (`10,000`), profiled every checkpoint with proper GPU warmup for true FPS and evaluation VRAM, ran a clean uninterrupted training benchmark with `nvidia-smi` polling (`box_1 orbit_100`) to capture peak training VRAM and explain the `~1,117 s` wall-clock outlier, and ran a `30,000`-iteration convergence sanity check on `box_1 orbit_100`.

#### Key Numbers
- **Iteration audit & 30k sanity check:**
  - All 36 baseline runs trained for **`10,000` iterations** (not 30k as `PROJECT_STATUS_SUMMARY.txt` originally wrote).
  - Running **`30,000` iterations** on `box_1 orbit_100` took `43.3 min` (`2,598 s`) for `splatfacto` with **no quality gain** (`23.76 → 23.21 dB` FG PSNR, `0.6778 → 0.6753` SSIM, `124.3k → 124.0k` Gaussians, slightly better LPIPS `0.0763 → 0.0708`) and `32.1 min` (`1,925 s`) for default `nerfacto` (`14.41 → 12.99 dB`). Thus, 10k iterations already saturates `splatfacto` and preserves rankings (note: 30k `nerfacto` was not tested with `no_app`).
- **True Inference Speed (warmed, CUDA-synced, stratified by resolution):**
  - `1080×1920` (`box_1`, `book_stack_1`): `splatfacto` **`113.5–142.7 FPS`** (`7.0–8.8 ms/frame`) vs. `nerfacto` **`0.19 FPS`** (`~5,170 ms/frame`) → **~600×–750× faster**.
  - `1080×607` (`shoe_1`): `splatfacto` **`225.7–261.9 FPS`** vs. `nerfacto` **`0.63–0.64 FPS`** → **~360×–410× faster**.
  - *(Why old `results.csv` said `~10.5 FPS`: [`eval_masked_metrics.py`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/scripts/eval_masked_metrics.py#L70-L80) lacked warmup frames, mixing cold-start compilation latency into the 27-frame average.)*
- **Memory & Model Footprint:**
  - **Peak Training VRAM (`box_1`, `1080×1920`):** `splatfacto` **`2.20 GB`** vs. `nerfacto` **`5.32 GB`** (**2.4× lower**).
  - **Peak Eval VRAM:** `749–822 MB` vs. `1,860 MB` (`1080×1920`); `271–287 MB` vs. `1,500 MB` (`1080×607`) — **2.3×–5.4× lower**.
  - **Checkpoint Size:** `nerfacto` is fixed at `167.8 MB` (`16.31M` params); `splatfacto` is `59–121 MB` on dense views, growing to `197.2 MB` (`278k` Gaussians) on sparse `box_1 orbit_025`.
- **Wall-Clock Anomaly Solved:**
  - In `clean_train_benchmark.csv`, the fresh `box_1 orbit_100 splatfacto` run took **`1,162.2 s` (19.4 min)** at only **`16.7%` mean GPU utilization** (matching the `1,117.4 s` and `1,138.5 s` `orbit_100` anomalies in `results.csv`), whereas **every subsequent `1080×1920` `splatfacto` run** (including Cell 7's `train_only` `box_1 orbit_100`!) took **`525.7–596.3 s` (~9 min)** — faster than `nerfacto` (`613–702 s`, `44.1%` GPU util).

#### Why This Happened (Simple Explanation)
With `--pipeline.datamanager.images-on-gpu False`, the **very first** `splatfacto` run in a fresh Colab session pays a ~550–600 s CPU/disk cold-start penalty (`gsplat` CUDA JIT compilation + decoding/caching full-image PNGs on CPU), leaving the GPU mostly idle (`16.7%` util). Once cached/compiled, steady-state `splatfacto` trains faster than `nerfacto` (`~9 min` vs. `~10.7 min` at `1080×1920`).

#### Takeaway for the IEEE Report
Report **10,000 iterations** transparently, always stratify FPS/VRAM/time by resolution (`1080×1920` vs. `1080×607`), report **both** steady-state (`~9 min`) and cold-start (`~19 min`) training time for `splatfacto`, and highlight the verified **360×–750× real-time FPS advantage** and **2.4× lower training VRAM**.

---

### 6. Point 4 — View Sparsity (`100% → 50% → 25%`) & Critical Viewpoint Loss

*Sources:* [`view_sparsity_coverage_summary.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/view_sparsity_coverage_summary.csv), [`view_sparsity_gap_correlations.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/view_sparsity_gap_correlations.csv), [`view_sparsity_per_frame_gaps.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/view_sparsity_per_frame_gaps.csv), [`fig_sparsity_strip_box_1_splatfacto.png`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/fig_sparsity_strip_box_1_splatfacto.png), [`fig_sparsity_strip_book_stack_1_splatfacto.png`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/fig_sparsity_strip_book_stack_1_splatfacto.png)

#### In Plain English (What Was Tested)
We measured how quality degrades as training views drop from **80 (100%) → 40 (50%) → 20 (25%)** via Farthest Point Sampling (FPS), checked whether FPS accidentally starved high-elevation rings, and tested whether larger nearest-view angular gaps predict per-frame PSNR drops. *(The `10%` / 8-view split was explicitly omitted and never trained.)*

#### Key Numbers & Visuals (Aligned Objects: `splatfacto` vs. Fixed `nerfacto no_app`)
- **Fixed `nerfacto (cam_opt=off, no_app)` volumetric cliff (`<=40` views):**
  - **`box_1`:** `18.61 → 11.04 (-7.57 dB) → 11.75 dB (-6.86 dB)`; SSIM `0.6218 → 0.4448 → 0.4382`; LPIPS `0.1059 → 0.1689 → 0.1546` ([`fig_sparsity_strip_box_1_nerfacto.png`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/fig_sparsity_strip_box_1_nerfacto.png)).
  - **`book_stack_1`:** `20.02 → 10.82 (-9.20 dB) → 10.25 dB (-9.77 dB)`; SSIM `0.7898 → 0.5351 → 0.5216`; LPIPS `0.0669 → 0.2165 → 0.2183` ([`fig_sparsity_strip_book_stack_1_nerfacto_f10.png`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/fig_sparsity_strip_book_stack_1_nerfacto_f10.png)).
  - Without dense ray supervision, hashgrid MLP opacity bleeds into semi-transparent multi-view "billboard" ghosting already at `40` views. Gap Spearman ρ = `0.4841` (`box_1`), `0.1958` (`book_stack_1`).
- **`splatfacto` material-dependent drop (much higher sparse stability):**
  - **`box_1` (coarse woven burlap):** `23.76 → 21.63 (-2.13 dB) → 18.86 dB (-2.77 dB, total -4.90 dB)`; LPIPS `0.0763 → 0.0913 → 0.1149`. Gaussians **exploded by +124%** (`124.3k → 165.6k → 278.1k`), creating visible **needle-like shiny floater splats** at 20 views (`fig_sparsity_strip_box_1_splatfacto.png`).
  - **`book_stack_1` (planar book spines):** `22.12 → 21.53 (-0.59 dB) → 20.21 dB (-1.32 dB, total -1.91 dB)`; LPIPS `0.0589 → 0.0644 → 0.0734`. Gaussians increased modestly (`95.0k → 111.0k → 111.9k`), and `"Oxford"` spine text stayed legible at 20 views (`fig_sparsity_strip_book_stack_1_splatfacto.png`).
- **Elevation-ring bias & angular-gap correlation:**
  - On `box_1`, 3D Euclidean FPS starved the high-elevation (`>55°`) ring (`25.0% → 17.5% → 15.0%`, leaving only 3 top views at 25%), whereas `book_stack_1` (`16.2% → 20.0%`) stayed balanced.
  - On **`book_stack_1`**, per-frame angular gap expansion strongly correlated with PSNR drop (**Spearman ρ = 0.600, Pearson r = 0.560**).
  - On **`box_1`**, 1-NN angular gap correlation was near zero (**ρ = 0.018, r = 0.152**) because 13/27 test views still had a single close neighbor (`Δgap = 0°`), yet those views still lost `3.8–8.6 dB`!

#### Why This Happened (Simple Explanation)
1. **Why 3DGS Gaussians explode on sparse `box_1`:** With only 20 views of a fine woven texture, `splatfacto` can memorize each training photo by stretching thin, view-dependent "needle" Gaussians in mid-air rather than reconstructing a true solid surface. From any unseen test angle, those needles look like shimmering floaters. Planar book covers are geometrically simpler, so fewer views still constrain the planes.
2. **Why `box_1` didn't correlate with 1-NN gap:** Having *one* nearby training view is not enough to triangulate 3D geometry—you need **multi-view overlap (2nd and 3rd neighbors)** plus global floater suppression.

#### Takeaway for the IEEE Report
State explicitly that **10% (8 views) was not executed**. Recommend **40 views (50%)** as the practical casual-capture minimum for textured objects, and explain the **Gaussian-bloat floater failure mode** at 20 views alongside the contrast between 1-NN gap correlation on planar scenes vs. multi-view overlap loss on fine textures.

---

### 7. Point 5 — `book_stack_2` Failure Verification (Hypothesis Refuted & True Root Cause)

*Source:* [`book_stack_2_ablation.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/book_stack_2_ablation.csv)

#### In Plain English (What Was Tested)
Previously, `book_stack_2` (shot across 2 sessions, 5 days apart: warm evening lamps vs. cool afternoon daylight) registered only `2/362 (0.6%)` frames. We previously guessed our top-35 match pruning deleted all cross-session edges. We tested 3 controlled COLMAP variants on `book_stack_2` (with no NeRF/3DGS training) to isolate the exact cause.

#### Key Numbers

| Variant | Verified Intra Edges | Verified Cross-Session Edges | Registered Images | Breakdown |
| :--- | :---: | :---: | :---: | :--- |
| `v1_baseline_top35` (strict mapper: 16°, 30 inliers) | 4,626 | **3,651** | **362 / 362 (100.0%)** | All 5 conditions |
| `v2_balanced_graph` (strict mapper: 16°, 30 inliers) | 6,106 | 3,386 | **2 / 362 (0.55%)** | 1 `spiral` + 1 `holdout` |
| `v3_balanced_relaxed` (relaxed mapper: 8°, 15 inliers) | 6,084 | 3,392 | **362 / 362 (100.0%)** | All 5 conditions |

#### Why This Happened (Simple Explanation)
Our earlier guess ("top-35 pruning left zero cross-session edges") was **wrong**: `v1_baseline_top35` actually kept **3,651 verified cross-session edges** and succeeded 100%, while `v2_balanced_graph` (with strict mapper rules) **reproduced the exact `2/362 (0.55%)` collapse** despite having 9,492 verified edges!  
The true cause is **COLMAP's brittle initial 2-view seed selection** when `--Mapper.multiple_models 0` is combined with strict geometric thresholds (`init_min_tri_angle=16°`, `abs_pose_min_num_inliers=30`). Changing the match graph caused COLMAP to pick an unstable initial 2-image seed (`1 spiral + 1 holdout`) that couldn't recruit a 3rd frame under strict thresholds—and because `multiple_models=0` forbids starting a second component, COLMAP aborted immediately at 2 frames. Relaxing those mapper thresholds (`8°`, `15` inliers) in `v3` solved it completely (**362/362, 100%**).

#### Takeaway for the IEEE Report
Report this honestly as an **empirical refutation of the initial pruning hypothesis**: cross-session SIFT edges existed, and the real culprit was **incremental SfM seed fragility under single-model + strict mapper thresholds**, verified via `v2 → v3` (`0.55% → 100.0%`).

---

## Figure & Data Hygiene Status & Final Synced IEEE Bundle

All final tables, figures, and scripts in [`professor_feedback/ieee_bundle/`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle) and [`professor_feedback/ieee_figures_and_tables/`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_figures_and_tables) (46 MD5-identical files + [`ieee_figures_and_tables.zip`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_figures_and_tables.zip)) have been built and verified via [`build_final_ieee_assets.py`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/scripts/build_final_ieee_assets.py):

1. **[x] Reconciled full 14-run `nerfacto (cam_opt=off, no_app)` results:** [`nerfacto_no_app_all.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/nerfacto_no_app_all.csv) (raw backup saved to `nerfacto_no_app_all_raw_backup.csv`) merged from `nerfacto_no_app_box_1.csv`, `book_stack_1`, and `nerfacto_no_app_shoe_1.csv`, verified 100% against all 14 JSONs in `per_frame_metrics_no_app/`.
2. **[x] Final Master IEEE Tables Generated (`table_1..5_*.csv` + [`IEEE_FINAL_TABLES_SUMMARY.md`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/IEEE_FINAL_TABLES_SUMMARY.md)):**
   - [`table_1_master_benchmark.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/table_1_master_benchmark.csv) (all 18 conditions comparing `nerfacto default`, `nerfacto no_app`, and `splatfacto`, plus pooled aligned means).
   - [`table_2_trajectory_and_blur.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/table_2_trajectory_and_blur.csv) & new [`fig_trajectory_blur_comparison.png`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/fig_trajectory_blur_comparison.png).
   - [`table_3_view_sparsity.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/table_3_view_sparsity.csv), updated [`view_sparsity_gap_correlations.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/view_sparsity_gap_correlations.csv), and updated full-3-curve [`fig_view_sparsity_curves.png`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/fig_view_sparsity_curves.png) + [`analyze_view_sparsity.py`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/scripts/analyze_view_sparsity.py).
   - [`table_4_efficiency_and_hardware.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/table_4_efficiency_and_hardware.csv) & updated [`fig_efficiency_pareto.png`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/fig_efficiency_pareto.png).
   - [`table_5_ablations_and_sfm.csv`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/table_5_ablations_and_sfm.csv).
3. **[x] Updated Qualitative Head-to-Head & Sparsity Panels (`300 DPI`):**
   - Updated all 6 aligned `fig_head_to_head_{box_1,book_stack_1}_f{00,10,20}.png` to use **`Nerfacto no_app`** renders alongside `Splatfacto` (`0.00` GT pixel MAD). *(Use `book_stack_1` `f10` or `f20` in the paper; `f00` has clipped mask at `y=1150`.)*
   - Added [`fig_shoe_1_blur_nerfacto_no_app_f10.png`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/fig_shoe_1_blur_nerfacto_no_app_f10.png) showing aligned `shoe_1` blur behavior.
   - Rebuilt `fig_sparsity_strip_{box_1,book_stack_1}_nerfacto.png` + uncropped [`fig_sparsity_strip_book_stack_1_nerfacto_f10.png`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/fig_sparsity_strip_book_stack_1_nerfacto_f10.png) with `no_app` renders, and upgraded crisp Arial + per-frame PSNR headers on all `splatfacto` sparsity strips.
4. **[x] Restored & Verified Prior Hygiene Fixes:** Backfilled `laplacian_median`/`laplacian_iqr` in all 3 `*_trajectory_sfm_diagnostics.csv`, repaired `90°` polar overlap in `fig_*_polar_coverage.png`, and retained [`fig_book_stack_2_multisession_lighting.png`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/professor_feedback/ieee_bundle/fig_book_stack_2_multisession_lighting.png).

---

## Appropriate Scientific Conclusion (Ready to Anchor the Report)

1. **3DGS (`splatfacto`) outperforms NeRF (`nerfacto`) in both fidelity and deployment efficiency for casual single-object smartphone capture — with a true dense-view quality margin of ~1.8–6.9 dB (not ~10 dB) and decisive sparse-view stability:**
   - At 10,000 iterations on NVIDIA L4, `splatfacto` achieves **22.88 dB** pooled aligned dense FG PSNR (`22.12–23.76 dB`), **0.753 SSIM**, **0.085 LPIPS**, **123.6 FPS** at `1080×1920` (**562× faster** than `nerfacto no_app`'s `0.22 FPS`), and **2.4×–5.4× lower peak training/eval VRAM**.
   - Default `nerfacto` (`14.08 dB` pooled dense) suffers from Nerfstudio's default `use_appearance_embedding=True` (plus `SO3xR3` pose opt). Disabling both lifts `nerfacto` by **+2.89 to +8.33 dB** (pooled dense mean **`19.22 dB`**, narrowing the gap to **`3.66 dB`**), yet `splatfacto` still wins all 10 aligned dense runs and avoids `nerfacto (no_app)`'s sharp volumetric collapse at `<=40` views (`19.31 → 10.93 dB` vs. `22.94 → 21.58 dB`).
2. **Casual capture tolerance ("How casual is too casual?") depends on object stationarity, multi-view overlap, and perceptual sharpness rather than orbit vs. spiral path:**
   - **Trajectory:** Discrete 3-ring `orbit` and continuous `spiral` perform within `<1 dB` on `splatfacto` (`0.3–2.4 dB` on `nerfacto no_app`) when viewing hemispheres match.
   - **Motion blur (`1/25 s`):** `splatfacto` stays geometrically coherent (`22.3–23.7 dB` PSNR), **but blur is not free**—it monotonically degrades COLMAP feature counts (`-30%` to `-59%`), reprojection error, and perceptual sharpness (**+36% to +53% worse LPIPS**), while heavy blur also drops `nerfacto (no_app)` PSNR by `0.6–3.4 dB`.
   - **View sparsity (`80 → 40 → 20` views; 8-view/10% split explicitly omitted):** **40 views** is a reliable practical minimum for `splatfacto` (`-0.59` to `-2.13 dB`), whereas `nerfacto (no_app)` already collapses at 40 views (`-7.57` to `-9.20 dB`). At **20 views**, `splatfacto` remains legible on planar surfaces (`book_stack_1`: `20.21 dB`) but suffers `-4.90 dB` loss and `+124%` floater-Gaussian bloat on fine woven textures (`box_1`).
3. **Photogrammetry & protocol pitfalls are critical engineering lessons:**
   - **Joint SfM trade-off:** Unifies coordinates (`0.16°` pose discrepancy) but gives `splatfacto` an asymmetric **`~1.7 dB` seed-point bonus** (`68.9k` vs. `39.2k` points).
   - **Unmasked SfM hides cross-take pose drift (`shoe_1`):** Static room features can yield `100%` registration and `<1 px` reprojection error even when two camera-take shells drift ~2–3 cm apart relative to the target object, collapsing cross-take PSNR to `~10.5 dB`.
   - **COLMAP seed fragility (`book_stack_2`):** Multi-session registration collapse (`0.55%`) stems from brittle initial 2-view seeding under `--Mapper.multiple_models 0` + strict geometric thresholds rather than missing cross-session matches; relaxing mapper thresholds restores `100%` (`362/362`) registration.

---

## Completion Status

1. **[x] `shoe_1` & `book_stack_2` forensics resolved.**
2. **[x] Targeted 14-run `nerfacto (cam_opt=off, use_appearance_embedding=False)` L4 rerun completed & reconciled.**
3. **[x] All final IEEE tables (`table_1..5_*.csv`), figures (`300 DPI`), and synced bundles (`ieee_bundle/` + `ieee_figures_and_tables/` + `.zip`) updated and visually verified.**
4. **[x] Completed:** All IEEE tables (`table_1..5_*.csv`), figures (`300 DPI`), Roadmap 2 L4 GPU ablations, interactive demo reels/assets, and [`CVD3_report.docx`](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/CVD3_report.docx) are updated, polished, and audit-verified.

---

## Roadmap 2 Verified GPU Addendum (Ingested from `roadmap2_results_bundle.zip`)

All GPU runs below executed at **10,000 iterations on NVIDIA L4 (`24 GB`)** via `notebooks/cv3d_roadmap2_experiments_and_demo.ipynb` and were ingested via `scripts/ingest_roadmap2_results.py` (`professor_feedback/roadmap2_summary.md`):

### 1. Priority #1 — Controlled `rejection_sample_mask=True` Ablation (`box_1`, `cam_opt=off, no_app`)

- **`box_1 orbit_050` (40v) — `full_scene_bg` (unmasked room training, eval-only mask, `521.86 s`):**
  - **FG-PSNR: `24.02 dB`** (**`+12.98 dB`** recovery over `11.04 dB` masked training!), Masked Full-Frame PSNR `30.62 dB`, SSIM `0.6637`, Full LPIPS `0.0879`, Tight-Bbox Cropped LPIPS `0.2749`, `0.22 FPS` (`fg_area_fraction = 0.2244`). Beats 40v `splatfacto` (`21.63 dB`) by `+2.39 dB`.
- **`box_1 orbit_100` (80v) — `full_scene_bg` (unmasked room training, eval-only mask, `498.46 s`):**
  - **FG-PSNR: `24.24 dB`** (**`+5.63 dB`** recovery over `18.61 dB` masked training!), Masked Full-Frame PSNR `30.83 dB`, SSIM `0.6715`, Full LPIPS `0.0865`, Tight-Bbox Cropped LPIPS `0.2735`, `0.22 FPS`. Slightly beats 80v `splatfacto` (`23.76 dB`) by `+0.48 dB`.
- **Diagnostic Figure:** `professor_feedback/ieee_bundle/fig_rejection_mask_ablation_box_1.png` renders the 2×3 side-by-side comparison (`Ground Truth (Unmasked)` vs. `Masked Train (rejection_sample_mask)` vs. `Unmasked Train (Eval-Only Mask)` on `box_1 orbit_050` holdouts `f00` & `f10`).

> **Important Engineering Audit Catch (`composited_black_bg` Excluded):**
> Raw unmasked inspection of `professor_feedback/renders_rejection_mask/box_1_orbit_050_no_app_composited_black_bg/frame_0000_pred_raw.png` revealed full background curtains, chair, and desk rather than a black-composited cutout (`19.26 dB` FG-PSNR, `512.56 s`). Root cause: `scripts/prepare_nomask_transforms.py` originally placed `images_fg_black_2/` as a sibling directory inside `joint_sfm/`, causing Nerfstudio's `NerfstudioDataParser` (`--downscale-factor 2`) to fall back to `joint_sfm/images_2/`. That run therefore reflects unmasked `images_2/` training with `--pipeline.model.background-color black`, NOT black-background cutout training, and is **strictly excluded** from `CVD3_report.docx` and `fig_rejection_mask_ablation_box_1.png`. `scripts/prepare_nomask_transforms.py` and `notebooks/cv3d_roadmap2_experiments_and_demo.ipynb` are now fixed to isolate composited runs inside `<comp_root>/images{,_2,_4}` with matching relative `"images/..."` frame paths.

### 2. Priority #2A — Calibrated Train-Only COLMAP Control (`train_only_colmap_no_app.csv`)

- **`box_1 orbit_100` (`nerfacto cam_opt=off, no_app`, masked training, `582.92 s`):**
  - **FG-PSNR: `16.50 dB`** (`−2.11 dB` below Joint-SfM `no_app` `18.61 dB`), SSIM `0.59`, Full LPIPS `0.1216`, Cropped LPIPS `0.4031`, `0.21 FPS`. Confirms Joint-SfM confers a ~`1.7–2.1 dB` dense-seed prior advantage without confounding appearance-embedding drift.

### 3. Priority #2B — Tight-Bbox (`±10 px`) Cropped AlexNet LPIPS Backfill (`cropped_lpips_all.csv`)

- Across all **14 `nerfacto (off, no_app)`** runs (`6` holdout views each, BG fraction `0.7101–0.7716`), cropping to the `±10 px` foreground bounding box amplifies AlexNet LPIPS by **`1.84×–3.32×`**:
  - `box_1` (`77.16%` BG): **`2.92×–3.32×`** (`orbit_100` `0.1029 → 0.3412`; blur progression preserved: `0.3412 → 0.3462 → 0.4090`).
  - `book_stack_1` (`71.01%` BG): **`2.25×–2.32×`** (`orbit_100` `0.0737 → 0.1658`; blur progression preserved: `0.1658 → 0.2017 → 0.2036`).
  - `shoe_1` blur (`72.21%` BG, `1080×607`): **`1.84×–1.85×`** (`0.1349 → 0.2496`, `0.1482 → 0.2725`).

### 4. Priority #3 — Interactive 360° Turntable Videos & 3DGS Assets

- **Demo Videos (`demo/videos/`):** Added `turntable_box_1_orbit_050_unmasked.{mp4,gif}` (`8.32 MB` / `7.67 MB`) and `turntable_box_1_orbit_100_unmasked.{mp4,gif}` (`7.14 MB` / `7.09 MB`).
- **3DGS Assets (`demo/assets/`):** Added `box_1_orbit_100_splatfacto.{splat,ply}` (`3.79 MB` / `29.40 MB`) and `book_stack_1_orbit_100_splatfacto.{splat,ply}` (`2.90 MB` / `22.47 MB`); duplicate raw `splat.ply` removed and filtered out by `scripts/ingest_roadmap2_results.py` and `scripts/generate_roadmap2_notebook.py`.
