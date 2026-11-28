# CV3D Research Improvement Plan — Addressing Professor Feedback (3-Day Sprint)

**Project:** From Photos to 3D: NeRF (`nerfacto`) and 3D Gaussian Splatting (`splatfacto`) in Practice  
**Target Deliverables (3 Days):** Verified Technical Improvements + 6–8 Page English IEEE Conference Paper + 15-Minute English Presentation  
**Verified Baseline State:**
- **Completed Models on Google Drive:** `box_1`, `shoe_1`, `book_stack_1` — 36 trained runs (`orbit_100`, `spiral_100`, `blur_moderate_100`, `blur_heavy_100`, `orbit_050`, `orbit_025` × 2 methods) at **10,000 iterations**, `--downscale-factor 2`, with checkpoints and `joint_sfm/` stored in `MyDrive/CV3D_Final_Project/`.
- **Available Resources:** 3+ hours of Google Colab Pro L4 GPU compute; 3–4 team members working in parallel.

## Locked Execution Decisions (Confirmed)
- **View Sparsity Scope:** The 10% (`orbit_010`) split is permanently dropped from the project; view sparsity covers `100% (80) → 50% (40) → 25% (20)` views only.
- **Selected Approaches:** **Approach A (Recommended)** is locked for Points 1, 2, 3, 5, and 6, executed via a dedicated verification notebook (`notebooks/cv3d_professor_feedback_verification.ipynb`) without modifying `colab_pipeline_runner.ipynb`.
- **Iteration Budget Strategy:** Keep the complete 36-run matrix at **10,000 iterations** (a full 36-run 30,000-iteration rerun would require ~16–18 L4 GPU hours) and document 10,000 iterations transparently; optionally run a single paired 30k convergence sanity check (`box_1 orbit_100`) to verify whether model rankings hold.
- **Cross-Object Resolution Fairness:** `shoe_1` was captured at `2160×1214` (`1080×607` at 2× downscale) vs. `2160×3840` (`1080×1920`) for `box_1` and `book_stack_1`. Within-object comparisons across methods, trajectories, blur, and sparsity remain strictly fair because all conditions per object share the exact same resolution; computational efficiency metrics (FPS, VRAM, wall-clock time) are stratified per object/resolution rather than pooled across pixel counts.
- **Physical Dimensions Recorded:** `book_stack_1`: height `19 cm`, base book `24×16 cm`, smallest top book `15×8 cm`; `book_stack_2`: height `19 cm`, footprint `24×14 cm`.

---

> [!CAUTION]
> **Critical Discrepancies Discovered During Codebase Audit (Must Resolve Before Writing the IEEE Report)**
> 1. **10,000 vs. 30,000 Iterations Mismatch:** [PROJECT_STATUS_SUMMARY.txt](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/PROJECT_STATUS_SUMMARY.txt#L297) and the professor's feedback assume **30,000 iterations**, whereas the actual trained checkpoints in [colab_pipeline_runner.ipynb](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/colab_pipeline_runner.ipynb#L70) (`FULL_TRAIN_ITERS = 10000`, `step-000009999.ckpt`) ran for **10,000 iterations**. Never report 30,000 iterations for 10,000-iteration results. Document **10,000 iterations** transparently across all tables/text (and note how Nerfstudio's default `splatfacto` densification schedule interacts with a 10k-step budget vs. `nerfacto`'s LR schedule).
> 2. **Anomalous `wall_clock_sec` Estimate on `box_1`:** Cell 15 of [colab_pipeline_runner.ipynb](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/colab_pipeline_runner.ipynb#L662-L668) estimated training time from `ckpt.mtime - config.yml.mtime`, yielding `1117.4s` for `box_1 orbit_100 splatfacto` versus `525.7–596.3s` for all other `splatfacto` runs. This anomaly must be checked/re-timed rather than reported raw without explanation.
> 3. **Resolution Difference Across Objects:** [shoe_1_metadata.yaml](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/configs/shoe_1_metadata.yaml#L14) records `2160×1214` (landscape), whereas [box_1_metadata.yaml](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/configs/box_1_metadata.yaml#L14) and [book_stack_1_metadata.yaml](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/configs/book_stack_1_metadata.yaml#L14) record `2160×3840` (portrait). Training time, VRAM, and FPS scale directly with pixel count (`--downscale-factor 2` gives `1080×607` vs `1080×1920`), so resolution must be reported per object.
> 4. **Missing Metadata Fields:** [book_stack_1_metadata.yaml](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/configs/book_stack_1_metadata.yaml#L7) and [book_stack_2_metadata.yaml](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/configs/book_stack_2_metadata.yaml#L7) still have `object_dimensions_cm: [TBD, TBD, TBD]`. Measure or remove TBD placeholders before archiving.

---

## Executive Decision Matrix (Recommended Path Fits in ~1.5–2.2 Hours L4 GPU on Day 1)

| Professor Feedback Point | Approach A (Recommended) | Approach B (Lean Fallback) | Est. L4 GPU Time | Est. CPU / Human Time |
| :--- | :--- | :--- | :--- | :--- |
| **1. Evaluation Protocol (Joint COLMAP)** | Train-only COLMAP ablation on 1 object (`orbit_100`, 2 models) + frozen holdout localization + provenance audit | CPU-only sparse point provenance audit on existing `points3D.bin` + formal Limitations write-up | **A:** ~30–40 min<br>**B:** 0 min | **A:** ~1.5 hrs<br>**B:** ~45 min |
| **2. Trajectory & Motion Blur Analysis** | Full CPU geometric + COLMAP SfM diagnostics (`transforms.json` + `.bin` parsing) across all 3 objects + strict Observation vs. Hypothesis split | Lightweight `transforms.json`-only coverage & nearest-view distance + capture covariate table | **A:** 0 min<br>**B:** 0 min | **A:** ~2.5 hrs<br>**B:** ~1 hr |
| **3. Computational Efficiency & Visuals** | Eval-all-checkpoints VRAM/FPS/params profiling + 1 clean L4 training VRAM/time benchmark + 3-way GT/Nerfacto/Splatfacto visual grids w/ crops & error maps | Eval VRAM/FPS profiling + 500-iter VRAM probe + 3-way visual grids (no full re-timed run) | **A:** ~30 min<br>**B:** ~15 min | **A:** ~2 hrs<br>**B:** ~1.5 hrs |
| **4. View Sparsity (100/50/25/10% & Gaps)** | Run `orbit_010` (8 views) across 3 objects (or 1–2 objects) + full 4-point curves + angular-gap vs. per-view PSNR correlation | Explicitly omit 10% (document honestly) + 3-point curves (100/50/25%) + angular-gap vs. per-view PSNR correlation | **A:** ~50 min (3 obj) / ~18 min (1 obj)<br>**B:** ~5 min (per-frame eval) | **A:** ~1.5 hrs<br>**B:** ~1 hr |
| **5. `book_stack_2` Failure Verification** | 3-stage COLMAP ablation on `book_stack_2` (Baseline → Balanced Graph → Balanced + Relaxed Mapper + multi-model check) — **no model training** | Single-shot verification of balanced graph vs. COLMAP native exhaustive matcher — **no model training** | **A:** ~15 min<br>**B:** ~15 min | **A:** ~1 hr<br>**B:** ~30 min |
| **6. IEEE Report & 15-Min Slideshow** | 6-figure visual-first IEEE LaTeX paper (7–8 pages) + 15-slide visual deck w/ backup Q&A slides (4-track parallel team sprint) | 4-figure streamlined IEEE paper (6 pages) + 12-slide deck reusing paper figures directly | **A/B:** 0 min | **A:** Days 2–3 (parallel)<br>**B:** Days 2–3 |

**Total GPU Budget for All Recommended Approach A Items:** ~1.7–2.2 hours on Colab L4 (or **~1.2 hours** if choosing Approach B for Point 4) — well within your 3+ hour budget.

---

## Point 1: Clarifying the Evaluation Protocol (Joint COLMAP & Leakage Risk)

### Professor's Critique & Scientific Context
Running one joint COLMAP reconstruction across all 362 frames (including the 42 `holdout_` images) guarantees a unified 3D coordinate system and identical intrinsics across conditions, eliminating Sim(3) alignment noise. However, it introduces two methodological threats to validity:
1. **Pose Optimization Leakage:** Holdout cameras participate in global Bundle Adjustment (BA), subtly refining training poses and shared camera intrinsics.
2. **Initialization Leakage (Specific to 3DGS / `splatfacto`):** `splatfacto` initializes its Gaussian primitives directly from COLMAP's `sparse_pc.ply`. Points triangulated with the help of `holdout_` views seed Gaussians in regions that might otherwise be sparsely initialized from training views alone, potentially inflating `splatfacto`'s advantage over `nerfacto`.

---

### Approach A (Recommended): Controlled Train-Only COLMAP Ablation on 1 Representative Object + Provenance Audit

**Why this approach is strongest:**
Instead of merely speculating about leakage, you directly quantify its magnitude in dB (PSNR), SSIM, and LPIPS on one representative object (`box_1` or `book_stack_1`, `orbit_100`). Using **frozen-map localization** (`colmap image_registrator` on a separate copy or Sim(3) camera-center alignment) solves the core technical hurdle of evaluating held-out cameras without letting them touch the training poses or `sparse_pc.ply`.

**Detailed Execution Steps (~30–40 min L4 GPU):**
1. **CPU Provenance Audit on Existing Joint SfM (`scripts/audit_sfm_leakage.py` — 5 min):**
   - Parse `colmap/sparse/0/images.bin` and `points3D.bin` for `box_1`, `shoe_1`, and `book_stack_1`.
   - Classify every 3D point in `sparse_pc.ply` by its track observations:
     - `train_only_pts`: ≥ 2 observations from `orbit_` and 0 from `holdout_` (valid under train-only SfM).
     - `mixed_pts`: ≥ 2 observations from `orbit_` and ≥ 1 from `holdout_`.
     - `holdout_dependent_pts`: < 2 observations from `orbit_` (would **not exist** in `orbit_`-only `sparse_pc.ply`).
   - Record exact counts and percentages in a summary CSV.
2. **Build Strictly Train-Only COLMAP Reconstruction (`box_1` `orbit_100`, ~3 min on Colab L4):**
   - Copy ONLY the 80 `orbit_*.png` images of `box_1` into `/content/project/data/box_1_train_only/images/`.
   - Run COLMAP `feature_extractor`, GPU/exhaustive matcher, and `mapper` (`--Mapper.multiple_models 0`) strictly on those 80 images → `sparse_train_only/0/`.
   - Export `sparse_pc_train_only.ply` directly from `sparse_train_only/0/points3D.bin` (0% holdout contribution).
3. **Obtain Holdout Test Poses Without Contaminating the Train-Only Map (~2 min):**
   - Make a **copy** of `database.db` and `sparse_train_only/0/` into `localized_eval/`.
   - Extract features for the 42 `holdout_*.png` images using the **exact fixed camera intrinsics** from `sparse_train_only/0/cameras.bin` (`--ImageReader.existing_camera_id 1`), match `holdout_` against `orbit_` images, and run `colmap image_registrator` to solve PnP poses for `holdout_`.
   - **Important:** Construct `transforms_train_only_eval.json` by combining:
     - The **untouched** 80 training extrinsics from `sparse_train_only/0/images.bin`,
     - The localized 42 holdout extrinsics from `localized_eval/images.bin`,
     - The **untouched** `sparse_pc_train_only.ply` (strictly 0 holdout points),
     - The exact same `val_filenames` and `test_filenames` (27 test frames) as `transforms_orbit_views_100.json`.
   - *Cross-check:* Run Umeyama Sim(3) alignment between the 80 `orbit_` camera centers in `sparse_train_only` vs. `joint_sfm` and report mean rotation discrepancy (deg) and normalized translation RMSE.
4. **Train & Evaluate Paired Models (~20–25 min on L4):**
   - Train `nerfacto` and `splatfacto` for `10,000` iterations (`--downscale-factor 2`, identical CLI flags to Cell 12) on `transforms_train_only_eval.json`.
   - Evaluate both with [eval_masked_metrics.py](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/scripts/eval_masked_metrics.py) on the exact same 27 holdout test images.
5. **Synthesize Table & Limitations Paragraph:**
   - Report a compact ablation table: `Protocol (Joint vs. Train-Only) | Init 3D Points | Nerfacto FG PSNR / SSIM / LPIPS | Splatfacto FG PSNR / SSIM / LPIPS | Δ Gap`.
   - Explicitly explain in Section III (Methodology) and Section VI (Limitations) why Joint SfM was chosen for the full 36-run matrix and what exact sensitivity (Δ PSNR) this controlled test revealed.

---

### Approach B (Lean Fallback): Quantitative Sparse-Point Provenance Audit + Formal Threat-to-Validity Analysis

**Why choose this fallback:**
If GPU time needs to be reserved entirely for Points 3, 4, and 5, you can still give a rigorous, quantitative characterization of holdout involvement in **0 GPU minutes** rather than just writing vague prose.

**Detailed Execution Steps (~45 min CPU):**
1. Write and run `scripts/audit_sfm_leakage.py` on the downloaded `joint_sfm/colmap/sparse/0/` folders for all 3 objects (`box_1`, `shoe_1`, `book_stack_1`).
2. Compute and tabulate per object:
   - Total 3D points in `sparse_pc.ply`,
   - Fraction of 3D points observed by ≥ 1 `holdout_` image,
   - Fraction of 3D points that have < 2 observations in each single training condition (`orbit_`, `spiral_`, `blur_moderate_`, `blur_heavy_`) — i.e., points that exist in `sparse_pc.ply` **only** because of multi-condition / holdout triangulation,
   - Fraction of 3D points falling inside the foreground object mask (by projecting `points3D` into holdout masks) vs. background.
3. Add a dedicated subsection **Evaluation Protocol & Limitations of Joint SfM** in the IEEE paper explaining:
   - Why joint SfM was adopted (eliminating Sim(3) registration error across 4 trajectories + shared holdout test views),
   - Exact empirical numbers from Step 2 showing how much `sparse_pc.ply` is shared across conditions/holdout,
   - Explicit caveat that `splatfacto` receives richer geometric initialization than a single-take deployment in the wild, and recommending train-only SfM + PnP localization as future work.

---

## Point 2: Deeper Analysis of Camera Trajectory & Motion Blur (Observations vs. Hypotheses)

### Professor's Critique & Scientific Context
In [PROJECT_STATUS_SUMMARY.txt](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/PROJECT_STATUS_SUMMARY.txt#L259-L273), the counter-intuitive finding that `blur_moderate` matches or outperforms `orbit_clean` was attributed directly to "smooth stride vs. micro-shake." However, across conditions, **multiple variables changed simultaneously**:
- **Shutter & ISO:** `1/50 s @ ISO 100` (`orbit_clean`, `spiral_clean`) vs. `1/25 s @ ISO 64` (`blur_moderate`, `blur_heavy`).
- **Walking speed / video duration:** e.g., on `book_stack_1`, `orbit_clean` = `210.7s`, `spiral_clean` = `121.8s`, `blur_moderate` = `78.9s`, `blur_heavy` = `55.4s`.
- **Trajectory geometry:** 3 discrete rings vs. continuous helix, plus handheld human path variation across takes.

A rigorous researcher must (1) **measure** the actual geometric & SfM differences between takes (coverage, inter-camera spacing, proximity to holdout test views, reprojection error), and (2) **strictly separate** empirical measurements from explanatory hypotheses.

---

### Approach A (Recommended): Full Geometric Coverage, Test-Proximity & COLMAP Quality Diagnostics Across All 3 Objects

**Why this approach is strongest:**
Everything needed (`transforms.json`, `colmap/sparse/0/*.bin`, `data/manifests/*_audit.csv`) **already exists**. Running a single CPU Python script uncovers hidden confounders—especially **whether `blur_moderate` cameras happened to pass closer in angle/position to the `holdout` test views than `orbit_clean` did**, or whether `orbit_clean` had higher COLMAP reprojection error or uneven elevation spacing.

**Detailed Execution Steps (~2.5 hrs CPU scripting & figure generation, 0 GPU):**
1. **Create `scripts/analyze_trajectory_and_sfm.py`** taking `--sfm-dir` and `--manifests-dir` for `box_1`, `shoe_1`, and `book_stack_1`.
2. **Compute Object-Centric Spherical Coordinates:**
   - Estimate object center $\mathbf{o}$ as the least-squares closest intersection of camera optical axes (or median of foreground-projected COLMAP 3D points).
   - For every registered camera $i$ in each condition (`orbit_`, `spiral_`, `blur_moderate_`, `blur_heavy_`, `holdout_`), compute:
     - Camera-to-object distance $r_i = \|\mathbf{c}_i - \mathbf{o}\|_2$ (normalized by median holdout radius),
     - Azimuth $\phi_i \in [0^\circ, 360^\circ)$ and Elevation $\theta_i \in [0^\circ, 90^\circ]$ relative to the fitted table/orbit ground plane (PCA normal of camera centers).
3. **Compute Four Diagnostic Metric Families per Object × Condition:**
   - **A. Test-to-Train Viewpoint Proximity (Confounder Check):** For each of the 27 `test_filenames`, find the nearest training camera in condition $C$ by viewing-ray angle $\Delta\theta_{\min} = \min_{j \in C} \arccos(\hat{\mathbf{v}}_{\text{test}} \cdot \hat{\mathbf{v}}_j)$ and normalized Euclidean distance $d_{\min}$. Report mean, median, and 90th percentile.
   - **B. Camera Coverage & Spacing Uniformity:**
     - Azimuth max-gap ($\max \Delta\phi$) and elevation span/IQR (checking whether `orbit_clean` had 3 clustered rings with gaps while `spiral_clean` or `blur_moderate` covered intermediate elevations smoothly).
     - Consecutive-frame baseline step $\|\mathbf{c}_{t+1} - \mathbf{c}_t\|$ (mean, std, coefficient of variation `CV = std/mean` — high CV quantifies hesitant stop-and-go walking).
     - Trajectory angular jitter (second finite difference of viewing directions $\|\hat{\mathbf{v}}_{t+1} - 2\hat{\mathbf{v}}_t + \hat{\mathbf{v}}_{t-1}\|$).
   - **C. COLMAP Registration & Triangulation Quality (from `images.bin` & `points3D.bin`):**
     - Registration rate (`registered / 80`),
     - Mean triangulated 2D-to-3D observations per image,
     - Mean reprojection error (px) for 3D points observed by that condition,
     - Mean track length.
   - **D. Image Quality Covariates (from `data/manifests/*_audit.csv`):**
     - Median and IQR of Laplacian variance (sharpness), mean luminance, video duration, shutter, ISO.
4. **Generate Publication Figures:**
   - **Polar Azimuth–Elevation Coverage Plot** (1 row × 4 conditions for a representative object, overlaying holdout test views as red stars).
   - **Diagnostic Summary Table** combining covariates (Shutter, ISO, Duration, Median Laplacian) + geometry (Mean $\Delta\theta_{\min}$ to Test, Step CV, Elev. Coverage) + SfM (Reg. %, Reproj. Error px, Obs/Img) + Reconstruction (FG PSNR).
   - **Scatter Plot:** Per-frame Holdout FG PSNR vs. Nearest Training Angular Distance $\Delta\theta_{\min}$ (color-coded by condition).
5. **Restructure Report Discussion with Explicit Epistemic Separation:**
   - **Subsection "Empirical Observations":** Report only directly measured facts (PSNR/SSIM/LPIPS trends across all 3 objects, whether `blur_moderate ≥ orbit_clean` holds on `book_stack_1` only or also on `box_1`/`shoe_1`, plus exact covariate and geometric differences from Steps 3–4).
   - **Subsection "Confounding Factors & Explanatory Hypotheses":** Explicitly label each explanation as a *hypothesis* supported or constrained by the geometric metrics — e.g., (H1) test-to-train proximity differences, (H2) walking cadence smoothness / baseline spacing CV, (H3) ISO 64 lower sensor noise vs. ISO 100, (H4) mild directional blur acting as anti-aliasing/low-pass regularization for 3DGS — and state clearly that causal isolation requires a motorized turntable/robotic arm.

---

### Approach B (Lean Fallback): `transforms.json`-Only Coverage + Formal Covariate Table & Epistemic Rewrite

**Why choose this fallback:**
Saves ~1.5 hours by skipping binary COLMAP `.bin` parsing (reprojection error / track length) while still quantifying camera coverage, viewpoint spacing, and test-to-train proximity from `transforms.json` alone.

**Detailed Execution Steps (~1 hr CPU):**
1. Write a lightweight script (~80 lines) parsing only `transforms.json` and `data/manifests/*_audit.csv` for all 3 objects to compute:
   - Mean/max nearest-neighbor viewing angle $\Delta\theta_{\min}$ from test cameras to each training condition,
   - Elevation distribution and consecutive-frame baseline spacing CV,
   - Registration rate (already available from [audit_registration.py](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/scripts/audit_registration.py)) and median Laplacian variance.
2. Produce one clean **Capture Covariates & Geometric Summary Table** + one **Azimuth–Elevation Scatter Plot**.
3. Rewrite the discussion to strictly separate **Observed Results** vs. **Hypotheses & Confounders** (shutter, ISO, walking speed, trajectory path).

---

## Point 3: Computational Efficiency & Direct Visual Comparisons

### Professor's Critique & Scientific Context
PSNR and SSIM alone cannot evaluate practical deployment of NeRF vs. 3DGS. The professor asks for a transparent, apples-to-apples efficiency breakdown:
- Training time (`nerfacto` vs. `splatfacto`) — explicitly emphasizing that **equal iterations (10,000) ≠ equal wall-clock time**, and stating exact hardware/resolution/settings.
- Rendering FPS and **GPU memory** (currently missing from `results.csv`).
- Reconstruction quality under view sparsity.
- **Direct visual comparisons** of `Ground Truth | Nerfacto | Splatfacto` on the exact same holdout viewpoint (currently `eval_masked_metrics.py` only saves 2-column `GT | single_model` pairs).

---

### Approach A (Recommended): Full Checkpoint Efficiency Profiling + 1 Clean L4 Training Benchmark + 3-Way Visual Comparison Suite

**Why this approach is strongest:**
Directly resolves the missing **GPU memory** metric, fixes the `box_1 orbit_100 splatfacto` `1117.4s` timestamp anomaly, accurately reports the **10,000-iteration** budget, and produces publication-ready visual figures for both the IEEE paper and slides.

**Detailed Execution Steps (~30 min L4 GPU + ~2 hrs CPU formatting):**
1. **Audit Exact Training Configs Across All 36 Runs (~2 min):**
   - Inspect saved `config.yml` files on Drive for `box_1`, `shoe_1`, `book_stack_1` to confirm exact `max_num_iterations` (`10000`), `downscale_factor` (`2`), `images_on_gpu` (`False`), Nerfstudio version, PyTorch/CUDA version, and GPU model (`NVIDIA L4 24GB`).
   - Check TensorBoard logs (if saved) or existing `results.csv` to verify clean wall-clock training times and flag/exclude any Colab pause anomaly (like `box_1 orbit_100 splatfacto: 1117.4s`).
2. **Extend Evaluation & Profiling Script (`scripts/profile_and_render.py` — ~10–15 min L4 GPU):**
   - Iterate over all 36 saved checkpoints on Drive.
   - For each model:
     - Reset CUDA stats (`torch.cuda.reset_peak_memory_stats()`), run 3 warmup frames, then render all 27 test cameras.
     - Log: `render_fps`, `ms_per_frame`, `peak_eval_vram_mb` (`torch.cuda.max_memory_allocated() / 1e6` and `max_memory_reserved() / 1e6`), `checkpoint_size_mb`, `num_parameters` (for `nerfacto`) or `num_gaussians` (from `pipeline.model.num_points` for `splatfacto`), **AND save `per_frame_fg_psnr`** (needed for Point 4's angular-gap correlation).
     - Save raw rendered PNGs (masked + unmasked) for 4–6 fixed representative holdout viewpoints per object (`frame_indices` spanning low, mid, and high elevation).
3. **Controlled Training Peak VRAM & Clean Wall-Clock Benchmark (~15–18 min L4 GPU):**
   - Run ONE clean, uninterrupted paired training benchmark (`box_1`, `orbit_100`, `nerfacto` vs. `splatfacto`, `10,000` iters, L4 GPU, `--downscale-factor 2`, `--pipeline.datamanager.images-on-gpu False`).
   - Spawn a background `nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 2` logger to capture exact **Peak Training VRAM (MB)**, **Mean GPU Utilization (%)**, and **True Wall-Clock Training Time (s)** (verifying `splatfacto` vs. `nerfacto` speed without timestamp-diff noise).
   - *(Optional 5-min check)*: Also check peak training VRAM on `shoe_1` (`2160×1214` @ 2× downscale) for 500 iters so you can report resolution sensitivity cleanly.
4. **Build 3-Way Direct Visual Comparison Figures (`scripts/make_visual_comparisons.py` — CPU):**
   - For each object (`box_1`, `shoe_1`, `book_stack_1`), select 2–3 best illustrative holdout viewpoints showing fine geometry/texture (e.g., book spine text, burlap weave + metal latch, sneaker laces + suede seam).
   - Generate high-resolution (300 DPI) IEEE-ready comparison panels:
     - Columns: `Ground Truth | Nerfacto (10k) | Splatfacto (10k) | |GT−Nerf| Error | |GT−3DGS| Error` (or `GT | Nerfacto + 2.5× Crop | Splatfacto + 2.5× Crop`) with per-view FG PSNR / SSIM overlaid cleanly in corners.
5. **Compile Unified Efficiency Table & Pareto Plot:**
   - Table columns: `Object & Res. | Method | Iters | Train Time (min) | Peak Train VRAM (GB) | Peak Eval VRAM (GB) | Render FPS | Model Size (MB) | # Primitives/Params`.
   - Explicitly add a prominent methodological note explaining **why equal iteration counts (10,000) represent unequal compute budgets and convergence points** (ray-sampled MLP+hashgrid vs. full-image rasterized Gaussians whose default densification ends at 15k iters in Nerfstudio).

---

### Approach B (Lean Fallback): Checkpoint Eval Profiling + 500-Iter VRAM Probe + 3-Way Visual Grids

**Why choose this fallback:**
Cuts ~15 minutes of GPU time by avoiding a full 10k re-run while still capturing peak training VRAM, inference VRAM, FPS, model size, and 3-way visual comparisons.

**Detailed Execution Steps (~15 min L4 GPU):**
1. Run `scripts/profile_and_render.py` on existing checkpoints to gather `render_fps`, `peak_eval_vram_mb`, `num_gaussians`/`num_params`, `checkpoint_size_mb`, `per_frame_fg_psnr`, and saved renders for 3-way comparison panels.
2. Run a quick 500-iteration (or 2,000-iteration) `nvidia-smi` training VRAM probe for `nerfacto` and `splatfacto` on `box_1` `orbit_100` (~3 min total). Caveat clearly in the table footnote that `splatfacto` VRAM grows with Gaussian densification over training, so report both early training VRAM and final checkpoint eval VRAM + Gaussian count.
3. Use existing `results.csv` wall-clock times across all 3 objects, reporting median ± IQR and explicitly annotating the `box_1 orbit_100 splatfacto` `1117.4s` entry as a Colab runtime-throttling outlier.
4. Generate the exact same 3-way `GT | Nerfacto | Splatfacto` visual comparison grids with zoomed texture crops.

---

## Point 4: Completing View Sparsity Analysis (100% / 50% / 25% / 10% & Critical Viewpoint Loss)

### Professor's Critique & Scientific Context
Currently, [create_condition_splits.py](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/scripts/create_condition_splits.py) generates `100%` (80), `50%` (40), `25%` (20), and `10%` (8) nested splits via Farthest Point Sampling (FPS) over 3D camera centers, but Cell 12 only trained `100%`, `50%`, and `25%`. The professor requests:
1. Clear degradation plots across view counts.
2. Complete honesty regarding `10%` (either run it or explicitly declare it unexecuted — never imply it was done).
3. Geometric analysis of **whether subsampling drops critical viewpoints** (e.g., an elevation band or one side of the object) and how that impacts reconstruction.

---

### Approach A (Recommended): Run Extreme-Sparsity `orbit_010` (8 Views) + Full 4-Point Curves & Viewpoint-Gap Loss Analysis

**Why this approach is strongest:**
You have 3+ hours of L4 GPU left, and `transforms_orbit_views_010.json` **already exists** in `joint_sfm/`. Running `orbit_010` takes only ~8–9 min per model (~17 min per object, or ~50 min for all 3 objects) and turns your study into a complete 4-point extreme-sparsity benchmark (`80 → 40 → 20 → 8` views) that directly answers the project's headline publication question: *"How casual/sparse can a phone capture be before reconstruction fails?"*

**Detailed Execution Steps (~50 min L4 GPU for all 3 objects [or ~18 min for 1 object] + ~1.5 hrs CPU):**
1. **Execute `orbit_010` Runs on Colab L4:**
   - In Cell 12 of `colab_pipeline_runner.ipynb`, run ONLY `transforms_orbit_views_010.json` for `nerfacto` and `splatfacto` (10,000 iters, `--downscale-factor 2`) on `box_1`, `shoe_1`, and `book_stack_1` (6 runs total; if tighter on time, run on 1–2 objects and explicitly note which objects have 10%).
   - Evaluate with `profile_and_render.py` to get FG PSNR, SSIM, LPIPS, FPS, `per_frame_fg_psnr`, and saved renders for visual failure inspection.
2. **Plot Multi-Metric Degradation Curves (`scripts/plot_view_sparsity.py` — CPU):**
   - Create a 3-panel publication figure (FG PSNR, SSIM, LPIPS vs. Number of Training Views `[8, 20, 40, 80]`) showing both individual object curves (thin/faint lines) and cross-object mean ± std (bold lines) for `nerfacto` vs. `splatfacto`.
   - Annotate the "knee / cliff" point where quality collapses (e.g., drop from 40→20 vs 20→8 views) and quantify relative degradation (Δ PSNR per halving of views).
3. **Quantify Critical Viewpoint Loss (`scripts/analyze_view_sparsity.py` — CPU):**
   - Load `transforms_orbit_views_{100,050,025,010}.json` for all 3 objects.
   - Measure how FPS subsampling in 3D camera-center space changes geometric coverage of the 27 held-out test views:
     - **Angular Gap Distribution:** Nearest training camera viewing angle $\Delta\theta_{\min}(i)$ for each test view $i$ at 100%, 50%, 25%, 10% (report mean, median, and **worst-case max gap**).
     - **Elevation Ring Balance:** Count how many selected training views remain in Ring 1 (low, <25°), Ring 2 (mid, 25°–55°), and Ring 3 (high, >55°) at each sparsity ratio. *(Crucial insight: 3D Euclidean FPS favors the largest-radius ring—typically the lowest ring—and can disproportionately starve the high-elevation ring where cameras sit closer together.)*
     - **Gap-to-Error Correlation:** Correlate per-frame $\Delta\theta_{\min}(i)$ against per-frame FG PSNR drop ($\text{PSNR}_{100\%}(i) - \text{PSNR}_{25\%/10\%}(i)$) using Spearman's ρ and Pearson's r.
4. **Qualitative View-Sparsity Strip:**
   - Pick the single holdout view with the largest angular gap increase (e.g., top-down or corner view) and display `[GT | 100% (80v) | 50% (40v) | 25% (20v) | 10% (8v)]` side by side for both models, circling missing geometry/floaters.

---

### Approach B (Lean Fallback): Explicit Omission of 10% + Full 3-Point Degradation & Coverage-Loss Analysis

**Why choose this fallback:**
Saves ~50 minutes of GPU time so Day 1 finishes even faster while still completely satisfying the professor's feedback (who explicitly noted that if 10% was not completed, the team should state so transparently rather than claiming completion).

**Detailed Execution Steps (~5 min GPU for per-frame eval + ~1 hr CPU):**
1. **Explicit Scope Declaration:** In Section III (Experimental Design), Table I, and Section VI (Limitations), clearly state that the view-sparsity ablation evaluates **100% (80 views), 50% (40 views), and 25% (20 views)**, while the originally planned 10% (8-view) split was generated in the dataset manifest (`transforms_orbit_views_010.json`) but **not trained** due to prioritization of multi-object depth (36 runs across 3 objects).
2. **Run `scripts/plot_view_sparsity.py` & `scripts/analyze_view_sparsity.py`** on `100% → 50% → 25%` (exact same 3-panel degradation plots, elevation-ring balance audit of FPS, worst-case angular gap $\Delta\theta_{\min}$ analysis, Spearman correlation with per-frame PSNR drop, and `[GT | 80v | 40v | 20v]` visual strip).

---

## Point 5: Verifying the COLMAP Failure Case (`book_stack_2` Graph Balancing)

### Professor's Critique & Scientific Context
`book_stack_2` registered only `2/362 (0.6%)` images despite identical capture hardware and scene quality. You already traced the root cause to a **5-day multi-session split** (`orbit`, `blur_moderate`, `blur_heavy` shot Nov 06 evening under warm indoor lamps vs. `spiral`, `holdout` shot Nov 11 afternoon under cool daylight) combined with **top-35 neighbor pruning** that starved cross-session edges. However, the proposed graph-balancing fix was **never empirically verified** in COLMAP. The professor explicitly advises verifying the registration rate after applying graph balancing—**without** needing to train NeRF/3DGS on `book_stack_2`.

---

### Approach A (Recommended): 3-Stage Controlled COLMAP Ablation on `book_stack_2` (No Model Training)

**Why this approach is strongest:**
In just **~15 minutes** on Colab L4 (reusing SIFT features extracted once), you test the exact failure hypothesis scientifically. Whether graph balancing restores 90%+ unified registration **OR** reveals that warm-vs-cool photometric drift still splits the scene into two clean intra-session components (240 + 122 images), you obtain hard, verifiable proof instead of an untested claim.

**Detailed Execution Steps (~15 min L4 GPU, 0 training):**
1. **Stage 0 — Extract SIFT Features Once (`book_stack_2`, ~3 min):**
   - Load `dataset_book_stack_2.tar` in Colab and run SIFT extraction (`4,096` keypoints @ `1600px`) into a clean `base_features.db` backup copy.
2. **Run 3 Matching + Mapping Variants (Cloning `base_features.db` each time, ~3–4 min each):**
   - **Variant 1 (Baseline — Current Cell 5/6):** Global top-35 partners/image, Lowe ratio `d1_sq <= 0.64 * d2_sq`, `d1_sq <= 0.49`, `--Mapper.multiple_models 0` → confirms baseline `2/362 (0.6%)`.
   - **Variant 2 (Graph Balancing Only):** Keep **top-15 intra-condition + top-25 cross-condition** pairs per image (preserving exact same Lowe/mapper settings) → isolates the effect of match-graph truncation.
   - **Variant 3 (Graph Balancing + Relaxed Matching & Mapper):** Top-15 intra + top-25 cross, relax Lowe ratio to `0.75 * d2_sq` (~0.866 L2 ratio), relax/remove `d1_sq` cap (`<= 0.72`), loosen `--Mapper.init_min_tri_angle 8`, `--Mapper.abs_pose_min_num_inliers 15`.
   - **Diagnostic Check 3b (`--Mapper.multiple_models 1`):** If Variant 3 registers only Session 1 (~240/362) or Session 2 (~122/362) as a single model, run with `--Mapper.multiple_models 1` to measure whether both sessions reconstruct cleanly *independently* (confirming cross-session lighting shift as the irreducible bottleneck).
3. **Log Quantitative Verification Metrics per Variant:**
   - Count raw matched pairs and **RANSAC-verified (`two_view_geometries`)** edges split by `Intra-Session` vs. `Cross-Session (Nov 06 ↔ Nov 11)`.
   - Run [audit_registration.py](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/scripts/audit_registration.py) after each variant to record overall registration % and per-condition breakdown (`orbit_`, `blur_moderate_`, `blur_heavy_`, `spiral_`, `holdout_`).
4. **Produce Case-Study Visual + Table for Paper & Slides:**
   - Side-by-side photo pair from `book_stack_2` (Nov 06 evening warm lamp vs. Nov 11 afternoon cool daylight) illustrating the white-balance/lighting shift.
   - Compact **3-Row Ablation Table** + match-graph connectivity summary proving the exact impact of graph balancing.

---

### Approach B (Lean Fallback): Single-Shot Verification (Balanced Graph vs. Native COLMAP Exhaustive Matcher)

**Why choose this fallback:**
Slightly simpler code if you want one quick before-vs-after check without isolating each hyperparameter.

**Detailed Execution Steps (~15 min L4 GPU):**
1. Apply the already-designed graph-balancing patch (`top-15 intra + top-25 cross`, relaxed Lowe ratio, relaxed mapper thresholds) to Cell 6 in Colab and run on `book_stack_2`.
2. Also run native `colmap exhaustive_matcher` (no top-K pruning) as an upper-bound reference to separate "our pruning bug" from "intrinsic SIFT failure under multi-day lighting shift."
3. Run [audit_registration.py](file:///d:/Documents/DATA/DSEB/Computer%20Vision/cv3d/scripts/audit_registration.py) and report the Before vs. After registration rates in the Failure Analysis section (explicitly noting that no NeRF/3DGS training was performed on `book_stack_2`).

---

## Point 6: Polishing the IEEE Report (6–8 Pages), Visual Figures, & 15-Minute Slideshow

### Professor's Critique & Scientific Context
The professor explicitly notes that the technical volume is already strong—**do NOT add new methods or new datasets**. Instead, maximize score by focusing on:
1. Clear, disciplined synthesis of results (no overstated claims, clear separation of observations vs. hypotheses, honest limitations).
2. **Rich qualitative visual comparisons** showing geometry, fine textures (typography, burlap weave, sneaker laces), and concrete artifacts (floaters, over-smoothing, sparse-view holes) that PSNR/SSIM fail to capture.
3. Cohesive IEEE conference formatting (6–8 pages) and a crisp 15-minute team presentation.

---

### Approach A (Recommended): Publication-Grade IEEE LaTeX Paper (7–8 Pages, 6 Figures) + Visual-First 15-Slide Deck

**Why this approach is strongest:**
With 3–4 teammates working in parallel across 3 days, dividing into 4 specialized tracks lets you deliver a workshop-ready IEEE paper and an executive-quality visual presentation without rushing or cutting corners.

**Detailed IEEE Paper Blueprint (Two-Column `IEEEtran`, 7–8 Pages):**
- **Title & Abstract (~0.3 p):** Clear practical takeaway ("How casual can a smartphone capture be for NeRF vs. 3DGS?"), naming the 3 objects, 4 axes, and key verified findings (including 10k-iter protocol and `book_stack_2` multi-session failure).
- **I. Introduction (~0.8 p):** Problem motivation, RGB-only casual handheld capture focus, explicit summary of 4 research questions & contributions.
- **II. Related Work (~0.6 p):** Concise synthesis of NeRF / Instant-NGP / Nerfacto, 3DGS / Splatfacto, casual/degraded capture studies (motion blur, sparse views, SfM sensitivity).
- **III. Methodology & Experimental Protocol (~1.5 p):**
  - Staging & Blackmagic Camera hardware specs (Table I: per-object resolution, dimensions, lighting, shutter, ISO, duration).
  - Joint COLMAP SfM workflow + **explicit disclosure of Joint SfM pose/point-cloud leakage** (referencing Point 1).
  - Foreground masking pipeline (`IS-Net` + morphological/HSV cleanup) & why raw `ns-eval` collapses to ~11 dB (justifying masked evaluation: FG PSNR, Cropped SSIM, Masked LPIPS).
  - Exact training conditions (`nerfacto` vs. `splatfacto`, **10,000 iterations**, `--downscale-factor 2`, NVIDIA L4 24GB — explicitly noting equal iterations ≠ equal wall-clock time).
- **IV. Quantitative & Qualitative Results (~2.5 p):**
  - *IV-A. Baseline & Model Comparison (Nerfacto vs. Splatfacto):* Master results table across 3 objects + **Fig. 2 (3-Way Visual Grid: GT | Nerfacto | Splatfacto + Zoomed Texture Crops + Error Maps)**.
  - *IV-B. Trajectory & Motion Blur Sensitivity:* **Empirical Observations** subsection (metrics + covariate table + **Fig. 3: Spherical Coverage & Test-Proximity Diagnostics**) strictly separated from **Hypotheses & Confounding Factors** subsection.
  - *IV-C. View Sparsity & Critical Viewpoint Loss:* **Fig. 4 (Degradation Curves + Azimuth–Elevation Coverage Holes + Worst-View Visual Strip)** + Spearman correlation of angular gap vs. PSNR drop + explicit statement on 10% status.
  - *IV-D. Computational Efficiency:* Table III (Train Time, Peak Train/Eval VRAM, Render FPS, Checkpoint Size, # Gaussians/Params) + **Fig. 5 (PSNR vs. Render FPS / Time Pareto Plot)**.
- **V. Diagnostic Case Studies & Failure Analysis (~1.0 p):**
  - *V-A. Joint SfM vs. Train-Only COLMAP Sensitivity* (Point 1 ablation table + sparse-point provenance audit).
  - *V-B. Multi-Session Photogrammetry Collapse (`book_stack_2`)* (**Fig. 6: Warm vs. Cool Lighting Pair + 3-Stage Graph-Balancing Verification Table**).
  - *V-C. Practical Capture Guidelines* (concise, evidence-backed checklist answering the publication angle).
- **VI. Limitations & Conclusion (~0.6 p):** Honest summary of Joint SfM caveat, 10k-iter budget, handheld covariate confounding, matte/static object scope, and single-GPU smartphone workflow takeaways.

**Detailed 15-Minute Slideshow Blueprint (15 Slides + 3 Backup Q&A Slides — ~1 min/slide):**
- **Part 1 — Motivation & Capture Protocol (Member 1, Slides 1–4, ~3.5 min):** Title & Research Question → 3 Objects + 5 Trajectories Visual → Masking & Masked-Metric Crisis (11 dB → 23+ dB) → Evaluation Protocol & Joint SfM Trade-off (honest disclosure).
- **Part 2 — Head-to-Head NeRF vs. 3DGS & Efficiency (Member 2, Slides 5–8, ~4 min):** Master Quantitative Results → **Big Visual Comparison Slide** (GT vs. Nerfacto vs. Splatfacto zoomed crops on typography/burlap/suede) → Efficiency Showdown (Train Time, VRAM, 50×+ Render FPS advantage, 10k-iter disclosure).
- **Part 3 — Degradation Boundaries: Blur, Trajectory & Sparsity (Member 3, Slides 9–12, ~4 min):** Trajectory & Motion Blur Observations (separated cleanly from Hypotheses) → Geometric Coverage & Test-Proximity Evidence → View Sparsity Curves + Critical Viewpoint Loss Visuals.
- **Part 4 — Real-World Failure (`book_stack_2`), Guidelines & Takeaways (Member 4, Slides 13–15, ~3.5 min):** `book_stack_2` Multi-Day Lighting Collapse & Verified Graph-Balancing Result → Practical Smartphone Capture Checklist → Limitations & Conclusion.
- **Backup Slides (Slides 16–18, for Professor Q&A):** (16) Train-Only COLMAP Ablation Table; (17) Full Per-Object Covariate & COLMAP Reprojection Error Table; (18) Complete Pipeline & Tiny-CUDA-NN / Mask Cleanup Engineering Highlights.

---

### Approach B (Lean Fallback): Streamlined 6-Page IEEE Paper (4 Core Figures) + 12-Slide Deck

**Why choose this fallback:**
If team availability shrinks on Days 2–3, cut residual error heatmaps and Pareto plots; keep the **4 non-negotiable visual figures** (3-way GT/Nerfacto/Splatfacto grid, View Sparsity curves + coverage plot, Efficiency bar/table, `book_stack_2` before/after visual & table) and reuse those exact 4 figures in a tight 12-slide deck.

---

## Synchronized 3-Day Execution Plan (4-Track Parallel Team Schedule)

```mermaid
flowchart LR
    subgraph Day1["Day 1: Experiments & Analytics (~1.5-2h L4 GPU + CPU)"]
        T1A["Track A (GPU): Point 5 book_stack_2 COLMAP Ablation (15m)"]
        T1B["Track A (GPU): Point 3 Eval VRAM/FPS + 1 Clean Train Bench + Renders (30m)"]
        T1C["Track A (GPU): Point 1 Train-Only COLMAP Ablation on box_1 (35m)"]
        T1D["Track A (GPU, Opt): Point 4 orbit_010 Runs (18-50m)"]
        T2["Track B (CPU): Points 1,2,4 Geometry/SfM/Sparsity Analysis Scripts"]
        T3["Track C (Writing): Setup IEEE Overleaf Template + Draft Sec I-III"]
        T4["Track D (Visuals): Slide Skeleton + Staging/Pipeline Diagram"]
    end

    subgraph Day2["Day 2: Figures & Complete IEEE Report Draft"]
        D2A["Track A+B: Finalize All 6 High-DPI Figures & Verified Tables"]
        D2B["Track C: Write Sec IV-VI (Strict Obs vs Hyp, 10k-iter Disclosure, Limitations)"]
        D2C["Track D: Assemble Visual Comparison Grids & Populate Slides 1-15"]
        D2R["Team Sync (Evening): Full Paper Consistency & Number Audit"]
    end

    subgraph Day3["Day 3: Polish, Rehearsal & Repo Freeze"]
        D3A["Track C: Final IEEE LaTeX Polish, Citations, Page Limit Check (6-8p)"]
        D3B["Track D: Final Slide Polish + 3 Backup Q&A Slides"]
        D3C["Track A+B: Repo Cleanup (README, scripts/, no TBD metadata)"]
        D3R["Full Team: 2x Timed 15-Min Dry Runs + Mock Professor Q&A"]
    end

    T1A --> T1B --> T1C --> T1D --> D2A
    T2 --> D2A
    T3 --> D2B
    T4 --> D2C
    D2A --> D2B
    D2A --> D2C
    D2B --> D2R
    D2C --> D2R
    D2R --> D3A
    D2R --> D3B
    D2R --> D3C
    D3A --> D3R
    D3B --> D3R
    D3C --> D3R
```

### Day-by-Day Concrete Milestones
- **End of Day 1 Gate (All Technical Evidence Locked):**
  - [ ] All 3 objects' `results.csv`, `transforms.json`, `colmap/sparse/0/`, and selected rendered PNGs downloaded/synced locally.
  - [ ] Point 1 (`train-only COLMAP` ablation), Point 3 (peak training/eval VRAM + clean timing + renders), Point 4 (`orbit_010` OR explicit omission decision), and Point 5 (`book_stack_2` graph-balancing ablation) completed on Colab L4.
  - [ ] CPU scripts (`audit_sfm_leakage.py`, `analyze_trajectory_and_sfm.py`, `analyze_view_sparsity.py`) executed with all tables/CSVs verified.
- **End of Day 2 Gate (Complete Drafts Ready):**
  - [ ] All 6 high-DPI (300 DPI) figures generated and inserted into the IEEE LaTeX draft.
  - [ ] Full 6–8 page IEEE paper drafted and cross-checked (zero 30k-iter leftovers, zero TBD fields, strict Observation-vs-Hypothesis separation).
  - [ ] Complete 15-slide deck + 3 backup Q&A slides assembled.
- **End of Day 3 Gate (Submission Ready):**
  - [ ] IEEE PDF compiled cleanly with zero Overfull/Underfull layout bugs and verified page count (6–8 pages).
  - [ ] GitHub repository cleaned, updated with new analysis scripts and accurate `README.md` / `PROJECT_STATUS_SUMMARY.txt`.
  - [ ] Two timed 15-minute team rehearsals completed, including Q&A drill on Joint SfM leakage, 10k-iter fairness, blur confounders, and `book_stack_2`.

---

## Next Step — User Decisions Needed Before Any Code/File Changes

Please confirm your preferred options before we modify any scripts, notebooks, or documentation:
1. **Point 1 (Evaluation Protocol):** Approve **Approach A** (Train-only COLMAP ablation on 1 object, ~35 min L4 GPU) or **Approach B** (CPU provenance audit only)?
2. **Point 4 (10% View Sparsity):** Approve **Approach A** (run `orbit_010` on all 3 objects [~50 min] or 1 object [~18 min]) or **Approach B** (explicitly omit 10% and focus on 100/50/25% + coverage-loss analysis)?
3. **Points 2, 3, 5, 6:** Approve **Approach A** across the board, or swap any individual point to **Approach B**?
