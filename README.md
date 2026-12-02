# From Photos to 3D: An Empirical Benchmark of Nerfacto and 3D Gaussian Splatting Under Casual Smartphone Capture

A reproducible RGB-only computer vision benchmark comparing implicit **Neural Radiance Fields (`nerfacto`)** and explicit **3D Gaussian Splatting (`splatfacto`)** under casual handheld smartphone capture conditions (camera trajectory, motion blur, view sparsity, and multi-session SfM).

- **True Conference Report:** [`CVD3_report.docx`](CVD3_report.docx) *(Note: `report/main.tex` is an earlier draft; `CVD3_report.docx` is the canonical report.)*
- **Capture Hardware:** iPhone 16 Pro Max (iOS 27.2, Blackmagic Camera v3.5, 1× 24 mm f/1.78, Apple ProRes 422 HQ, 25 fps, locked WB/focus, constant ~314 lux diffuse indoor illumination)
- **Split Local–Cloud Compute:** Local Windows 11 workstation (RTX 3060 Laptop 6 GB) for deterministic preprocessing, forensics, demo generation, and verification + Google Colab Pro (NVIDIA L4 24 GB) for COLMAP SfM, 10k-iteration Nerfstudio training, and CUDA-synced profiling.

---

## Key Empirical Findings (10,000 Iterations, NVIDIA L4)

| Object / Pooled Scope | Condition | Nerfacto Default FG-PSNR | Nerfacto Calibrated (`off, no_app`) FG-PSNR | Splatfacto (3DGS) FG-PSNR | Splat vs. `no_app` | Splat SSIM / LPIPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Pooled Aligned Dense (n=10)** | **80 views** | 14.08 dB | **19.22 dB** (+5.14 dB) | **22.88 dB** | **+3.66 dB** | **0.753 / 0.085** |
| **Pooled Aligned Sparse (n=2)** | **40 views (50%)** | 12.29 dB | 10.93 dB (−8.38 dB cliff) | **21.58 dB** (−1.36 dB) | **+10.65 dB** | **0.719 / 0.078** |
| **Pooled Aligned Sparse (n=2)** | **20 views (25%)** | 11.93 dB | 11.00 dB (−8.31 dB) | **19.54 dB** (−3.41 dB) | **+8.54 dB** | **0.677 / 0.094** |
| `box_1` (2.07 MP, 1080×1920) | `orbit_100` | 14.41 dB | 18.61 dB | **23.76 dB** | +5.15 dB | 0.678 / 0.076 |
| `book_stack_1` (2.07 MP, 1080×1920) | `orbit_100` | 11.69 dB | 20.02 dB | **22.12 dB** | +2.10 dB | 0.819 / 0.059 |
| `shoe_1` (0.66 MP, 1080×607) | `blur_moderate_100` | 10.07 dB | 18.27 dB | **23.14 dB** | +4.87 dB | 0.828 / 0.104 |

### Roadmap 2 Controlled GPU Ablations & Cropped-LPIPS Backfill (NVIDIA L4)

| Experiment / Scope | Protocol / Mode | FG-PSNR | Masked Full PSNR | SSIM | Full LPIPS | ±10 px Cropped LPIPS | Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `box_1 orbit_050` (40v, `no_app`) | Unmasked train, eval-only mask (`full_scene_bg`) | **24.02 dB** (+12.98 dB vs. masked) | 30.62 dB | 0.6637 | 0.0879 | 0.2749 | [`rejection_mask_ablation.csv`](professor_feedback/rejection_mask_ablation.csv) |
| `box_1 orbit_100` (80v, `no_app`) | Unmasked train, eval-only mask (`full_scene_bg`) | **24.24 dB** (+5.63 dB vs. masked) | 30.83 dB | 0.6715 | 0.0865 | 0.2735 | [`rejection_mask_ablation.csv`](professor_feedback/rejection_mask_ablation.csv) |
| `box_1` Train-Only COLMAP (`no_app`) | Masked training (`cam_opt=off`, 10k iters) | **16.50 dB** (−2.11 dB vs. Joint) | — | 0.5900 | 0.1216 | 0.4031 | [`train_only_colmap_no_app.csv`](professor_feedback/train_only_colmap_no_app.csv) |
| Cropped AlexNet LPIPS (14 `no_app` runs) | Tight FG bbox (`±10 px`, `71.0%–77.2%` BG) | — | — | — | **1.84×–3.32× dilution** | `0.1658–0.5358` | [`cropped_lpips_all.csv`](professor_feedback/cropped_lpips_all.csv) |

*(Note: an intermediate `composited_black_bg` run at `19.26 dB` is excluded from report tables because Nerfstudio's `--downscale-factor 2` parser resolved back to unmasked `images_2/` when `images_fg_black` was placed as a sibling directory; [`scripts/prepare_nomask_transforms.py`](scripts/prepare_nomask_transforms.py) now isolates composited runs into a standalone `<comp_root>/images{,_2,_4}` hierarchy.)*

### Core Takeaways & Forensic Discoveries
1. **3DGS (`splatfacto`) dominates accuracy, sparse stability, and speed under masked training:** Wins **10/10** aligned dense masked-training conditions (`+1.80` to `+6.85 dB` over calibrated `nerfacto`), renders **345×–562× faster** (`123.6 FPS` at `1080×1920`, `244.6 FPS` at `1080×607` vs. `0.22` / `0.71 FPS`), and consumes **2.4×–5.4× less VRAM** (`2.15 GiB` peak train / `0.75 GiB` eval vs. `5.19` / `1.82 GiB`).
2. **Nerfstudio Default Appearance-Embedding Trap:** Under fixed indoor illumination, `nerfacto`'s default 32-D per-image appearance embedding degrades dense holdout FG-PSNR by `2.89–8.33 dB` (`+5.14 dB` pooled recovery when disabled alongside `camera_optimizer=off`).
3. **Motion Blur Is Not Free (Confirmed by Cropped LPIPS):** Even when `splatfacto` FG-PSNR remains flat (`22.1–23.8 dB`), Masked LPIPS worsens monotonically on every object (**+53.9%** on `box_1`, **+35.6%** on `book_stack_1`) and COLMAP 2D–3D observations drop `25%–59%`. Tight-bbox (`±10 px`) cropped AlexNet LPIPS across all 14 `no_app` baselines amplifies absolute LPIPS by **1.84×–3.32×** (`box_1` `2.92×–3.32×`, `book_stack_1` `2.25×–2.32×`, `shoe_1` `1.84×–1.85×`) while preserving blur degradation order (`box_1`: `0.3412 → 0.3462 → 0.4090`).
4. **Sparse-View Volumetric Cliff & `rejection_sample_mask=True` Billboard Trap (Solved):** At `≤40` views under masked training, calibrated `nerfacto` collapses by `−8.38 dB` (`19.31 → 10.93 dB`). Inspecting unmasked raw renders ([`scripts/analyze_rejection_mask_trap.py`](scripts/analyze_rejection_mask_trap.py)) reveals opaque near-camera billboards (`99.3%–99.9%` non-black unsupervised background energy), because `rejection_sample_mask=True` excludes all `mask == 0` rays from free-space density carving. Removing training masks on `box_1` (eval-only mask) eliminates the cliff completely: `40v orbit_050` surges from **11.04 → 24.02 dB** (`+12.98 dB`), and `80v orbit_100` jumps from **18.61 → 24.24 dB** (`+5.63 dB`, even slightly ahead of `splatfacto`'s `21.63` / `23.76 dB`).
5. **Reproducible Forensics (`shoe_1`, `book_stack_2`, Joint-SfM Leakage):**
   - **`shoe_1` physical rotation:** Static-desk SIFT homography ([`scripts/measure_shoe_physical_rotation.py`](scripts/measure_shoe_physical_rotation.py); `636–1,422` desk inliers on top-ranked `orbit`/`spiral` pairs [`179–1,422` across all 8 matched pairs] at `0.67–1.54 px` RMSE; top-pair oblique mask IoU `0.52–0.63` vs. `0.85–0.91` on aligned blur passes) proves the sneaker physically rotated `~18.5°` on the stationary wooden desk between early `(orbit, spiral)` and late `(holdout, blur)` passes while unmasked Joint COLMAP locked accurately onto the static desk.
   - **`book_stack_2` multi-session SfM:** Cross-session matching retains `3,386–3,651` verified cross-take edges (`549` RANSAC inliers at locked `5500 K` WB); the `2/362 (0.55%)` collapse stemmed from brittle, non-deterministic COLMAP 2-view seed selection (`16°`, `30` inliers under `multiple_models=0`), restored to `362/362 (100%)` at `8° / 15`.
   - **Joint-SfM initialization bias:** Strictly Train-Only COLMAP (`box_1 orbit_100`) quantifies `0.16°` pose discrepancy and a `~1.70 dB` sparse-seed prior boost on `splatfacto` (`23.76 → 22.06 dB`) alongside `−2.11 dB` on calibrated `nerfacto (off, no_app)` (`18.61 → 16.50 dB`).

---

## Interactive Demo & Visual Showcase

Launch the self-contained local web demo (zero CDN required — works fully offline):

```powershell
.\cv-3d-prj\Scripts\python.exe demo\launch_demo.py
```

This opens `http://127.0.0.1:8080/demo/viewer/index.html` featuring:
- **Split-Slider Comparator:** Interactive wipe across `GT Raw`, `GT Masked`, `Nerfacto (no_app) Masked`, and `Nerfacto (no_app) Unmasked Raw` across all 14 aligned runs and 6 holdout views (`f00..f25`).
- **5 MP4/GIF Showcase & 360° Turntable Reels (`demo/videos/`):**
  - [`demo/videos/cv3d_benchmark_showcase.mp4`](demo/videos/cv3d_benchmark_showcase.mp4) (+ `.gif`)
  - [`demo/videos/nerfacto_billboard_trap_box_1.mp4`](demo/videos/nerfacto_billboard_trap_box_1.mp4) (+ `.gif`)
  - [`demo/videos/nerfacto_billboard_trap_book_stack_1.mp4`](demo/videos/nerfacto_billboard_trap_book_stack_1.mp4) (+ `.gif`)
  - [`demo/videos/turntable_box_1_orbit_050_unmasked.mp4`](demo/videos/turntable_box_1_orbit_050_unmasked.mp4) (+ `.gif`) — side-by-side 360° `Nerfacto (no_app)` vs. `Splatfacto`
  - [`demo/videos/turntable_box_1_orbit_100_unmasked.mp4`](demo/videos/turntable_box_1_orbit_100_unmasked.mp4) (+ `.gif`) — side-by-side 360° `Nerfacto (no_app)` vs. `Splatfacto`
- **Offline WebGL2 `.splat` / `.ply` 3D Viewer (`demo/assets/`):** Auto-loads compact `.splat` exports ([`box_1_orbit_100_splatfacto.splat`](demo/assets/box_1_orbit_100_splatfacto.splat), [`book_stack_1_orbit_100_splatfacto.splat`](demo/assets/book_stack_1_orbit_100_splatfacto.splat)) plus full `.ply` point clouds.
- **9 Report-Grade Figures & Interactive Master Benchmark Table:** Filterable metrics synced directly to `professor_feedback/ieee_bundle/table_1_master_benchmark.csv`, including the `box_1` ablation recovery figure (`fig_rejection_mask_ablation_box_1.png`).

---

## Repository Layout

```text
cv3d/
├── CVD3_report.docx                         # Canonical IEEE conference report (polished & verified)
├── README.md                                # Project documentation & reproduction guide
├── PROFESSOR_FEEDBACK_RESULTS_INTERPRETATION.md
├── colab_pipeline_runner.ipynb              # Root-level compatibility mirror (byte-identical to notebooks/cv3d_colab_pipeline.ipynb)
├── requirements-local.txt                   # Full frozen local Windows Python 3.12 environment
├── requirements-preprocess.txt              # Minimal local preprocessing & analytics dependencies
├── requirements-colab.txt                   # Google Colab Pro (NVIDIA L4) GPU environment
├── configs/                                 # Ground-truth capture metadata YAML (ffprobe-verified ISO/shutter/durations)
│   ├── box_1_metadata.yaml
│   ├── book_stack_1_metadata.yaml
│   ├── shoe_1_metadata.yaml
│   └── book_stack_2_metadata.yaml
├── data/                                    # Raw .mov masters, curated frames, COLMAP inputs, IS-Net masks, SHA-256 manifests
├── demo/                                    # Interactive offline web showcase + MP4/GIF comparison reels
│   ├── launch_demo.py
│   ├── README.md
│   ├── viewer/                              # index.html (WebGL2 .splat/.ply viewer + split slider) & manifest.json
│   ├── videos/                              # Generated H.264 MP4 & palette-optimized GIF demos
│   └── assets/                              # Dropzone / ingested 3DGS .ply & .splat exports (see demo/assets/README.md)
├── notebooks/
│   ├── cv3d_colab_pipeline.ipynb            # Primary Colab L4 SfM + 36-run training pipeline (canonical; mirrored at colab_pipeline_runner.ipynb)
│   ├── cv3d_professor_feedback_verification.ipynb  # Verification, profiling & 14-run no_app rerun suite
│   └── cv3d_roadmap2_experiments_and_demo.ipynb    # Roadmap 2: rejection_sample_mask ablation, no_app controls, cropped LPIPS, 360° turntables & .splat exports
├── professor_feedback/                      # Verified CSVs, per-frame JSONs, 420 no_app renders, and 300-DPI IEEE bundles
│   ├── ieee_bundle/                         # Canonical tables & 300-DPI figures (synced to ieee_figures_and_tables/)
│   ├── per_frame_metrics/                   # 36 baseline per-frame evaluation JSONs
│   ├── per_frame_metrics_no_app/            # 14 calibrated nerfacto per-frame JSONs
│   └── renders_no_app/                      # Lossless raw, masked, and mask holdout PNGs
├── scripts/                                 # Reproducible preprocessing, evaluation, forensic & notebook generator scripts
└── tests/                                   # Automated unit & artifact integrity test suite (unittest)
```

---

## Reproduction Guide

### 1. Local Windows Workstation Setup (Preprocessing, Forensics, Demo & Tests)

```powershell
uv venv cv-3d-prj --python 3.12
uv pip install --python .\cv-3d-prj\Scripts\python.exe -r requirements-preprocess.txt
```

Verify the full local test suite:

```powershell
.\cv-3d-prj\Scripts\python.exe -m unittest discover -s tests -v
```

### 2. Re-run Local Forensics & Demo Build

```powershell
# Static-desk SIFT homography proof of physical shoe_1 rotation (no COLMAP required)
.\cv-3d-prj\Scripts\python.exe scripts\measure_shoe_physical_rotation.py

# Quantify foreground/background mask fractions & build unmasked billboard-trap figure
.\cv-3d-prj\Scripts\python.exe scripts\analyze_rejection_mask_trap.py

# Audit saved renders for FG area fraction, FG-PSNR, cropped SSIM (and cropped LPIPS when lpips is installed)
.\cv-3d-prj\Scripts\python.exe scripts\compute_cropped_lpips.py `
  --renders-root professor_feedback\renders_no_app `
  --output-csv professor_feedback\fg_area_and_cropped_audit_no_app.csv --allow-no-lpips

# Rebuild local showcase MP4/GIF videos and interactive viewer manifest
.\cv-3d-prj\Scripts\python.exe scripts\export_turntable_demo.py --mode local-showcase --output-dir demo\videos
.\cv-3d-prj\Scripts\python.exe scripts\build_demo_manifest.py
```

### 3. Run GPU Roadmap 2 Ablations & 3D Exports on Google Colab Pro (NVIDIA L4, ~55–60 Min Preset)

1. Open [`notebooks/cv3d_roadmap2_experiments_and_demo.ipynb`](notebooks/cv3d_roadmap2_experiments_and_demo.ipynb) in Google Colab Pro (select **NVIDIA L4** GPU runtime, mounted to Google Drive folder `CV3D_Final_Project`).
2. The default **Balanced ~55–60 min L4 preset** finishes well inside a 1.5-hour window (including Drive download and local ingestion):
   - **Cell 2 — Setup (~3 min):** Restores cached `sm_89` `tinycudann` wheel and embedded scripts.
   - **Cell 3 — Priority #1 (`rejection_sample_mask=True` Trap, ~29 min):** Trains calibrated `nerfacto (cam_opt=off, no_app)` on `box_1 orbit_050` (`full_scene_bg` & `composited_black_bg`) and `orbit_100` (`full_scene_bg`; set `INCLUDE_ORBIT_100_BLACK_BG = True` for +10 min), evaluating against the original foreground masks via `scripts/profile_and_render.py`.
   - **Cell 4 — Priority #2A (~13 min default):** Runs calibrated `no_app` control for `box_1` Train-Only COLMAP (`10k`). Toggle `RUN_30K_NO_APP = True` (+29 min, ~85 min total) if you also want the `30k` `no_app` convergence check.
   - **Cell 5 — Priority #2B (~4–6 min):** Backfills tight `±10 px` bbox-cropped AlexNet LPIPS across all saved Drive render directories (`cropped_lpips_all.csv`).
   - **Cell 6 — Priority #3 (~5 min):** Renders 60-frame, 20 fps native-res (`540 px` panel width, 4× faster via `rescale_output_resolution`) 360° unmasked side-by-side turntable `.mp4`/`.gif` comparisons (`Nerfacto (no_app) | Splatfacto`) and exports `.ply` + compact 32-byte `.splat` assets via path-patched `config.yml`.
3. Download `roadmap2_results_bundle.zip` from Drive and ingest everything (plus auto-generate `professor_feedback/roadmap2_summary.md` with ready-to-paste tables) in one command:

```powershell
.\cv-3d-prj\Scripts\python.exe scripts\ingest_roadmap2_results.py --bundle roadmap2_results_bundle.zip
```
