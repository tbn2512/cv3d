# CV3D Interactive Demo & 3D Asset Package

This folder provides a self-contained, zero-CDN interactive showcase for the **From Photos to 3D: Nerfacto vs. 3D Gaussian Splatting** benchmark.

## 0. Live GitHub Pages Demo (No Setup / Mobile QR Ready)

- **Direct 3DGS Viewer (default):** `https://tbn2512.github.io/cv3d/demo/viewer/index.html`
- **Deep Links by Tab:**
  - `#viewer3d` (or `?tab=viewer3d`): 3D `.splat` / `.ply` WebGL2 Viewer (supports mouse orbit/scroll & 1-finger drag / 2-finger pinch-zoom on mobile)
  - `#compare` (or `?tab=compare`): Interactive Split-Slider Comparator
  - `#videos` (or `?tab=videos`): Turntable & Forensic Videos + High-Res IEEE Figures
  - `#metrics` (or `?tab=metrics`): Master Quantitative Benchmark Table
- **QR Code for Slides:** [`demo/qr_demo.png`](qr_demo.png) encodes `https://tbn2512.github.io/cv3d/demo/viewer/index.html` for instant phone scanning.

## 1. Launch Locally (Immediate, No GPU Required)

```powershell
.\cv-3d-prj\Scripts\python.exe demo\launch_demo.py
```

Then open `http://127.0.0.1:8080/demo/viewer/index.html` (launched automatically unless `--no-browser` is passed).

### Included Interactive Modules
1. **Split-Slider Comparator:** Interactive drag-wipe viewer comparing `Ground Truth (Raw / Masked)` vs. `Nerfacto (no_app) Masked` vs. `Nerfacto (no_app) Unmasked Raw` across all 14 aligned runs and 6 holdout test views (`f00..f25`), exposing the `rejection_sample_mask=True` near-camera billboards at `<=40` views.
2. **Comparison & Forensic Videos (`demo/videos/`):**
   - `cv3d_benchmark_showcase.mp4` (+ `.gif`): Multi-scene overview reel covering handheld 3-ring orbit capture, calibrated head-to-head quality, sparsity collapse, and `shoe_1` static-desk physical rotation proof.
   - `nerfacto_billboard_trap_box_1.mp4` (+ `.gif`) and `nerfacto_billboard_trap_book_stack_1.mp4` (+ `.gif`): Holdout sweeps contrasting masked vs. unmasked raw renders across `80 → 40 → 20` views.
3. **Interactive WebGL2 `.splat` / `.ply` 3D Viewer:** Drag-and-drop or auto-load 3D Gaussian Splatting `.splat` / binary `.ply` exports from `demo/assets/` with orbit/zoom/turntable controls (includes a built-in 3D capture-protocol orbit/spiral/holdout reference preview when no `.splat` file is loaded yet).
4. **Master Benchmark Explorer:** Filterable table synced to `results/ieee_bundle/table_1_master_benchmark.csv`.

## 2. Export Full 360° Checkpoint Turntables & `.ply`/`.splat` Assets (Colab Pro L4)

To render 360° side-by-side unmasked turntable videos (`Nerfacto (no_app) | Splatfacto`) and export `box_1` & `book_stack_1` 3DGS `.ply`/`.splat` assets from your Google Drive checkpoints:

1. Upload and run `notebooks/cv3d_controlled_ablations_and_demo.ipynb` on Google Colab Pro (NVIDIA L4).
2. Download `ablation_results_bundle.zip` from `CV3D_Final_Project/07_final_results/ablation_outputs/`.
3. Ingest everything back into this repository in one command:

```powershell
.\cv-3d-prj\Scripts\python.exe scripts\ingest_ablation_results.py --bundle ablation_results_bundle.zip
```

All new `.mp4` turntables and `.splat`/`.ply` assets automatically appear in `demo/viewer/index.html`.
