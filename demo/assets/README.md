# 3D Gaussian Splatting Web Viewer Assets (`demo/assets/`)

Drop exported 3D Gaussian Splatting `.splat` or binary little-endian `.ply` assets into this directory to inspect them interactively inside [`demo/viewer/index.html`](../viewer/index.html) (Tab 3: **3D `.splat` / `.ply` WebGL2 Viewer**).

## Generating Real Assets from Google Drive Checkpoints (Colab Pro L4)

1. Open [`notebooks/cv3d_roadmap2_experiments_and_demo.ipynb`](../../notebooks/cv3d_roadmap2_experiments_and_demo.ipynb) on Google Colab Pro (NVIDIA L4) with `RUN_DEMO_TURNTABLE_AND_SPLAT_EXPORT = True`.
2. **Cell 6** exports dense `orbit_100` `splatfacto` checkpoints via `scripts/export_splat_assets.py` (`export_gaussian_splat_ply`, which patches flattened Drive `nerfstudio_models/` and `data` paths before calling `ns-export gaussian-splat`), then packs each `.ply` into a web-friendly 32-byte `.splat` capped at `MAX_WEB_SPLATS` (default `150,000` Gaussians sorted by scale volume × opacity):
   - `box_1_orbit_100_splatfacto.ply` / `box_1_orbit_100_splatfacto.splat`
   - `book_stack_1_orbit_100_splatfacto.ply` / `book_stack_1_orbit_100_splatfacto.splat`
3. Download `roadmap2_results_bundle.zip` from `CV3D_Final_Project/07_final_results/roadmap2_outputs/` and ingest locally:

```powershell
.\cv-3d-prj\Scripts\python.exe scripts\ingest_roadmap2_results.py --bundle roadmap2_results_bundle.zip
```

## Converting a Local `.ply` Manually

```powershell
.\cv-3d-prj\Scripts\python.exe scripts\export_splat_assets.py `
  --ply path\to\splat.ply `
  --output-splat demo\assets\box_1_orbit_100_splatfacto.splat `
  --max-splats 150000
.\cv-3d-prj\Scripts\python.exe scripts\build_demo_manifest.py
```

## Binary `.splat` Layout (32 bytes per Gaussian)

| Offset | Type | Field |
| :--- | :--- | :--- |
| `0..11` | `3 × float32` | 3D position `(x, y, z)` |
| `12..23` | `3 × float32` | Linear scales `exp(scale_0..2)` |
| `24..27` | `4 × uint8` | RGBA color (`0.5 + C0 * f_dc_0..2`, `sigmoid(opacity)`) |
| `28..31` | `4 × uint8` | Normalized quaternion `clip(round(q * 128 + 128), 0, 255)` |

> **Note:** Until real `.splat`/`.ply` exports are dropped here and indexed by `scripts/build_demo_manifest.py`, the viewer automatically loads its built-in 3D capture-protocol preview (3-ring orbit, helical spiral, and holdout camera rings) and supports drag-and-drop for any `.splat` or binary `.ply` file (both LF and CRLF headers).
