# IEEE Final Tables & Figures Manifest (Reconciled 14-Run `nerfacto no_app` Update)

All metrics verified against `per_frame_metrics/*.json` and `per_frame_metrics_no_app/*.json`.
All models trained at `10,000` iterations on NVIDIA L4 GPU (30k check on `box_1 orbit_100` yielded no PSNR gain). `10%` (8-view) sparsity split was unexecuted.
`shoe_1` `orbit`/`spiral` are excluded from pooled accuracy means due to verified Joint-SfM cross-take pose offset (~40-60 px), while `shoe_1` `blur_moderate_100` & `blur_heavy_100` and all `shoe_1` FPS/VRAM profiles remain included.

## Table 1 Summary -- Master Comparison Across All 18 Runs + Pooled Aligned Means

| Object | Experiment | Aligned | Nerf (def) PSNR | Nerf (no_app) PSNR | Splat PSNR | no_app Lift | Splat vs no_app | Nerf no_app SSIM / LPIPS | Splat SSIM / LPIPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `box_1` | `orbit_100` | True | 14.41 | **18.61** | **23.76** | +4.20 dB | +5.15 dB | 0.622 / 0.106 | 0.678 / 0.076 |
| `box_1` | `spiral_100` | True | 15.97 | **20.99** | **22.79** | +5.02 dB | +1.80 dB | 0.624 / 0.090 | 0.637 / 0.073 |
| `box_1` | `blur_moderate_100` | True | 16.05 | **21.12** | **23.50** | +5.07 dB | +2.38 dB | 0.626 / 0.099 | 0.643 / 0.092 |
| `box_1` | `blur_heavy_100` | True | 14.80 | **17.69** | **23.73** | +2.89 dB | +6.04 dB | 0.601 / 0.129 | 0.641 / 0.117 |
| `box_1` | `orbit_050` | True | 13.07 | **11.04** | **21.63** | -2.03 dB | +10.59 dB | 0.445 / 0.169 | 0.635 / 0.091 |
| `box_1` | `orbit_025` | True | 12.78 | **11.75** | **18.86** | -1.03 dB | +7.11 dB | 0.438 / 0.155 | 0.573 / 0.115 |
| `book_stack_1` | `orbit_100` | True | 11.69 | **20.02** | **22.12** | +8.33 dB | +2.10 dB | 0.790 / 0.067 | 0.819 / 0.059 |
| `book_stack_1` | `spiral_100` | True | 15.82 | **20.34** | **22.27** | +4.52 dB | +1.93 dB | 0.793 / 0.076 | 0.824 / 0.060 |
| `book_stack_1` | `blur_moderate_100` | True | 16.68 | **19.88** | **22.41** | +3.20 dB | +2.53 dB | 0.786 / 0.091 | 0.825 / 0.077 |
| `book_stack_1` | `blur_heavy_100` | True | 15.89 | **19.27** | **22.29** | +3.38 dB | +3.02 dB | 0.766 / 0.097 | 0.818 / 0.080 |
| `book_stack_1` | `orbit_050` | True | 11.51 | **10.82** | **21.53** | -0.69 dB | +10.71 dB | 0.535 / 0.216 | 0.804 / 0.064 |
| `book_stack_1` | `orbit_025` | True | 11.08 | **10.25** | **20.21** | -0.83 dB | +9.96 dB | 0.522 / 0.218 | 0.782 / 0.073 |
| `shoe_1` | `orbit_100` | False | 10.91 | **-- (skipped)** | **10.49** | -- | -- | -- | 0.572 / 0.214 |
| `shoe_1` | `spiral_100` | False | 10.80 | **-- (skipped)** | **10.47** | -- | -- | -- | 0.577 / 0.218 |
| `shoe_1` | `blur_moderate_100` | True | 10.07 | **18.27** | **23.14** | +8.20 dB | +4.87 dB | 0.783 / 0.123 | 0.828 / 0.104 |
| `shoe_1` | `blur_heavy_100` | True | 9.46 | **15.98** | **22.83** | +6.52 dB | +6.85 dB | 0.748 / 0.146 | 0.821 / 0.114 |
| `shoe_1` | `orbit_050` | False | 9.81 | **-- (skipped)** | **10.50** | -- | -- | -- | 0.566 / 0.213 |
| `shoe_1` | `orbit_025` | False | 10.16 | **-- (skipped)** | **10.71** | -- | -- | -- | 0.560 / 0.211 |
| `POOLED_ALIGNED_DENSE_80V (n=10)` | `MEAN` | True | 14.08 | **19.22** | **22.88** | +5.14 dB | +3.66 dB | 0.714 / 0.102 | 0.753 / 0.085 |
| `POOLED_ALIGNED_SPARSE_40V (n=2)` | `MEAN` | True | 12.29 | **10.93** | **21.58** | -1.36 dB | +10.65 dB | 0.490 / 0.193 | 0.719 / 0.078 |
| `POOLED_ALIGNED_SPARSE_20V (n=2)` | `MEAN` | True | 11.93 | **11.00** | **19.54** | -0.93 dB | +8.54 dB | 0.480 / 0.186 | 0.677 / 0.094 |

## Table 3 Summary -- View Sparsity (`100% -> 50% -> 25%`; `10%` Unexecuted)

| Object | Split (Views) | Nerf (no_app) PSNR (dB) | Nerf no_app Delta vs 100% | Splatfacto PSNR (dB) | Splat Delta vs 100% | Splat #Gaussians | Mean Gap (deg) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `box_1` | 100% (80v) | 18.61 | +0.00 dB | 23.76 | +0.00 dB | 124,297 | 14.61 |
| `box_1` | 50% (40v) | 11.04 | -7.57 dB | 21.63 | -2.13 dB | 165,627 | 15.66 |
| `box_1` | 25% (20v) | 11.75 | -6.86 dB | 18.86 | -4.90 dB | 278,086 | 17.42 |
| `box_1` | 10% (8v) | UNEXECUTED | -- | UNEXECUTED | -- | -- | -- |
| `book_stack_1` | 100% (80v) | 20.02 | +0.00 dB | 22.12 | +0.00 dB | 95,005 | 6.10 |
| `book_stack_1` | 50% (40v) | 10.82 | -9.20 dB | 21.53 | -0.59 dB | 110,959 | 8.66 |
| `book_stack_1` | 25% (20v) | 10.25 | -9.77 dB | 20.21 | -1.91 dB | 111,943 | 12.31 |
| `book_stack_1` | 10% (8v) | UNEXECUTED | -- | UNEXECUTED | -- | -- | -- |
| `POOLED_ALIGNED_MEAN` | 100% (80v) | 19.31 | +0.00 dB | 22.94 | +0.00 dB | 109,651 | 10.36 |
| `POOLED_ALIGNED_MEAN` | 50% (40v) | 10.93 | -8.38 dB | 21.58 | -1.36 dB | 138,293 | 12.16 |
| `POOLED_ALIGNED_MEAN` | 25% (20v) | 11.00 | -8.31 dB | 19.54 | -3.41 dB | 195,014 | 14.87 |

## View-Gap vs. PSNR-Drop Correlations (`view_sparsity_gap_correlations.csv`)

| Object | Nerf (def) Spearman rho | Nerf (no_app) Spearman rho | Splatfacto Spearman rho |
| :--- | :---: | :---: | :---: |
| `box_1` | 0.0409 | 0.4841 | 0.0182 |
| `shoe_1` | 0.0548 | -- | -0.145 |
| `book_stack_1` | 0.1367 | 0.1958 | 0.6004 |
