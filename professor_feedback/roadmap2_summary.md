# Roadmap 2 Ingested GPU Results & Demo Summary

Ready-to-paste metrics for updating `CVD3_report.docx` and verifying `demo/viewer/index.html`.

### Priority #1: `rejection_sample_mask=True` Ablation (`rejection_mask_ablation.csv`)

| object_id | experiment | mask_training_mode | wall_clock_sec | fg_psnr | masked_psnr | ssim | lpips_full | lpips_cropped | fg_area_fraction | render_fps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| box_1 | orbit_050 | full_scene_bg | 521.86 | 24.02 | 30.62 | 0.6637 | 0.0879 | 0.2749 | 0.2244 | 0.22 |
| box_1 | orbit_050 | composited_black_bg | 512.56 | 19.26 | 25.86 | 0.6128 | 0.1167 | 0.3903 | 0.2244 | 0.22 |
| box_1 | orbit_100 | full_scene_bg | 498.46 | 24.24 | 30.83 | 0.6715 | 0.0865 | 0.2735 | 0.2244 | 0.22 |

### Priority #2A: Train-Only COLMAP (`nerfacto no_app`) (`train_only_colmap_no_app.csv`)

| object_id | protocol | method | wall_clock_sec | fg_psnr | ssim | lpips_full | lpips_cropped | render_fps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| box_1 | train_only_colmap | nerfacto_no_app | 582.92 | 16.5 | 0.59 | 0.1216 | 0.4031 | 0.21 |

### Priority #2B: Full vs. Bbox-Cropped AlexNet LPIPS Backfill (`cropped_lpips_all.csv`)

| object_id | experiment | method | num_frames | fg_psnr_mean | masked_psnr_mean | ssim_mean | full_lpips_mean | cropped_lpips_mean | lpips_dilution_ratio | fg_area_fraction_mean | bg_area_fraction_mean | bg_nonblack_fraction_mean | source_suite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| book_stack_1 | blur_heavy_100 | nerfacto | 6 | 20.01 | 25.4 | 0.7813 | 0.0887 | 0.2036 | 2.295 | 0.2899 | 0.7101 | 0.9946 | nerfacto_no_app |
| book_stack_1 | blur_moderate_100 | nerfacto | 6 | 20.22 | 25.61 | 0.785 | 0.0886 | 0.2017 | 2.277 | 0.2899 | 0.7101 | 0.9954 | nerfacto_no_app |
| book_stack_1 | orbit_025 | nerfacto | 6 | 9.91 | 15.3 | 0.5218 | 0.2196 | 0.5043 | 2.296 | 0.2899 | 0.7101 | 0.9981 | nerfacto_no_app |
| book_stack_1 | orbit_050 | nerfacto | 6 | 10.93 | 16.32 | 0.5423 | 0.2133 | 0.4941 | 2.316 | 0.2899 | 0.7101 | 0.9987 | nerfacto_no_app |
| book_stack_1 | orbit_100 | nerfacto | 6 | 19.21 | 24.6 | 0.7794 | 0.0737 | 0.1658 | 2.25 | 0.2899 | 0.7101 | 0.9988 | nerfacto_no_app |
| book_stack_1 | spiral_100 | nerfacto | 6 | 20.22 | 25.62 | 0.7945 | 0.0753 | 0.1691 | 2.246 | 0.2899 | 0.7101 | 0.9991 | nerfacto_no_app |
| box_1 | blur_heavy_100 | nerfacto | 6 | 18.52 | 25.09 | 0.5757 | 0.1348 | 0.409 | 3.034 | 0.2284 | 0.7716 | 0.9962 | nerfacto_no_app |
| box_1 | blur_moderate_100 | nerfacto | 6 | 21.04 | 27.62 | 0.5962 | 0.1084 | 0.3462 | 3.194 | 0.2284 | 0.7716 | 0.9899 | nerfacto_no_app |
| box_1 | orbit_025 | nerfacto | 6 | 11.77 | 18.34 | 0.4321 | 0.1539 | 0.4813 | 3.127 | 0.2284 | 0.7716 | 0.9935 | nerfacto_no_app |
| box_1 | orbit_050 | nerfacto | 6 | 12.02 | 18.59 | 0.4449 | 0.1744 | 0.5358 | 3.072 | 0.2284 | 0.7716 | 0.994 | nerfacto_no_app |
| box_1 | orbit_100 | nerfacto | 6 | 19.42 | 26.0 | 0.6196 | 0.1029 | 0.3412 | 3.316 | 0.2284 | 0.7716 | 0.9984 | nerfacto_no_app |
| box_1 | spiral_100 | nerfacto | 6 | 18.45 | 25.02 | 0.5661 | 0.1188 | 0.3471 | 2.922 | 0.2284 | 0.7716 | 0.999 | nerfacto_no_app |
| shoe_1 | blur_heavy_100 | nerfacto | 6 | 16.16 | 21.83 | 0.7661 | 0.1482 | 0.2725 | 1.839 | 0.2779 | 0.7221 | 0.9825 | nerfacto_no_app |
| shoe_1 | blur_moderate_100 | nerfacto | 6 | 16.59 | 22.26 | 0.7734 | 0.1349 | 0.2496 | 1.85 | 0.2779 | 0.7221 | 0.9911 | nerfacto_no_app |

## Ingested Media & 3D Assets
- **Videos (`demo/videos/`):** turntable_box_1_orbit_050_unmasked.gif, turntable_box_1_orbit_050_unmasked.mp4, turntable_box_1_orbit_100_unmasked.gif, turntable_box_1_orbit_100_unmasked.mp4
- **3D Assets (`demo/assets/`):** book_stack_1_orbit_100_splatfacto.ply, book_stack_1_orbit_100_splatfacto.splat, box_1_orbit_100_splatfacto.ply, box_1_orbit_100_splatfacto.splat
- **Figures (`professor_feedback/ieee_bundle/`):** None in bundle
