"""Evaluate Nerfstudio models (nerfacto & splatfacto) with foreground masks, full/cropped LPIPS, and FPS."""
from __future__ import annotations

import os

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from profile_and_render import (  # noqa: E402
    _build_config_patcher,
    calculate_psnr,
    calculate_ssim,
    compute_fg_bbox,
    compute_lpips_pair,
)


def main() -> None:
    from nerfstudio.utils.eval_utils import eval_setup

    parser = argparse.ArgumentParser(
        description="Evaluate Nerfstudio checkpoint with foreground masking, full/cropped LPIPS, and FPS."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to config.yml")
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Optional override for dataset transforms JSON / data path in config",
    )
    parser.add_argument(
        "--load-dir",
        type=Path,
        default=None,
        help="Optional override for checkpoint directory (auto-detects <config.parent>/nerfstudio_models if flattened)",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Where to save metrics JSON")
    parser.add_argument("--save-renders", action="store_true", help="Save side-by-side comparison renders")
    parser.add_argument("--warmup-frames", type=int, default=3, help="GPU warmup frames before timing")
    args = parser.parse_args()

    patch_cfg = _build_config_patcher(args.config, args.data, args.load_dir)
    print(f"Loading pipeline from {args.config}...")
    _, pipeline, _, _ = eval_setup(
        args.config,
        eval_num_rays_per_chunk=None,
        test_mode="test",
        update_config_callback=patch_cfg,
    )
    pipeline.model.eval()
    device = pipeline.device

    lpips_fn = None
    try:
        import lpips

        lpips_fn = lpips.LPIPS(net="alex").to(device)
        lpips_fn.eval()
    except Exception:
        pass

    dataset = pipeline.datamanager.eval_dataset
    num_frames = len(dataset)
    if num_frames == 0:
        raise SystemExit("Evaluation dataset has 0 frames")
    print(f"Loaded evaluation dataset with {num_frames} held-out frames.")

    with torch.no_grad():
        for w_idx in range(min(args.warmup_frames, num_frames)):
            cam_w = dataset.cameras[w_idx : w_idx + 1].to(device)
            _ = pipeline.model.get_outputs_for_camera(cam_w)

    fg_psnrs, masked_psnrs, unmasked_psnrs, ssims = [], [], [], []
    lpips_vals, cropped_lpips_vals, fg_area_fracs, render_times = [], [], [], []
    render_dir = args.config.parent / "eval_masked_renders"
    if args.save_renders:
        render_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for i in range(num_frames):
            camera = dataset.cameras[i : i + 1].to(device)
            batch = dataset.get_data(i)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            outputs = pipeline.model.get_outputs_for_camera(camera)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            render_times.append(time.perf_counter() - t0)

            pred_rgb = outputs["rgb"].to(device).float()
            gt_rgb = batch["image"].to(device)
            if gt_rgb.dtype == torch.uint8 or gt_rgb.max() > 1.5:
                gt_rgb = gt_rgb.float() / 255.0
            else:
                gt_rgb = gt_rgb.float()

            if pred_rgb.shape[:2] != gt_rgb.shape[:2]:
                pred_rgb = (
                    torch.nn.functional.interpolate(
                        pred_rgb.permute(2, 0, 1).unsqueeze(0),
                        size=gt_rgb.shape[:2],
                        mode="bilinear",
                        align_corners=False,
                    )
                    .squeeze(0)
                    .permute(1, 2, 0)
                )

            if "mask" in batch and batch["mask"] is not None:
                mask = batch["mask"].to(device)
                if mask.ndim == 2:
                    mask = mask.unsqueeze(-1)
                if mask.shape[:2] != gt_rgb.shape[:2]:
                    mask = (
                        torch.nn.functional.interpolate(
                            mask.float().permute(2, 0, 1).unsqueeze(0),
                            size=gt_rgb.shape[:2],
                            mode="nearest",
                        )
                        .squeeze(0)
                        .permute(1, 2, 0)
                    )
            else:
                mask = torch.ones_like(gt_rgb[:, :, :1], dtype=torch.bool)

            mask_bool = mask > 0.5
            mask_3c = mask_bool.expand_as(gt_rgb)

            unmasked_psnr = calculate_psnr(pred_rgb, gt_rgb, None)
            fg_psnr = calculate_psnr(pred_rgb, gt_rgb, mask_3c)

            pred_masked = torch.where(mask_3c, pred_rgb, torch.zeros_like(pred_rgb))
            gt_masked = torch.where(mask_3c, gt_rgb, torch.zeros_like(gt_rgb))
            masked_full_psnr = calculate_psnr(pred_masked, gt_masked, None)

            pred_np = (pred_masked.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            gt_np = (gt_masked.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            mask_bool_np = mask_bool.squeeze().cpu().numpy().astype(bool)
            fg_area_fracs.append(float(mask_bool_np.mean()))

            y0, y1, x0, x1 = compute_fg_bbox(mask_bool_np, pad=10, min_size=0)
            ssim_val = calculate_ssim(pred_np[y0:y1, x0:x1], gt_np[y0:y1, x0:x1])

            if lpips_fn is not None:
                lpips_bbox = compute_fg_bbox(mask_bool_np, pad=10, min_size=64)
                full_lp, crop_lp = compute_lpips_pair(lpips_fn, pred_masked, gt_masked, lpips_bbox)
                lpips_vals.append(full_lp)
                cropped_lpips_vals.append(crop_lp)

            fg_psnrs.append(fg_psnr)
            masked_psnrs.append(masked_full_psnr)
            unmasked_psnrs.append(unmasked_psnr)
            ssims.append(ssim_val)

            if args.save_renders and i < 5:
                side_by_side = np.hstack(
                    [
                        cv2.cvtColor(gt_np, cv2.COLOR_RGB2BGR),
                        cv2.cvtColor(pred_np, cv2.COLOR_RGB2BGR),
                    ]
                )
                cv2.imwrite(str(render_dir / f"compare_frame_{i:04d}.jpg"), side_by_side)

    mean_render_sec = float(np.mean(render_times)) if render_times else 1.0
    fps = round(1.0 / max(1e-6, mean_render_sec), 2)

    summary = {
        "metrics": {
            "foreground_only_psnr_mean": round(float(np.mean(fg_psnrs)), 2),
            "masked_full_psnr_mean": round(float(np.mean(masked_psnrs)), 2),
            "unmasked_raw_psnr_mean": round(float(np.mean(unmasked_psnrs)), 2),
            "ssim_mean": round(float(np.mean(ssims)), 4),
            "lpips_mean": round(float(np.mean(lpips_vals)), 4) if lpips_vals else None,
            "cropped_lpips_mean": round(float(np.mean(cropped_lpips_vals)), 4) if cropped_lpips_vals else None,
            "fg_area_fraction_mean": round(float(np.mean(fg_area_fracs)), 4) if fg_area_fracs else None,
            "render_fps": fps,
            "ms_per_frame": round(mean_render_sec * 1000.0, 2),
        },
        "num_frames_evaluated": num_frames,
    }

    print(
        f"FG PSNR: {summary['metrics']['foreground_only_psnr_mean']} dB | "
        f"Masked PSNR: {summary['metrics']['masked_full_psnr_mean']} dB | "
        f"SSIM: {summary['metrics']['ssim_mean']} | "
        f"LPIPS (full/crop): {summary['metrics']['lpips_mean']}/{summary['metrics']['cropped_lpips_mean']} | "
        f"FPS: {fps}"
    )
    out_path = args.output_json or (args.config.parent / "masked_eval_metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
