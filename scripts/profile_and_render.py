"""Profile Nerfstudio checkpoints (VRAM, FPS, parameter/Gaussian counts) and export aligned renders.

Computes foreground-only PSNR, masked full-frame PSNR, unmasked raw PSNR, tight
bounding-box cropped SSIM (+/-10 px), full-frame masked AlexNet LPIPS, AND tight
bounding-box cropped AlexNet LPIPS (plus foreground area fraction) so full-frame
black-background LPIPS dilution is explicitly quantified.
"""
from __future__ import annotations

import os

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
import yaml

if not getattr(torch.load, "_cv3d_patched", False):
    _orig_torch_load = torch.load

    def _safe_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_torch_load(*args, **kwargs)

    _safe_torch_load._cv3d_patched = True  # type: ignore[attr-defined]
    torch.load = _safe_torch_load


def calculate_psnr(img1: torch.Tensor, img2: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    """Compute PSNR in dB over valid mask pixels (or entire image if mask is None)."""
    if mask is not None:
        valid = mask.bool()
        if valid.sum() == 0:
            return 0.0
        mse = torch.mean((img1[valid].float() - img2[valid].float()) ** 2).item()
    else:
        mse = torch.mean((img1.float() - img2.float()) ** 2).item()
    if mse <= 1e-10:
        return 100.0
    return float(-10.0 * np.log10(mse))


def calculate_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute RGB SSIM on uint8 [0, 255] arrays."""
    from skimage.metrics import structural_similarity as ssim

    h, w = img1.shape[:2]
    min_side = min(h, w)
    win_size = 7 if min_side >= 7 else (min_side if min_side % 2 == 1 else max(3, min_side - 1))
    return float(ssim(img1, img2, channel_axis=2, data_range=255, win_size=win_size))


def compute_fg_bbox(mask_bool: np.ndarray, pad: int = 10, min_size: int = 0) -> Tuple[int, int, int, int]:
    """Compute (y0, y1, x0, x1) foreground bounding box with +/-pad pixels and optional minimum side."""
    h, w = mask_bool.shape[:2]
    y_idx, x_idx = np.where(mask_bool)
    if len(y_idx) == 0:
        return 0, h, 0, w
    y0 = max(0, int(y_idx.min()) - pad)
    y1 = min(h, int(y_idx.max()) + 1 + pad)
    x0 = max(0, int(x_idx.min()) - pad)
    x1 = min(w, int(x_idx.max()) + 1 + pad)

    if min_size > 0:
        if (y1 - y0) < min_size and h >= min_size:
            deficit = min_size - (y1 - y0)
            y0 = max(0, y0 - deficit // 2)
            y1 = min(h, y0 + min_size)
            y0 = max(0, y1 - min_size)
        if (x1 - x0) < min_size and w >= min_size:
            deficit = min_size - (x1 - x0)
            x0 = max(0, x0 - deficit // 2)
            x1 = min(w, x0 + min_size)
            x0 = max(0, x1 - min_size)
    return y0, y1, x0, x1


def _pad_to_min_side(tensor: torch.Tensor, min_side: int) -> torch.Tensor:
    """Pad an [N, C, H, W] tensor on [-1, 1] with -1.0 (black) so H, W >= min_side."""
    h, w = int(tensor.shape[2]), int(tensor.shape[3])
    if h >= min_side and w >= min_side:
        return tensor
    return torch.nn.functional.pad(
        tensor, (0, max(0, min_side - w), 0, max(0, min_side - h)), value=-1.0
    )


def compute_lpips_pair(
    lpips_fn: Any,
    pred_masked: torch.Tensor,
    gt_masked: torch.Tensor,
    bbox: Tuple[int, int, int, int],
    min_alex_side: int = 64,
) -> Tuple[float, float]:
    """Compute (full_frame_lpips, bbox_cropped_lpips) from [H, W, 3] float tensors in [0, 1]."""
    p_full = (pred_masked.clamp(0, 1).permute(2, 0, 1).unsqueeze(0) * 2.0) - 1.0
    g_full = (gt_masked.clamp(0, 1).permute(2, 0, 1).unsqueeze(0) * 2.0) - 1.0
    full_val = float(
        lpips_fn(_pad_to_min_side(p_full, min_alex_side), _pad_to_min_side(g_full, min_alex_side)).item()
    )

    y0, y1, x0, x1 = bbox
    p_crop = _pad_to_min_side(p_full[:, :, y0:y1, x0:x1], min_alex_side)
    g_crop = _pad_to_min_side(g_full[:, :, y0:y1, x0:x1], min_alex_side)
    crop_val = float(lpips_fn(p_crop, g_crop).item())
    return full_val, crop_val


def _extract_model_complexity(pipeline: Any) -> Dict[str, Any]:
    """Return parameter count and Gaussian count (for splatfacto) plus latest checkpoint size."""
    model = pipeline.model
    num_params = int(sum(p.numel() for p in model.parameters()))
    num_gaussians = None
    if hasattr(model, "num_points"):
        try:
            num_gaussians = int(model.num_points)
        except Exception:
            num_gaussians = None
    elif hasattr(model, "means"):
        try:
            num_gaussians = int(model.means.shape[0])
        except Exception:
            num_gaussians = None
    return {"num_parameters": num_params, "num_gaussians": num_gaussians}


def _read_config_metadata(config_path: Path) -> Dict[str, Any]:
    """Read key run metadata from config.yml and its checkpoint directory."""
    meta: Dict[str, Any] = {
        "max_num_iterations": None,
        "method_name": None,
        "checkpoint_size_mb": None,
    }
    try:
        raw = yaml.unsafe_load(config_path.read_text(encoding="utf-8"))
        meta["max_num_iterations"] = getattr(raw, "max_num_iterations", None)
        meta["method_name"] = getattr(raw, "method_name", None)
    except Exception:
        pass
    ckpt_dir = config_path.parent / "nerfstudio_models"
    if ckpt_dir.is_dir():
        ckpts = sorted(ckpt_dir.glob("*.ckpt"), key=lambda p: p.stat().st_mtime)
        if ckpts:
            meta["checkpoint_size_mb"] = round(ckpts[-1].stat().st_size / (1024.0 * 1024.0), 2)
    return meta


def _build_config_patcher(
    config_path: Path,
    data_override: Path | None,
    load_dir_override: Path | None,
):
    """Build an eval_setup callback that fixes flattened Drive checkpoint paths and data paths."""
    ckpt_dir: Path | None = None
    if load_dir_override is not None:
        ckpt_dir = load_dir_override.resolve()
    else:
        local_models = config_path.parent / "nerfstudio_models"
        if local_models.is_dir():
            ckpt_dir = local_models.resolve()

    data_path = data_override.resolve() if data_override is not None else None

    def patch_config(cfg: Any) -> Any:
        if ckpt_dir is not None:
            cfg.load_dir = ckpt_dir
            # Path.__truediv__ returns the right-hand operand when absolute, keeping get_checkpoint_dir() at ckpt_dir.
            cfg.relative_model_dir = ckpt_dir
        if data_path is not None:
            cfg.data = data_path
            pipeline_cfg = getattr(cfg, "pipeline", None)
            dm_cfg = getattr(pipeline_cfg, "datamanager", None) if pipeline_cfg is not None else None
            if dm_cfg is not None:
                if hasattr(dm_cfg, "data"):
                    dm_cfg.data = data_path
                dp_cfg = getattr(dm_cfg, "dataparser", None)
                if dp_cfg is not None and hasattr(dp_cfg, "data"):
                    dp_cfg.data = data_path
        return cfg

    return patch_config


def main() -> None:
    from nerfstudio.utils.eval_utils import eval_setup

    parser = argparse.ArgumentParser(
        description="Profile Nerfstudio checkpoint (FPS, VRAM, params/Gaussians) and save aligned renders."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to config.yml")
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Override dataset transforms JSON / data path in config",
    )
    parser.add_argument(
        "--load-dir",
        type=Path,
        default=None,
        help="Override checkpoint directory (auto-detects <config.parent>/nerfstudio_models if flattened)",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Output JSON path")
    parser.add_argument("--render-dir", type=Path, default=None, help="Directory for aligned PNG renders")
    parser.add_argument(
        "--render-indices",
        default="0,5,10,15,20,25",
        help="Comma-separated test frame indices to export lossless renders for",
    )
    parser.add_argument("--warmup-frames", type=int, default=3)
    args = parser.parse_args()

    render_indices = {int(x.strip()) for x in args.render_indices.split(",") if x.strip()}
    cfg_meta = _read_config_metadata(args.config)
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
    complexity = _extract_model_complexity(pipeline)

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

    # Warmup GPU kernels before resetting peak VRAM and timing forward renders
    with torch.no_grad():
        for w_idx in range(min(args.warmup_frames, num_frames)):
            cam_w = dataset.cameras[w_idx : w_idx + 1].to(device)
            _ = pipeline.model.get_outputs_for_camera(cam_w)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    render_dir = args.render_dir or (args.config.parent / "profile_renders")
    render_dir.mkdir(parents=True, exist_ok=True)

    fg_psnrs, masked_psnrs, unmasked_psnrs, ssims = [], [], [], []
    lpips_vals, cropped_lpips_vals, fg_area_fracs, render_times = [], [], [], []
    per_frame: List[Dict[str, Any]] = []
    eval_h, eval_w = None, None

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
            dt = time.perf_counter() - t0
            render_times.append(dt)

            pred_rgb = outputs["rgb"].to(device).float()
            gt_rgb = batch["image"].to(device)
            if gt_rgb.dtype == torch.uint8 or gt_rgb.max() > 1.5:
                gt_rgb = gt_rgb.float() / 255.0
            else:
                gt_rgb = gt_rgb.float()

            eval_h, eval_w = int(gt_rgb.shape[0]), int(gt_rgb.shape[1])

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
            mask_np = mask_bool_np.astype(np.uint8) * 255
            fg_area = float(mask_bool_np.mean())
            fg_area_fracs.append(fg_area)

            y0, y1, x0, x1 = compute_fg_bbox(mask_bool_np, pad=10, min_size=0)
            ssim_val = calculate_ssim(pred_np[y0:y1, x0:x1], gt_np[y0:y1, x0:x1])

            lpips_val = None
            cropped_lpips_val = None
            if lpips_fn is not None:
                lpips_bbox = compute_fg_bbox(mask_bool_np, pad=10, min_size=64)
                lpips_val, cropped_lpips_val = compute_lpips_pair(
                    lpips_fn, pred_masked, gt_masked, lpips_bbox
                )
                lpips_vals.append(lpips_val)
                cropped_lpips_vals.append(cropped_lpips_val)

            fg_psnrs.append(fg_psnr)
            masked_psnrs.append(masked_full_psnr)
            unmasked_psnrs.append(unmasked_psnr)
            ssims.append(ssim_val)

            fname = ""
            if hasattr(dataset, "image_filenames") and i < len(dataset.image_filenames):
                fname = Path(str(dataset.image_filenames[i])).name

            per_frame.append(
                {
                    "frame_idx": i,
                    "filename": fname,
                    "fg_psnr": round(fg_psnr, 4),
                    "masked_psnr": round(masked_full_psnr, 4),
                    "unmasked_psnr": round(unmasked_psnr, 4),
                    "ssim": round(ssim_val, 4),
                    "lpips": round(lpips_val, 4) if lpips_val is not None else None,
                    "cropped_lpips": round(cropped_lpips_val, 4) if cropped_lpips_val is not None else None,
                    "fg_area_fraction": round(fg_area, 4),
                    "render_sec": round(dt, 5),
                }
            )

            if i in render_indices:
                pred_raw_np = (pred_rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                gt_raw_np = (gt_rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                cv2.imwrite(str(render_dir / f"frame_{i:04d}_gt_masked.png"), cv2.cvtColor(gt_np, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(render_dir / f"frame_{i:04d}_pred_masked.png"), cv2.cvtColor(pred_np, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(render_dir / f"frame_{i:04d}_gt_raw.png"), cv2.cvtColor(gt_raw_np, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(render_dir / f"frame_{i:04d}_pred_raw.png"), cv2.cvtColor(pred_raw_np, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(render_dir / f"frame_{i:04d}_mask.png"), mask_np)

    peak_alloc_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    peak_res_mb = (
        round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    mean_render_sec = float(np.mean(render_times))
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
        "efficiency": {
            "method_name": cfg_meta["method_name"],
            "max_num_iterations": cfg_meta["max_num_iterations"],
            "eval_height": eval_h,
            "eval_width": eval_w,
            "peak_eval_vram_allocated_mb": peak_alloc_mb,
            "peak_eval_vram_reserved_mb": peak_res_mb,
            "checkpoint_size_mb": cfg_meta["checkpoint_size_mb"],
            "num_parameters": complexity["num_parameters"],
            "num_gaussians": complexity["num_gaussians"],
        },
        "num_frames_evaluated": num_frames,
        "per_frame": per_frame,
    }

    out_path = args.output_json or (args.config.parent / "profile_eval_metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"FG PSNR={summary['metrics']['foreground_only_psnr_mean']} dB | "
        f"LPIPS(full/crop)={summary['metrics']['lpips_mean']}/{summary['metrics']['cropped_lpips_mean']} | "
        f"FPS={fps} | Eval VRAM={peak_alloc_mb} MB | "
        f"Gaussians={complexity['num_gaussians']} | Params={complexity['num_parameters']:,}"
    )


if __name__ == "__main__":
    main()
