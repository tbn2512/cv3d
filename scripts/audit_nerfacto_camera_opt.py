"""Audit Nerfacto camera_optimizer pose drift, 2D render misalignment, and ablation comparisons."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def parse_config_summary(config_path: Path) -> Dict[str, Any]:
    """Extract method_name, max_num_iterations, camera_optimizer mode, and appearance setting from config.yml."""
    summary: Dict[str, Any] = {
        "config_path": str(config_path),
        "method_name": None,
        "max_num_iterations": None,
        "camera_optimizer_mode": None,
        "use_appearance_embedding": None,
    }
    if not config_path.is_file():
        return summary

    text = config_path.read_text(encoding="utf-8", errors="replace")

    # Safe regex extraction works even when nerfstudio is not installed locally
    m_method = re.search(r"(?m)^method_name:\s*['\"]?([A-Za-z0-9_-]+)['\"]?\s*$", text)
    if m_method:
        summary["method_name"] = m_method.group(1)

    m_iters = re.search(r"(?m)^max_num_iterations:\s*(\d+)\s*$", text)
    if m_iters:
        summary["max_num_iterations"] = int(m_iters.group(1))

    m_cam_block = re.search(
        r"(?ms)^\s*camera_optimizer:\s*.*?^\s+mode:\s*['\"]?(off|SO3xR3|SE3)['\"]?\s*$",
        text,
    )
    if m_cam_block:
        summary["camera_optimizer_mode"] = m_cam_block.group(1)
    else:
        m_cam_inline = re.search(r"camera_optimizer:[^\n]*mode:\s*['\"]?(off|SO3xR3|SE3)['\"]?", text)
        if m_cam_inline:
            summary["camera_optimizer_mode"] = m_cam_inline.group(1)

    m_app = re.search(r"(?m)^\s*use_appearance_embedding:\s*(true|false|True|False)\s*$", text)
    if m_app:
        summary["use_appearance_embedding"] = m_app.group(1).lower() == "true"

    # Optional enrichment via yaml.unsafe_load when nerfstudio classes are importable
    try:
        import yaml

        raw = yaml.unsafe_load(text)
        if summary["method_name"] is None:
            summary["method_name"] = getattr(raw, "method_name", None)
        if summary["max_num_iterations"] is None:
            summary["max_num_iterations"] = getattr(raw, "max_num_iterations", None)
        model_cfg = getattr(getattr(raw, "pipeline", None), "model", None)
        if model_cfg is not None:
            if summary["camera_optimizer_mode"] is None and hasattr(model_cfg, "camera_optimizer"):
                summary["camera_optimizer_mode"] = getattr(model_cfg.camera_optimizer, "mode", None)
            if summary["use_appearance_embedding"] is None and hasattr(model_cfg, "use_appearance_embedding"):
                summary["use_appearance_embedding"] = getattr(model_cfg, "use_appearance_embedding", None)
    except Exception:
        pass

    return summary


def _find_pose_adjustment_tensor(obj: Any, prefix: str = "") -> Optional[Tuple[str, torch.Tensor]]:
    """Recursively locate a tensor parameter ending with 'camera_optimizer.pose_adjustment'."""
    if isinstance(obj, dict):
        # Direct key check first
        for k, v in obj.items():
            key_str = f"{prefix}.{k}" if prefix else str(k)
            if str(k).endswith("camera_optimizer.pose_adjustment") and torch.is_tensor(v):
                return key_str, v
        for k, v in obj.items():
            key_str = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                found = _find_pose_adjustment_tensor(v, key_str)
                if found is not None:
                    return found
    return None


def inspect_checkpoint_pose_drift(
    ckpt_path: Path,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Measure learned camera_optimizer pose adjustments (translation and SO(3) rotation) in a Nerfstudio checkpoint."""
    result: Dict[str, Any] = {
        "ckpt_path": str(ckpt_path),
        "has_pose_adjustment": False,
        "pose_adjustment_key": None,
        "num_train_cameras": 0,
        "trans_norm_mean": 0.0,
        "trans_norm_median": 0.0,
        "trans_norm_max": 0.0,
        "global_trans_shift_norm": 0.0,
        "rot_deg_mean": 0.0,
        "rot_deg_median": 0.0,
        "rot_deg_max": 0.0,
        "global_rot_shift_deg": 0.0,
    }
    if config_path is not None:
        result.update(parse_config_summary(config_path))

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    found = None
    if isinstance(ckpt, dict):
        if "pipeline" in ckpt and isinstance(ckpt["pipeline"], dict):
            found = _find_pose_adjustment_tensor(ckpt["pipeline"], "pipeline")
        if found is None:
            found = _find_pose_adjustment_tensor(ckpt)

    if found is None:
        return result

    key_name, tensor = found
    arr = tensor.detach().cpu().to(torch.float64).numpy()
    if arr.ndim != 2 or arr.shape[1] != 6 or arr.shape[0] == 0:
        result["pose_adjustment_key"] = key_name
        return result

    # Nerfstudio exp_map_SO3xR3 / exp_map_SE3 tangent vector: [:, :3] trans, [:, 3:] so(3) axis-angle (rad)
    trans = arr[:, :3]
    rot = arr[:, 3:]

    t_norms = np.linalg.norm(trans, axis=1)
    r_deg = np.degrees(np.linalg.norm(rot, axis=1))

    result.update(
        {
            "has_pose_adjustment": True,
            "pose_adjustment_key": key_name,
            "num_train_cameras": int(arr.shape[0]),
            "trans_norm_mean": float(np.mean(t_norms)),
            "trans_norm_median": float(np.median(t_norms)),
            "trans_norm_max": float(np.max(t_norms)),
            "global_trans_shift_norm": float(np.linalg.norm(trans.mean(axis=0))),
            "rot_deg_mean": float(np.mean(r_deg)),
            "rot_deg_median": float(np.median(r_deg)),
            "rot_deg_max": float(np.max(r_deg)),
            "global_rot_shift_deg": float(np.degrees(np.linalg.norm(rot.mean(axis=0)))),
        }
    )
    return result


def _load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _fg_bbox(mask_bool: np.ndarray, pad_frac: float = 0.10) -> Tuple[int, int, int, int]:
    h, w = mask_bool.shape[:2]
    ys, xs = np.where(mask_bool)
    if len(ys) == 0:
        return 0, 0, w, h
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    pad_y = max(4, int((y1 - y0) * pad_frac))
    pad_x = max(4, int((x1 - x0) * pad_frac))
    return (
        max(0, x0 - pad_x),
        max(0, y0 - pad_y),
        min(w, x1 + pad_x),
        min(h, y1 + pad_y),
    )


def _calc_fg_psnr(pred_rgb: np.ndarray, gt_rgb: np.ndarray, mask_bool: np.ndarray) -> float:
    if not np.any(mask_bool):
        return 0.0
    diff = (pred_rgb[mask_bool].astype(np.float64) / 255.0) - (
        gt_rgb[mask_bool].astype(np.float64) / 255.0
    )
    mse = float(np.mean(diff * diff))
    if mse <= 1e-10:
        return 100.0
    return float(-10.0 * np.log10(mse))


def _grad_mag(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def _discover_render_frames(render_dir: Path) -> List[Tuple[int, str, np.ndarray, np.ndarray, np.ndarray]]:
    """Discover (frame_idx, label, gt_rgb, pred_rgb, mask_bool) from profile_and_render or eval_masked_metrics layouts."""
    if not render_dir.is_dir():
        raise FileNotFoundError(f"Render directory not found: {render_dir}")

    # Layout A: frame_XXXX_gt_masked.png / frame_XXXX_pred_masked.png / frame_XXXX_mask.png
    gt_files = sorted(render_dir.glob("frame_*_gt_masked.png"))
    if gt_files:
        frames = []
        for gt_p in gt_files:
            m = re.match(r"frame_(\d+)_gt_masked\.png$", gt_p.name)
            if not m:
                continue
            fidx = int(m.group(1))
            tag = f"frame_{fidx:04d}"
            pred_p = render_dir / f"{tag}_pred_masked.png"
            if not pred_p.is_file():
                continue
            mask_p = render_dir / f"{tag}_mask.png"
            gt = _load_rgb(gt_p)
            pred = _load_rgb(pred_p)
            if mask_p.is_file():
                mask_u8 = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
                mask_bool = mask_u8 > 127
            else:
                mask_bool = np.max(gt, axis=2) > 5
            frames.append((fidx, tag, gt, pred, mask_bool))
        if frames:
            return frames

    # Layout B: compare_frame_XXXX.jpg (horizontal split [gt | pred])
    cmp_files = sorted(render_dir.glob("compare_frame_*.jpg"))
    if cmp_files:
        frames = []
        for cmp_p in cmp_files:
            m = re.match(r"compare_frame_(\d+)\.jpg$", cmp_p.name)
            if not m:
                continue
            fidx = int(m.group(1))
            joined = _load_rgb(cmp_p)
            half_w = joined.shape[1] // 2
            gt = joined[:, :half_w]
            pred = joined[:, half_w : half_w * 2]
            mask_bool = np.max(gt, axis=2) > 5
            frames.append((fidx, f"frame_{fidx:04d}", gt, pred, mask_bool))
        if frames:
            return frames

    raise FileNotFoundError(
        f"No frame_*_gt_masked.png or compare_frame_*.jpg pairs found in {render_dir}"
    )


def _warp_pred_to_gt(pred_crop: np.ndarray, shift_x: float, shift_y: float) -> np.ndarray:
    """Shift pred_crop by (-shift_x, -shift_y) to align a pred shifted by (+shift_x, +shift_y) back to GT."""
    h, w = pred_crop.shape[:2]
    mat = np.array([[1.0, 0.0, -shift_x], [0.0, 1.0, -shift_y]], dtype=np.float32)
    return cv2.warpAffine(
        pred_crop,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def _estimate_pred_shift_px(
    gt_crop: np.ndarray,
    pred_crop: np.ndarray,
    mask_crop: np.ndarray,
) -> Tuple[float, float, float, np.ndarray]:
    """Estimate (dx, dy) of pred relative to gt via Hann-windowed gradient phase correlation.

    Returns (dx_px, dy_px, response, aligned_pred_crop).
    """
    h, w = gt_crop.shape[:2]
    gt_g = _grad_mag(gt_crop).astype(np.float64)
    pr_g = _grad_mag(pred_crop).astype(np.float64)
    if h >= 8 and w >= 8:
        win = cv2.createHanningWindow((w, h), cv2.CV_64F)
        (sx, sy), response = cv2.phaseCorrelate(gt_g, pr_g, window=win)
    else:
        (sx, sy), response = (0.0, 0.0), 0.0

    # Verify sign empirically so pred_aligned always moves onto gt_crop
    cand_neg = _warp_pred_to_gt(pred_crop, sx, sy)
    cand_pos = _warp_pred_to_gt(pred_crop, -sx, -sy)
    psnr_neg = _calc_fg_psnr(cand_neg, gt_crop, mask_crop)
    psnr_pos = _calc_fg_psnr(cand_pos, gt_crop, mask_crop)
    if psnr_neg >= psnr_pos:
        return float(sx), float(sy), float(response), cand_neg
    return float(-sx), float(-sy), float(response), cand_pos


def _resize_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h == target_h:
        return img
    new_w = max(1, int(round(w * target_h / float(h))))
    return cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)


def _annotate_grid_rows(
    rows: List[Tuple[List[np.ndarray], List[str]]],
    target_h: int = 400,
    pad: int = 12,
    header_h: int = 38,
) -> Image.Image:
    row_imgs: List[Image.Image] = []
    max_w = 0
    for panels, titles in rows:
        resized = [_resize_to_height(p, target_h) for p in panels]
        row_w = sum(im.shape[1] for im in resized) + pad * (len(resized) + 1)
        row_h = target_h + header_h + pad
        canvas = Image.new("RGB", (row_w, row_h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except Exception:
            font = ImageFont.load_default()
        x = pad
        for im, title in zip(resized, titles):
            canvas.paste(Image.fromarray(im), (x, header_h))
            draw.text((x + 4, 8), title, fill=(15, 15, 15), font=font)
            x += im.shape[1] + pad
        row_imgs.append(canvas)
        max_w = max(max_w, row_w)

    total_h = sum(r.height for r in row_imgs) + pad
    full_canvas = Image.new("RGB", (max_w, total_h), (255, 255, 255))
    y = 0
    for r in row_imgs:
        full_canvas.paste(r, (0, y))
        y += r.height
    return full_canvas


def _error_heatmap(gt_crop: np.ndarray, pred_crop: np.ndarray, mask_crop: np.ndarray) -> np.ndarray:
    diff = np.mean(np.abs(gt_crop.astype(np.float32) - pred_crop.astype(np.float32)), axis=2)
    scaled = np.clip(diff * 4.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb[~mask_crop] = 0
    return rgb


def _edge_overlay(gt_crop: np.ndarray, pred_crop: np.ndarray) -> np.ndarray:
    """Create RGB edge-alignment diagnostic (Red = GT edges, Green = Pred edges, Yellow = aligned)."""
    g_gt = _grad_mag(gt_crop)
    g_pr = _grad_mag(pred_crop)
    scale = max(float(np.percentile(g_gt, 99.0)), float(np.percentile(g_pr, 99.0)), 1.0)
    r_ch = np.clip((g_gt / scale) * 255.0, 0, 255).astype(np.uint8)
    g_ch = np.clip((g_pr / scale) * 255.0, 0, 255).astype(np.uint8)
    b_ch = np.zeros_like(r_ch)
    return np.stack([r_ch, g_ch, b_ch], axis=2)


def measure_render_misalignment(
    render_dir: Path,
    overlay_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Measure 2D pixel shift, PSNR gain from 2D alignment, and foreground brightness bias across rendered frames."""
    frames = _discover_render_frames(render_dir)
    per_frame: List[Dict[str, Any]] = []
    kernel = np.ones((5, 5), dtype=np.uint8)
    first_overlay_data = None

    for fidx, tag, gt, pred, mask_bool in frames:
        x0, y0, x1, y1 = _fg_bbox(mask_bool, pad_frac=0.10)
        gt_c = gt[y0:y1, x0:x1]
        pred_c = pred[y0:y1, x0:x1]
        mask_c = mask_bool[y0:y1, x0:x1]

        raw_fg_psnr = _calc_fg_psnr(pred_c, gt_c, mask_c)
        dx_px, dy_px, resp, pred_aligned = _estimate_pred_shift_px(gt_c, pred_c, mask_c)
        shift_mag_px = float(np.hypot(dx_px, dy_px))

        eroded = cv2.erode(mask_c.astype(np.uint8), kernel, iterations=1) > 0
        eval_mask = eroded if np.sum(eroded) >= 50 else mask_c
        aligned_fg_psnr = _calc_fg_psnr(pred_aligned, gt_c, eval_mask)
        psnr_gain = aligned_fg_psnr - raw_fg_psnr

        if np.any(mask_c):
            gt_fg = gt_c[mask_c].astype(np.float64)
            pr_fg = pred_c[mask_c].astype(np.float64)
            rgb_bias = (pr_fg.mean(axis=0) - gt_fg.mean(axis=0)).tolist()
            brightness_diff = float(pr_fg.mean() - gt_fg.mean())
        else:
            rgb_bias = [0.0, 0.0, 0.0]
            brightness_diff = 0.0

        rec = {
            "frame_idx": fidx,
            "label": tag,
            "dx_px": round(dx_px, 3),
            "dy_px": round(dy_px, 3),
            "shift_mag_px": round(shift_mag_px, 3),
            "phase_corr_response": round(resp, 4),
            "raw_fg_psnr": round(raw_fg_psnr, 3),
            "shift_aligned_fg_psnr": round(aligned_fg_psnr, 3),
            "psnr_gain_from_2d_align_db": round(psnr_gain, 3),
            "mean_brightness_diff": round(brightness_diff, 3),
            "rgb_bias": [round(v, 3) for v in rgb_bias],
        }
        per_frame.append(rec)

        if first_overlay_data is None:
            first_overlay_data = (gt_c, pred_c, mask_c, rec)

    if overlay_out is not None and first_overlay_data is not None:
        gt_c, pred_c, mask_c, rec = first_overlay_data
        edge_ov = _edge_overlay(gt_c, pred_c)
        err_map = _error_heatmap(gt_c, pred_c, mask_c)
        panels = [gt_c, pred_c, edge_ov, err_map]
        titles = [
            f"Ground Truth ({rec['label']})",
            f"Pred (raw FG PSNR {rec['raw_fg_psnr']:.2f} dB)",
            f"Edges R=GT G=Pred (shift {rec['dx_px']:+.1f}, {rec['dy_px']:+.1f} px)",
            f"|GT - Pred| x4 (aligned {rec['shift_aligned_fg_psnr']:.2f} dB)",
        ]
        canvas = _annotate_grid_rows([(panels, titles)], target_h=440)
        overlay_out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(overlay_out, dpi=(300, 300))

    shifts = [r["shift_mag_px"] for r in per_frame]
    dxs = [r["dx_px"] for r in per_frame]
    dys = [r["dy_px"] for r in per_frame]
    raws = [r["raw_fg_psnr"] for r in per_frame]
    aligneds = [r["shift_aligned_fg_psnr"] for r in per_frame]
    gains = [r["psnr_gain_from_2d_align_db"] for r in per_frame]
    b_diffs = [r["mean_brightness_diff"] for r in per_frame]

    return {
        "render_dir": str(render_dir),
        "num_frames": len(per_frame),
        "dx_px_mean": round(float(np.mean(dxs)), 3),
        "dy_px_mean": round(float(np.mean(dys)), 3),
        "shift_mag_px_mean": round(float(np.mean(shifts)), 3),
        "shift_mag_px_median": round(float(np.median(shifts)), 3),
        "shift_mag_px_max": round(float(np.max(shifts)), 3),
        "raw_fg_psnr_mean": round(float(np.mean(raws)), 3),
        "shift_aligned_fg_psnr_mean": round(float(np.mean(aligneds)), 3),
        "psnr_gain_from_2d_align_db_mean": round(float(np.mean(gains)), 3),
        "psnr_gain_from_2d_align_db_max": round(float(np.max(gains)), 3),
        "mean_brightness_diff": round(float(np.mean(b_diffs)), 3),
        "per_frame": per_frame,
    }


def _lookup_metric(json_path: Optional[Path], frame_idx: int) -> str:
    if json_path is None or not json_path.is_file():
        return ""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    for fr in data.get("per_frame", []):
        if int(fr.get("frame_idx", -1)) == frame_idx:
            return f"({fr['fg_psnr']:.2f} dB / SSIM {fr['ssim']:.3f})"
    m = data.get("metrics", {})
    if "foreground_only_psnr_mean" in m:
        return f"(mean {m['foreground_only_psnr_mean']:.2f} dB)"
    return ""


def _load_frame_from_dir(render_dir: Path, frame_idx: int) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    tag = f"frame_{frame_idx:04d}"
    gt_p = render_dir / f"{tag}_gt_masked.png"
    pred_p = render_dir / f"{tag}_pred_masked.png"
    mask_p = render_dir / f"{tag}_mask.png"
    if gt_p.is_file() and pred_p.is_file():
        gt = _load_rgb(gt_p)
        pred = _load_rgb(pred_p)
        mask_bool = (
            cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE) > 127
            if mask_p.is_file()
            else (np.max(gt, axis=2) > 5)
        )
        return gt, pred, mask_bool

    cmp_p = render_dir / f"compare_frame_{frame_idx:04d}.jpg"
    if cmp_p.is_file():
        joined = _load_rgb(cmp_p)
        half_w = joined.shape[1] // 2
        gt = joined[:, :half_w]
        pred = joined[:, half_w : half_w * 2]
        return gt, pred, (np.max(gt, axis=2) > 5)

    raise FileNotFoundError(f"Could not find {tag} or compare_frame_{frame_idx:04d} in {render_dir}")


def build_ablation_comparison_grid(
    gt_dir: Path,
    nerf_on_dir: Path,
    nerf_off_dir: Path,
    splat_dir: Path,
    frame_idx: int,
    output_image: Path,
    nerf_on_json: Optional[Path] = None,
    nerf_off_json: Optional[Path] = None,
    splat_json: Optional[Path] = None,
) -> Path:
    """Create a 2-row comparison grid: GT | Nerfacto(SO3xR3) | Nerfacto(off) | Splatfacto(off) and error maps."""
    gt, _, mask_bool = _load_frame_from_dir(gt_dir, frame_idx)
    _, nerf_on, _ = _load_frame_from_dir(nerf_on_dir, frame_idx)
    _, nerf_off, _ = _load_frame_from_dir(nerf_off_dir, frame_idx)
    _, splat, _ = _load_frame_from_dir(splat_dir, frame_idx)

    if mask_bool is None:
        mask_bool = np.max(gt, axis=2) > 5

    x0, y0, x1, y1 = _fg_bbox(mask_bool, pad_frac=0.08)
    gt_c = gt[y0:y1, x0:x1]
    on_c = nerf_on[y0:y1, x0:x1]
    off_c = nerf_off[y0:y1, x0:x1]
    sp_c = splat[y0:y1, x0:x1]
    m_c = mask_bool[y0:y1, x0:x1]

    err_on = _error_heatmap(gt_c, on_c, m_c)
    err_off = _error_heatmap(gt_c, off_c, m_c)
    err_sp = _error_heatmap(gt_c, sp_c, m_c)
    edge_on = _edge_overlay(gt_c, on_c)

    psnr_on = _calc_fg_psnr(on_c, gt_c, m_c)
    psnr_off = _calc_fg_psnr(off_c, gt_c, m_c)
    psnr_sp = _calc_fg_psnr(sp_c, gt_c, m_c)

    row1_panels = [gt_c, on_c, off_c, sp_c]
    row1_titles = [
        f"Ground Truth (frame {frame_idx})",
        f"Nerfacto SO3xR3 {_lookup_metric(nerf_on_json, frame_idx) or f'({psnr_on:.2f} dB)'}",
        f"Nerfacto cam_opt=off {_lookup_metric(nerf_off_json, frame_idx) or f'({psnr_off:.2f} dB)'}",
        f"Splatfacto off {_lookup_metric(splat_json, frame_idx) or f'({psnr_sp:.2f} dB)'}",
    ]
    row2_panels = [edge_on, err_on, err_off, err_sp]
    row2_titles = [
        f"Edges SO3xR3 (dPSNR {psnr_off - psnr_on:+.2f} dB)",
        "|GT - Nerfacto SO3xR3| x4",
        "|GT - Nerfacto cam_opt=off| x4",
        "|GT - Splatfacto off| x4",
    ]

    canvas = _annotate_grid_rows([(row1_panels, row1_titles), (row2_panels, row2_titles)], target_h=400)
    output_image.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_image, dpi=(300, 300))
    return output_image


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit Nerfacto camera_optimizer pose drift, 2D render misalignment, and ablation grids."
    )
    parser.add_argument("--compare-ablation", action="store_true", help="Build 4-way ablation comparison grid.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yml")
    parser.add_argument("--ckpt", type=Path, default=None, help="Path to checkpoint .ckpt")
    parser.add_argument("--render-dir", type=Path, default=None, help="Directory with rendered GT/Pred frames")
    parser.add_argument("--output-json", type=Path, default=None, help="Where to save JSON audit report")
    parser.add_argument("--overlay-out", type=Path, default=None, help="Where to save 4-panel edge overlay PNG")

    # Ablation comparison grid arguments
    parser.add_argument("--gt-dir", type=Path, default=None)
    parser.add_argument("--nerf-on-dir", type=Path, default=None)
    parser.add_argument("--nerf-off-dir", type=Path, default=None)
    parser.add_argument("--splat-dir", type=Path, default=None)
    parser.add_argument("--nerf-on-json", type=Path, default=None)
    parser.add_argument("--nerf-off-json", type=Path, default=None)
    parser.add_argument("--splat-json", type=Path, default=None)
    parser.add_argument("--frame-idx", type=int, default=0)
    parser.add_argument("--output-image", type=Path, default=None)
    args = parser.parse_args()

    if args.compare_ablation:
        missing = [
            name
            for name, val in (
                ("--gt-dir", args.gt_dir),
                ("--nerf-on-dir", args.nerf_on_dir),
                ("--nerf-off-dir", args.nerf_off_dir),
                ("--splat-dir", args.splat_dir),
                ("--output-image", args.output_image),
            )
            if val is None
        ]
        if missing:
            raise SystemExit(f"Missing required arguments for --compare-ablation: {', '.join(missing)}")
        out = build_ablation_comparison_grid(
            gt_dir=args.gt_dir,
            nerf_on_dir=args.nerf_on_dir,
            nerf_off_dir=args.nerf_off_dir,
            splat_dir=args.splat_dir,
            frame_idx=args.frame_idx,
            output_image=args.output_image,
            nerf_on_json=args.nerf_on_json,
            nerf_off_json=args.nerf_off_json,
            splat_json=args.splat_json,
        )
        print(f"Saved ablation comparison grid: {out}")
        return

    report: Dict[str, Any] = {}
    if args.config is not None:
        report["config"] = parse_config_summary(args.config)
    if args.ckpt is not None:
        report["pose_drift"] = inspect_checkpoint_pose_drift(args.ckpt, args.config)
    if args.render_dir is not None:
        report["render_misalignment"] = measure_render_misalignment(args.render_dir, args.overlay_out)

    if not report:
        raise SystemExit("Provide at least one of --config, --ckpt, or --render-dir (or use --compare-ablation).")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
