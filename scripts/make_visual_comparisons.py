"""Build 300-DPI IEEE-ready qualitative visual comparisons (GT vs Nerfacto vs Splatfacto)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _fg_bbox(mask_gray: np.ndarray, pad_frac: float = 0.08) -> Tuple[int, int, int, int]:
    h, w = mask_gray.shape[:2]
    ys, xs = np.where(mask_gray > 127)
    if len(ys) == 0:
        return 0, 0, w, h
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    pad_y = int((y1 - y0) * pad_frac)
    pad_x = int((x1 - x0) * pad_frac)
    return (
        max(0, x0 - pad_x),
        max(0, y0 - pad_y),
        min(w, x1 + pad_x),
        min(h, y1 + pad_y),
    )


def _auto_detail_patch(gt_crop: np.ndarray, mask_crop: np.ndarray, patch_frac: float = 0.30) -> Tuple[int, int, int, int]:
    """Select the high-frequency foreground sub-patch with highest Sobel gradient energy."""
    h, w = gt_crop.shape[:2]
    pw = max(32, int(w * patch_frac))
    ph = max(32, int(h * patch_frac))
    gray = cv2.cvtColor(gt_crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy) * (mask_crop > 127).astype(np.float32)

    integral = cv2.integral(grad)
    best_score = -1.0
    best_box = (0, 0, pw, ph)
    step = max(4, min(pw, ph) // 8)
    for y in range(0, max(1, h - ph + 1), step):
        for x in range(0, max(1, w - pw + 1), step):
            s = integral[y + ph, x + pw] - integral[y, x + pw] - integral[y + ph, x] + integral[y, x]
            if s > best_score:
                best_score = s
                best_box = (x, y, x + pw, y + ph)
    return best_box


def _resize_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h == target_h:
        return img
    new_w = max(1, int(round(w * target_h / float(h))))
    return cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)


def _add_zoom_inset(panel: np.ndarray, box: Tuple[int, int, int, int], border_rgb=(255, 215, 0)) -> np.ndarray:
    """Draw zoom ROI rectangle and paste a 2.2x magnified inset in the bottom-right corner."""
    out = panel.copy()
    x0, y0, x1, y1 = box
    h, w = out.shape[:2]
    patch = panel[y0:y1, x0:x1]
    inset_w = max(48, int(w * 0.36))
    inset_h = max(48, int(inset_w * (y1 - y0) / max(1, (x1 - x0))))
    if inset_h > int(h * 0.42):
        inset_h = int(h * 0.42)
        inset_w = max(48, int(inset_h * (x1 - x0) / max(1, (y1 - y0))))
    zoomed = cv2.resize(patch, (inset_w, inset_h), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(out, (x0, y0), (x1, y1), border_rgb, 3)

    iy0, ix0 = h - inset_h - 6, w - inset_w - 6
    out[iy0 : iy0 + inset_h, ix0 : ix0 + inset_w] = zoomed
    cv2.rectangle(out, (ix0, iy0), (ix0 + inset_w, iy0 + inset_h), border_rgb, 3)
    return out


def _error_heatmap(gt_crop: np.ndarray, pred_crop: np.ndarray, mask_crop: np.ndarray) -> np.ndarray:
    diff = np.mean(np.abs(gt_crop.astype(np.float32) - pred_crop.astype(np.float32)), axis=2)
    scaled = np.clip(diff * 4.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb[mask_crop <= 127] = 0
    return rgb


def _annotate_grid(panels: List[np.ndarray], titles: List[str], pad: int = 12, header_h: int = 38) -> Image.Image:
    target_h = 460
    resized = [_resize_to_height(p, target_h) for p in panels]
    total_w = sum(im.shape[1] for im in resized) + pad * (len(resized) + 1)
    total_h = target_h + header_h + pad * 2
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = None
    for font_name in (
        "arial.ttf",
        "DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            font = ImageFont.truetype(font_name, 18)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()

    x = pad
    for im, title in zip(resized, titles):
        pil_im = Image.fromarray(im)
        canvas.paste(pil_im, (x, header_h + pad))
        draw.text((x + 4, 8), title, fill=(15, 15, 15), font=font)
        x += im.shape[1] + pad
    return canvas


def _lookup_metric(json_path: Optional[Path], frame_idx: int) -> str:
    if json_path is None or not json_path.is_file():
        return ""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    for fr in data.get("per_frame", []):
        if int(fr.get("frame_idx", -1)) == frame_idx:
            return f"({fr['fg_psnr']:.2f} dB / SSIM {fr['ssim']:.3f})"
    return ""


def build_head_to_head(
    gt_dir: Path,
    nerf_dir: Path,
    splat_dir: Path,
    frame_idx: int,
    output_path: Path,
    nerf_json: Optional[Path] = None,
    splat_json: Optional[Path] = None,
) -> None:
    """Create 5-column visual panel: GT | Nerfacto | Splatfacto | |GT-Nerf| | |GT-3DGS|."""
    tag = f"frame_{frame_idx:04d}"
    gt = _load_rgb(gt_dir / f"{tag}_gt_masked.png")
    mask = cv2.imread(str(gt_dir / f"{tag}_mask.png"), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        mask = np.full(gt.shape[:2], 255, dtype=np.uint8)
    nerf = _load_rgb(nerf_dir / f"{tag}_pred_masked.png")
    splat = _load_rgb(splat_dir / f"{tag}_pred_masked.png")

    x0, y0, x1, y1 = _fg_bbox(mask)
    gt_c = gt[y0:y1, x0:x1]
    nerf_c = nerf[y0:y1, x0:x1]
    splat_c = splat[y0:y1, x0:x1]
    mask_c = mask[y0:y1, x0:x1]

    zoom_box = _auto_detail_patch(gt_c, mask_c)
    err_nerf = _error_heatmap(gt_c, nerf_c, mask_c)
    err_splat = _error_heatmap(gt_c, splat_c, mask_c)

    panels = [
        _add_zoom_inset(gt_c, zoom_box),
        _add_zoom_inset(nerf_c, zoom_box),
        _add_zoom_inset(splat_c, zoom_box),
        err_nerf,
        err_splat,
    ]
    titles = [
        "Ground Truth (Masked)",
        f"Nerfacto (10k) {_lookup_metric(nerf_json, frame_idx)}".strip(),
        f"Splatfacto (10k) {_lookup_metric(splat_json, frame_idx)}".strip(),
        "|GT - Nerfacto| x4",
        "|GT - Splatfacto| x4",
    ]
    canvas = _annotate_grid(panels, titles)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, dpi=(300, 300))
    print(f"Saved head-to-head figure: {output_path}")


def build_strip(
    render_dirs: List[Tuple[str, Path]],
    frame_idx: int,
    output_path: Path,
) -> None:
    """Create horizontal comparison strip [GT | cond_1 | cond_2 | ...] cropped tightly to foreground."""
    tag = f"frame_{frame_idx:04d}"
    first_dir = render_dirs[0][1]
    gt = _load_rgb(first_dir / f"{tag}_gt_masked.png")
    mask = cv2.imread(str(first_dir / f"{tag}_mask.png"), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        mask = np.full(gt.shape[:2], 255, dtype=np.uint8)
    x0, y0, x1, y1 = _fg_bbox(mask)

    panels = [gt[y0:y1, x0:x1]]
    titles = ["Ground Truth"]
    for label, rdir in render_dirs:
        pred = _load_rgb(rdir / f"{tag}_pred_masked.png")
        panels.append(pred[y0:y1, x0:x1])
        titles.append(label)

    canvas = _annotate_grid(panels, titles)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, dpi=(300, 300))
    print(f"Saved comparison strip: {output_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Build 300-DPI qualitative visual comparison grids.")
    p.add_argument("--mode", choices=["head_to_head", "strip"], required=True)
    p.add_argument("--frame-idx", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--nerf-dir", type=Path, default=None)
    p.add_argument("--splat-dir", type=Path, default=None)
    p.add_argument("--nerf-json", type=Path, default=None)
    p.add_argument("--splat-json", type=Path, default=None)
    p.add_argument("--labeled-dirs", nargs="*", default=[], help="label=/path/to/render_dir for strip mode")
    args = p.parse_args()

    if args.mode == "head_to_head":
        if args.nerf_dir is None or args.splat_dir is None:
            raise SystemExit("--nerf-dir and --splat-dir are required for head_to_head mode")
        build_head_to_head(
            gt_dir=args.nerf_dir,
            nerf_dir=args.nerf_dir,
            splat_dir=args.splat_dir,
            frame_idx=args.frame_idx,
            output_path=args.output,
            nerf_json=args.nerf_json,
            splat_json=args.splat_json,
        )
    else:
        pairs = []
        for item in args.labeled_dirs:
            lbl, path_str = item.split("=", 1)
            pairs.append((lbl.strip(), Path(path_str.strip())))
        if not pairs:
            raise SystemExit("--labeled-dirs is required for strip mode")
        build_strip(pairs, args.frame_idx, args.output)


if __name__ == "__main__":
    main()
