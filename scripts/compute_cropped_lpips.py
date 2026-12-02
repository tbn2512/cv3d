"""Compute foreground-masked PSNR, cropped SSIM, foreground area fraction, and full vs. bbox-cropped LPIPS on saved render directories.

Works across saved render trees produced by ``profile_and_render.py``
(``<root>/<object>/<exp>_<method>/frame_XXXX_{gt_masked,pred_masked,mask}.png``)
to audit black-background LPIPS dilution without requiring model checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from profile_and_render import (  # noqa: E402
    calculate_psnr,
    calculate_ssim,
    compute_fg_bbox,
    compute_lpips_pair,
)


def _load_rgb_01(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def evaluate_render_dir(
    render_dir: Path,
    lpips_fn: Any = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Evaluate all frame_XXXX_{gt_masked,pred_masked,mask}.png triples in a render directory."""
    gt_files = sorted(render_dir.glob("frame_*_gt_masked.png"))
    if not gt_files:
        raise FileNotFoundError(f"No frame_*_gt_masked.png files found in {render_dir}")

    per_frame: List[Dict[str, Any]] = []
    fg_psnrs, masked_psnrs, ssims, full_lps, crop_lps, fg_fracs, bg_energies = [], [], [], [], [], [], []

    with torch.no_grad():
        for gt_p in gt_files:
            m = re.match(r"frame_(\d+)_gt_masked\.png$", gt_p.name)
            if not m:
                continue
            fidx = int(m.group(1))
            tag = f"frame_{fidx:04d}"
            pred_p = render_dir / f"{tag}_pred_masked.png"
            mask_p = render_dir / f"{tag}_mask.png"
            pred_raw_p = render_dir / f"{tag}_pred_raw.png"
            if not pred_p.is_file():
                continue

            gt_rgb = _load_rgb_01(gt_p)
            pred_rgb = _load_rgb_01(pred_p)
            if mask_p.is_file():
                mask_u8 = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
                mask_bool = mask_u8 > 127
            else:
                mask_bool = np.max(gt_rgb, axis=2) > (5.0 / 255.0)

            gt_t = torch.from_numpy(gt_rgb).to(device)
            pred_t = torch.from_numpy(pred_rgb).to(device)
            mask_t = torch.from_numpy(mask_bool).to(device).unsqueeze(-1).expand_as(gt_t)

            fg_psnr = calculate_psnr(pred_t, gt_t, mask_t)
            masked_psnr = calculate_psnr(pred_t, gt_t, None)
            fg_frac = float(mask_bool.mean())

            gt_u8 = np.clip(np.round(gt_rgb * 255.0), 0, 255).astype(np.uint8)
            pred_u8 = np.clip(np.round(pred_rgb * 255.0), 0, 255).astype(np.uint8)
            y0, y1, x0, x1 = compute_fg_bbox(mask_bool, pad=10, min_size=0)
            ssim_val = calculate_ssim(pred_u8[y0:y1, x0:x1], gt_u8[y0:y1, x0:x1])

            full_lp, crop_lp = None, None
            if lpips_fn is not None:
                lp_bbox = compute_fg_bbox(mask_bool, pad=10, min_size=64)
                full_lp, crop_lp = compute_lpips_pair(lpips_fn, pred_t, gt_t, lp_bbox)
                full_lps.append(full_lp)
                crop_lps.append(crop_lp)

            # Optional unmasked background energy (mean RGB std/intensity outside mask in pred_raw)
            bg_nonblack_frac = None
            if pred_raw_p.is_file():
                pr_raw = _load_rgb_01(pred_raw_p)
                bg_mask = ~mask_bool
                if np.any(bg_mask):
                    bg_nonblack_frac = float((pr_raw[bg_mask].mean(axis=1) > 0.08).mean())
                    bg_energies.append(bg_nonblack_frac)

            fg_psnrs.append(fg_psnr)
            masked_psnrs.append(masked_psnr)
            ssims.append(ssim_val)
            fg_fracs.append(fg_frac)

            per_frame.append(
                {
                    "frame_idx": fidx,
                    "fg_psnr": round(fg_psnr, 4),
                    "masked_psnr": round(masked_psnr, 4),
                    "ssim": round(ssim_val, 4),
                    "full_lpips": round(full_lp, 4) if full_lp is not None else None,
                    "cropped_lpips": round(crop_lp, 4) if crop_lp is not None else None,
                    "fg_area_fraction": round(fg_frac, 4),
                    "bg_nonblack_fraction": round(bg_nonblack_frac, 4) if bg_nonblack_frac is not None else None,
                }
            )

    mean_full_lp = round(float(np.mean(full_lps)), 4) if full_lps else None
    mean_crop_lp = round(float(np.mean(crop_lps)), 4) if crop_lps else None
    dilution = (
        round(mean_crop_lp / mean_full_lp, 3)
        if (mean_full_lp is not None and mean_crop_lp is not None and mean_full_lp > 1e-6)
        else None
    )

    return {
        "render_dir": str(render_dir),
        "num_frames": len(per_frame),
        "fg_psnr_mean": round(float(np.mean(fg_psnrs)), 2),
        "masked_psnr_mean": round(float(np.mean(masked_psnrs)), 2),
        "ssim_mean": round(float(np.mean(ssims)), 4),
        "full_lpips_mean": mean_full_lp,
        "cropped_lpips_mean": mean_crop_lp,
        "lpips_dilution_ratio": dilution,
        "fg_area_fraction_mean": round(float(np.mean(fg_fracs)), 4),
        "bg_area_fraction_mean": round(1.0 - float(np.mean(fg_fracs)), 4),
        "bg_nonblack_fraction_mean": round(float(np.mean(bg_energies)), 4) if bg_energies else None,
        "per_frame": per_frame,
    }


def _discover_run_dirs(renders_root: Path) -> List[Path]:
    """Find all leaf directories containing frame_*_gt_masked.png under renders_root."""
    found: List[Path] = []
    if list(renders_root.glob("frame_*_gt_masked.png")):
        return [renders_root]
    for p in sorted(renders_root.rglob("frame_0000_gt_masked.png")):
        found.append(p.parent)
    if not found:
        dirs = sorted({p.parent for p in renders_root.rglob("frame_*_gt_masked.png")})
        found.extend(dirs)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute full vs. tight-bbox cropped LPIPS and foreground area stats on saved render trees."
    )
    parser.add_argument("--renders-root", type=Path, required=True, help="Root directory of saved renders")
    parser.add_argument("--output-csv", type=Path, required=True, help="Summary CSV output path")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional detailed JSON output path")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--allow-no-lpips",
        action="store_true",
        help="Allow running without lpips package installed (still audits FG area, PSNR, cropped SSIM).",
    )
    args = parser.parse_args()

    lpips_fn: Optional[Any] = None
    try:
        import lpips

        lpips_fn = lpips.LPIPS(net="alex").to(args.device)
        lpips_fn.eval()
    except Exception as exc:
        if not args.allow_no_lpips:
            raise SystemExit(
                f"lpips (AlexNet) is required unless --allow-no-lpips is set ({exc})."
            )
        print(f"Warning: lpips unavailable ({exc}); running FG area / PSNR / cropped SSIM audit only.")

    run_dirs = _discover_run_dirs(args.renders_root)
    if not run_dirs:
        raise SystemExit(f"No render directories with frame_*_gt_masked.png found under {args.renders_root}")

    rows: List[Dict[str, Any]] = []
    detailed: List[Dict[str, Any]] = []
    for rdir in run_dirs:
        rel = rdir.relative_to(args.renders_root) if rdir != args.renders_root else Path(rdir.name)
        parts = rel.parts
        obj_id = parts[0] if len(parts) >= 2 else rdir.parent.name
        run_tag = parts[-1]
        if run_tag.endswith("_nerfacto"):
            exp, method = run_tag[: -len("_nerfacto")], "nerfacto"
        elif run_tag.endswith("_splatfacto"):
            exp, method = run_tag[: -len("_splatfacto")], "splatfacto"
        else:
            exp, method = run_tag, "unknown"

        res = evaluate_render_dir(rdir, lpips_fn=lpips_fn, device=args.device)
        detailed.append({"object_id": obj_id, "experiment": exp, "method": method, **res})
        rows.append(
            {
                "object_id": obj_id,
                "experiment": exp,
                "method": method,
                "num_frames": res["num_frames"],
                "fg_psnr_mean": res["fg_psnr_mean"],
                "masked_psnr_mean": res["masked_psnr_mean"],
                "ssim_mean": res["ssim_mean"],
                "full_lpips_mean": res["full_lpips_mean"],
                "cropped_lpips_mean": res["cropped_lpips_mean"],
                "lpips_dilution_ratio": res["lpips_dilution_ratio"],
                "fg_area_fraction_mean": res["fg_area_fraction_mean"],
                "bg_area_fraction_mean": res["bg_area_fraction_mean"],
                "bg_nonblack_fraction_mean": res["bg_nonblack_fraction_mean"],
            }
        )
        print(
            f"{obj_id:13s} | {exp:18s} | FG_PSNR={res['fg_psnr_mean']:5.2f} | "
            f"FG={res['fg_area_fraction_mean']*100:4.1f}% | "
            f"LPIPS(full/crop)={res['full_lpips_mean']}/{res['cropped_lpips_mean']}"
        )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(detailed, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} rows -> {args.output_csv}")


if __name__ == "__main__":
    main()
