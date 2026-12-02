"""Analyze nerfacto's rejection_sample_mask=True near-camera billboard trap & build 300-DPI diagnostic figure.

Inspects saved raw (unmasked) vs. foreground-masked holdout renders across 100% (80v),
50% (40v), and 25% (20v) orbit views in ``results/renders_no_app/``, quantifies
foreground mask area fractions (black-background LPIPS dilution) and unsupervised
background hallucination energy, and exports ``fig_nerfacto_rejection_mask_trap.png``.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
RENDERS_NO_APP = RESULTS_DIR / "renders_no_app"
PER_FRAME_NO_APP = RESULTS_DIR / "per_frame_metrics_no_app"
DEFAULT_OUT_CSV = RESULTS_DIR / "rejection_mask_trap_forensics.csv"
DEFAULT_OUT_FIG = RESULTS_DIR / "ieee_bundle" / "fig_nerfacto_rejection_mask_trap.png"
DEFAULT_ABLATION_DIR = RESULTS_DIR / "renders_rejection_mask"
DEFAULT_ABLATION_FIG = RESULTS_DIR / "ieee_bundle" / "fig_rejection_mask_ablation_box_1.png"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "arial.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _lookup_frame_psnr(obj: str, exp: str, frame_idx: int) -> Tuple[float, float]:
    """Return (frame_fg_psnr, mean_27view_fg_psnr) from per_frame_metrics_no_app."""
    jpath = PER_FRAME_NO_APP / f"{obj}_{exp}_nerfacto.json"
    if not jpath.is_file():
        return 0.0, 0.0
    data = json.loads(jpath.read_text(encoding="utf-8"))
    mean_psnr = float(data["metrics"]["foreground_only_psnr_mean"])
    for fr in data.get("per_frame", []):
        if int(fr["frame_idx"]) == frame_idx:
            return float(fr["fg_psnr"]), mean_psnr
    return mean_psnr, mean_psnr


def quantify_unmasked_renders(renders_root: Path) -> List[Dict[str, Any]]:
    """Measure FG/BG fractions, unmasked BG hallucination energy, and raw vs masked PSNR across saved renders."""
    rows: List[Dict[str, Any]] = []
    for obj_dir in sorted(p for p in renders_root.iterdir() if p.is_dir()):
        obj = obj_dir.name
        for run_dir in sorted(p for p in obj_dir.iterdir() if p.is_dir()):
            exp = run_dir.name[:-len("_nerfacto")] if run_dir.name.endswith("_nerfacto") else run_dir.name
            mask_files = sorted(run_dir.glob("frame_*_mask.png"))
            if not mask_files:
                continue
            fg_fracs, bg_nonblack, bg_grad, bg_mse = [], [], [], []
            for mp in mask_files:
                stem = mp.name[:-len("_mask.png")]
                gt_raw_p = run_dir / f"{stem}_gt_raw.png"
                pred_raw_p = run_dir / f"{stem}_pred_raw.png"
                if not (gt_raw_p.is_file() and pred_raw_p.is_file()):
                    continue
                mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 127
                bg = ~mask
                fg_fracs.append(float(mask.mean()))
                pr = _load_rgb(pred_raw_p).astype(np.float32) / 255.0
                gt = _load_rgb(gt_raw_p).astype(np.float32) / 255.0
                if np.any(bg):
                    bg_nonblack.append(float((pr[bg].mean(axis=1) > 0.08).mean()))
                    bg_mse.append(float(np.mean((pr[bg] - gt[bg]) ** 2)))
                    gray = cv2.cvtColor((pr * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
                    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
                    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
                    gmag = np.sqrt(gx * gx + gy * gy)
                    bg_grad.append(float(gmag[bg].mean()))

            _, mean_fg_psnr = _lookup_frame_psnr(obj, exp, 0)
            rows.append(
                {
                    "object_id": obj,
                    "experiment": exp,
                    "num_rendered_frames": len(fg_fracs),
                    "fg_psnr_27v_mean": round(mean_fg_psnr, 2),
                    "fg_area_pct": round(float(np.mean(fg_fracs)) * 100.0, 2),
                    "bg_area_pct": round((1.0 - float(np.mean(fg_fracs))) * 100.0, 2),
                    "unmasked_bg_nonblack_pct": round(float(np.mean(bg_nonblack)) * 100.0, 2),
                    "unmasked_bg_grad_mean": round(float(np.mean(bg_grad)), 2),
                    "unmasked_bg_psnr_vs_gt": round(float(-10.0 * np.log10(max(1e-10, float(np.mean(bg_mse))))), 2),
                }
            )
    return rows


def build_billboard_trap_figure(renders_root: Path, out_fig: Path) -> None:
    """Create 300-DPI 2-row x 4-column unmasked raw render figure exposing near-camera billboards."""
    specs = [
        ("box_1", 0, "box_1\n(Holdout f00)"),
        ("book_stack_1", 10, "book_stack_1\n(Holdout f10)"),
    ]
    cols = [
        ("gt_raw", "Ground Truth (Unmasked)"),
        ("orbit_100", "Nerfacto no_app — 100% (80v) Raw"),
        ("orbit_050", "Nerfacto no_app — 50% (40v) Raw"),
        ("orbit_025", "Nerfacto no_app — 25% (20v) Raw"),
    ]

    panel_h = 540
    panel_w = int(round(panel_h * 1080 / 1920))
    pad = 18
    left_margin = 185
    top_banner = 84
    hdr_h = 52
    foot_h = 46

    W = left_margin + pad * (len(cols) + 1) + panel_w * len(cols)
    H = top_banner + pad * 2 + (panel_h + hdr_h) * len(specs) + foot_h
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    f_title = _font(25, bold=True)
    f_sub = _font(16, bold=False)
    f_row = _font(19, bold=True)
    f_hdr = _font(15, bold=True)
    f_badge = _font(15, bold=True)

    draw.text(
        (W // 2, 26),
        "Diagnosing Nerfacto's Sparse-View Cliff: Unmasked Renders Expose the rejection_sample_mask=True Billboard Trap",
        fill=(15, 23, 42),
        font=f_title,
        anchor="mm",
    )
    draw.text(
        (W // 2, 56),
        "With mask==0 rays rejected during training, empty space receives zero free-space carving — producing near-camera billboards at <=40 views (yellow = GT mask contour)",
        fill=(71, 85, 105),
        font=f_sub,
        anchor="mm",
    )

    for r_i, (obj, fidx, row_label) in enumerate(specs):
        y0 = top_banner + r_i * (panel_h + hdr_h + pad)
        draw.multiline_text(
            (left_margin // 2 + 6, y0 + hdr_h + panel_h // 2),
            row_label,
            fill=(15, 23, 42),
            font=f_row,
            anchor="mm",
            align="center",
            spacing=6,
        )

        mask_p = renders_root / obj / "orbit_100_nerfacto" / f"frame_{fidx:04d}_mask.png"
        mask_u8 = (cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for c_i, (key, col_title) in enumerate(cols):
            x0 = left_margin + pad + c_i * (panel_w + pad)
            if key == "gt_raw":
                img_p = renders_root / obj / "orbit_100_nerfacto" / f"frame_{fidx:04d}_gt_raw.png"
                sub_tag = "Target Silhouette"
            else:
                img_p = renders_root / obj / f"{key}_nerfacto" / f"frame_{fidx:04d}_pred_raw.png"
                f_psnr, m_psnr = _lookup_frame_psnr(obj, key, fidx)
                sub_tag = f"f{fidx:02d}: {f_psnr:.2f} dB | 27v: {m_psnr:.2f} dB"

            rgb = _load_rgb(img_p)
            cv2.drawContours(rgb, contours, -1, (255, 230, 0), 5)
            im_rs = cv2.resize(rgb, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
            canvas.paste(Image.fromarray(im_rs), (x0, y0 + hdr_h))
            draw.rectangle([x0, y0 + hdr_h, x0 + panel_w, y0 + hdr_h + panel_h], outline=(148, 163, 184), width=2)

            if r_i == 0:
                draw.text((x0 + panel_w // 2, y0 + 14), col_title, fill=(15, 23, 42), font=f_hdr, anchor="mm")
            badge_col = (185, 28, 28) if ("050" in key or "025" in key) else (30, 64, 175) if key == "orbit_100" else (51, 65, 85)
            draw.text((x0 + panel_w // 2, y0 + 36), sub_tag, fill=badge_col, font=f_badge, anchor="mm")

    draw.text(
        (W // 2, H - 22),
        "Observe: box_1 20v renders four floating box billboards facing training cameras; book_stack_1 40v renders near-camera book-stack ghosts occluding the true silhouette.",
        fill=(30, 41, 59),
        font=f_sub,
        anchor="mm",
    )
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_fig, dpi=(300, 300))


def _lookup_eval_json_psnr(eval_json_path: Path, frame_idx: int) -> Tuple[float, float]:
    """Return (frame_fg_psnr, mean_27view_fg_psnr) from a profile_and_render eval JSON."""
    if not eval_json_path.is_file():
        return 0.0, 0.0
    data = json.loads(eval_json_path.read_text(encoding="utf-8"))
    mean_psnr = float(data["metrics"]["foreground_only_psnr_mean"])
    for fr in data.get("per_frame", []):
        if int(fr["frame_idx"]) == frame_idx:
            return float(fr["fg_psnr"]), mean_psnr
    return mean_psnr, mean_psnr


def build_ablation_recovery_figure(
    renders_root: Path,
    ablation_root: Path,
    out_fig: Path,
    results_dir: Path = RESULTS_DIR,
) -> None:
    """Create 300-DPI figure proving recovery when training without rejection_sample_mask=True."""
    specs = [
        ("box_1", 0, "box_1 orbit_050\n(40v, Holdout f00)"),
        ("box_1", 10, "box_1 orbit_050\n(40v, Holdout f10)"),
    ]
    cols = [
        ("gt_raw", "Ground Truth (Unmasked)"),
        ("masked_baseline", "Masked Train (rejection_sample_mask)"),
        ("full_scene_bg", "Unmasked Train (Eval-Only Mask)"),
    ]

    panel_h = 540
    panel_w = int(round(panel_h * 1080 / 1920))
    pad = 18
    left_margin = 185
    top_banner = 84
    hdr_h = 52
    foot_h = 46

    W = left_margin + pad * (len(cols) + 1) + panel_w * len(cols)
    H = top_banner + pad * 2 + (panel_h + hdr_h) * len(specs) + foot_h
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    f_title = _font(22, bold=True)
    f_sub = _font(13, bold=False)
    f_row = _font(18, bold=True)
    f_hdr = _font(12, bold=True)
    f_badge = _font(14, bold=True)

    draw.text(
        (W // 2, 26),
        "Ablation on box_1 (40 Views): Removing Training Masks Eliminates the Billboard Trap",
        fill=(15, 23, 42),
        font=f_title,
        anchor="mm",
    )
    draw.text(
        (W // 2, 56),
        "All models trained identically (cam_opt=off, no_app, 10k iters) and evaluated with identical foreground masks (yellow = GT contour)",
        fill=(71, 85, 105),
        font=f_sub,
        anchor="mm",
    )

    for r_i, (obj, fidx, row_label) in enumerate(specs):
        y0 = top_banner + r_i * (panel_h + hdr_h + pad)
        draw.multiline_text(
            (left_margin // 2 + 6, y0 + hdr_h + panel_h // 2),
            row_label,
            fill=(15, 23, 42),
            font=f_row,
            anchor="mm",
            align="center",
            spacing=6,
        )

        mask_p = renders_root / obj / "orbit_050_nerfacto" / f"frame_{fidx:04d}_mask.png"
        mask_u8 = (cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for c_i, (key, col_title) in enumerate(cols):
            x0 = left_margin + pad + c_i * (panel_w + pad)
            if key == "gt_raw":
                img_p = renders_root / obj / "orbit_050_nerfacto" / f"frame_{fidx:04d}_gt_raw.png"
                sub_tag = "Target Silhouette"
                badge_col = (51, 65, 85)
            elif key == "masked_baseline":
                img_p = renders_root / obj / "orbit_050_nerfacto" / f"frame_{fidx:04d}_pred_raw.png"
                f_psnr, m_psnr = _lookup_frame_psnr(obj, "orbit_050", fidx)
                sub_tag = f"f{fidx:02d}: {f_psnr:.2f} dB | 27v: {m_psnr:.2f} dB"
                badge_col = (185, 28, 28)
            else:
                img_p = ablation_root / f"{obj}_orbit_050_no_app_{key}" / f"frame_{fidx:04d}_pred_raw.png"
                eval_j = results_dir / f"eval_{obj}_orbit_050_no_app_{key}.json"
                f_psnr, m_psnr = _lookup_eval_json_psnr(eval_j, fidx)
                sub_tag = f"f{fidx:02d}: {f_psnr:.2f} dB | 27v: {m_psnr:.2f} dB"
                badge_col = (22, 101, 52) if key == "full_scene_bg" else (30, 64, 175)

            rgb = _load_rgb(img_p)
            cv2.drawContours(rgb, contours, -1, (255, 230, 0), 5)
            im_rs = cv2.resize(rgb, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
            canvas.paste(Image.fromarray(im_rs), (x0, y0 + hdr_h))
            draw.rectangle([x0, y0 + hdr_h, x0 + panel_w, y0 + hdr_h + panel_h], outline=(148, 163, 184), width=2)

            if r_i == 0:
                draw.text((x0 + panel_w // 2, y0 + 14), col_title, fill=(15, 23, 42), font=f_hdr, anchor="mm")
            draw.text((x0 + panel_w // 2, y0 + 36), sub_tag, fill=badge_col, font=f_badge, anchor="mm")

    _, m_80_full = _lookup_eval_json_psnr(results_dir / "eval_box_1_orbit_100_no_app_full_scene_bg.json", 0)
    _, m_40_full = _lookup_eval_json_psnr(results_dir / "eval_box_1_orbit_050_no_app_full_scene_bg.json", 0)
    _, m_40_masked = _lookup_frame_psnr("box_1", "orbit_050", 0)
    draw.text(
        (W // 2, H - 22),
        f"40v recovery (eval-only mask): {m_40_masked:.2f} dB (masked) -> {m_40_full:.2f} dB (unmasked, +{m_40_full - m_40_masked:.2f} dB); 80v reaches {m_80_full:.2f} dB (vs. 18.61 dB masked).",
        fill=(30, 41, 59),
        font=f_sub,
        anchor="mm",
    )
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_fig, dpi=(300, 300))


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze nerfacto rejection_sample_mask=True billboard trap.")
    parser.add_argument("--renders-root", type=Path, default=RENDERS_NO_APP)
    parser.add_argument("--ablation-root", type=Path, default=DEFAULT_ABLATION_DIR)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--output-fig", type=Path, default=DEFAULT_OUT_FIG)
    parser.add_argument("--output-ablation-fig", type=Path, default=DEFAULT_ABLATION_FIG)
    args = parser.parse_args()

    rows = quantify_unmasked_renders(args.renders_root)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    build_billboard_trap_figure(args.renders_root, args.output_fig)
    print(f"Wrote {len(rows)} rows -> {args.output_csv}")
    print(f"Saved diagnostic figure -> {args.output_fig}")

    if (args.ablation_root / "box_1_orbit_050_no_app_full_scene_bg").is_dir():
        build_ablation_recovery_figure(args.renders_root, args.ablation_root, args.output_ablation_fig)
        sync_copy = RESULTS_DIR / "ieee_figures_and_tables" / args.output_ablation_fig.name
        if sync_copy.parent.is_dir():
            import shutil

            shutil.copy2(args.output_ablation_fig, sync_copy)
        print(f"Saved ablation recovery figure -> {args.output_ablation_fig}")

    for r in rows:
        if r["experiment"] in {"orbit_100", "orbit_050", "orbit_025"}:
            print(
                f"  {r['object_id']:12s} {r['experiment']:10s} | FG_PSNR={r['fg_psnr_27v_mean']:5.2f} dB | "
                f"BG_mask={r['bg_area_pct']:4.1f}% | BG_nonblack={r['unmasked_bg_nonblack_pct']:5.1f}% | BG_grad={r['unmasked_bg_grad_mean']:5.1f}"
            )


if __name__ == "__main__":
    main()
