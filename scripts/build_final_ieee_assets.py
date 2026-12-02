"""Reconcile 14-run nerfacto (no_app) results and build all final IEEE tables & 300-DPI figures."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
BUNDLE_DIR = RESULTS_DIR / "ieee_bundle"
IEEE_OUT_DIR = RESULTS_DIR / "ieee_figures_and_tables"
ZIP_PATH = RESULTS_DIR / "ieee_figures_and_tables.zip"

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from make_visual_comparisons import (
    _add_zoom_inset,
    _annotate_grid,
    _auto_detail_patch,
    _error_heatmap,
    _fg_bbox,
    _load_rgb,
    _resize_to_height,
)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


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


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font: ImageFont.ImageFont,
    fill: Tuple[int, int, int] = (20, 20, 20),
    anchor: str = "mm",
) -> None:
    draw.text((cx, cy), text, font=font, fill=fill, anchor=anchor)


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    pts: List[Tuple[float, float]],
    fill: Tuple[int, int, int],
    width: int = 3,
    dash_px: float = 16.0,
    gap_px: float = 10.0,
) -> None:
    for p0, p1 in zip(pts[:-1], pts[1:]):
        x0, y0 = p0
        x1, y1 = p1
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            continue
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            end = min(dist, pos + dash_px)
            draw.line(
                [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)],
                fill=fill,
                width=width,
            )
            pos += dash_px + gap_px


def _draw_dotted_line(
    draw: ImageDraw.ImageDraw,
    pts: List[Tuple[float, float]],
    fill: Tuple[int, int, int],
    width: int = 3,
) -> None:
    _draw_dashed_line(draw, pts, fill=fill, width=width, dash_px=5.0, gap_px=8.0)


def _draw_marker(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    shape: str,
    size: float,
    fill: Tuple[int, int, int],
    outline: Tuple[int, int, int] = (20, 20, 20),
    outline_w: int = 2,
) -> None:
    r = size
    if shape == "o":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=outline, width=outline_w)
    elif shape == "s":
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=outline, width=outline_w)
    elif shape == "^":
        poly = [(cx, cy - r * 1.15), (cx + r * 1.1, cy + r * 0.9), (cx - r * 1.1, cy + r * 0.9)]
        draw.polygon(poly, fill=fill, outline=outline, width=outline_w)
    elif shape == "D":
        poly = [(cx, cy - r * 1.1), (cx + r * 1.1, cy), (cx, cy + r * 1.1), (cx - r * 1.1, cy)]
        draw.polygon(poly, fill=fill, outline=outline, width=outline_w)


# ---------------------------------------------------------------------------
# 1. Reconcile 14-run nerfacto (no_app) dataset
# ---------------------------------------------------------------------------
def reconcile_no_app_data() -> List[Dict[str, str]]:
    all_raw_path = RESULTS_DIR / "nerfacto_no_app_all.csv"
    backup_path = RESULTS_DIR / "nerfacto_no_app_all_raw_backup.csv"
    if not backup_path.is_file():
        shutil.copy2(all_raw_path, backup_path)
        print(f"Backed up raw nerfacto_no_app_all.csv -> {backup_path.name}")

    box_rows = [r for r in _read_csv(RESULTS_DIR / "nerfacto_no_app_box_1.csv") if r["object_id"] == "box_1"]
    book_rows = [r for r in _read_csv(backup_path) if r["object_id"] == "book_stack_1"]
    shoe_rows = [r for r in _read_csv(RESULTS_DIR / "nerfacto_no_app_shoe_1.csv") if r["object_id"] == "shoe_1"]

    reconciled = box_rows + book_rows + shoe_rows
    if len(reconciled) != 14:
        raise RuntimeError(f"Expected 14 reconciled no_app rows (6+6+2), got {len(reconciled)}")

    expected_keys = [
        ("box_1", "orbit_100"),
        ("box_1", "spiral_100"),
        ("box_1", "blur_moderate_100"),
        ("box_1", "blur_heavy_100"),
        ("box_1", "orbit_050"),
        ("box_1", "orbit_025"),
        ("book_stack_1", "orbit_100"),
        ("book_stack_1", "spiral_100"),
        ("book_stack_1", "blur_moderate_100"),
        ("book_stack_1", "blur_heavy_100"),
        ("book_stack_1", "orbit_050"),
        ("book_stack_1", "orbit_025"),
        ("shoe_1", "blur_moderate_100"),
        ("shoe_1", "blur_heavy_100"),
    ]
    got_keys = [(r["object_id"], r["experiment"]) for r in reconciled]
    if set(got_keys) != set(expected_keys):
        raise RuntimeError(f"Key mismatch in reconciled no_app data: {got_keys}")

    for row in reconciled:
        obj = row["object_id"]
        exp = row["experiment"]
        jpath = RESULTS_DIR / "per_frame_metrics_no_app" / f"{obj}_{exp}_nerfacto.json"
        if not jpath.is_file():
            raise FileNotFoundError(f"Missing JSON: {jpath}")
        jdata = json.loads(jpath.read_text(encoding="utf-8"))
        m = jdata["metrics"]
        checks = [
            ("fg_psnr", float(row["fg_psnr"]), float(m["foreground_only_psnr_mean"])),
            ("masked_psnr", float(row["masked_psnr"]), float(m["masked_full_psnr_mean"])),
            ("ssim", float(row["ssim"]), float(m["ssim_mean"])),
            ("lpips", float(row["lpips"]), float(m["lpips_mean"])),
            ("render_fps", float(row["render_fps"]), float(m["render_fps"])),
        ]
        for label, v_csv, v_json in checks:
            if abs(v_csv - v_json) > 1e-4:
                raise AssertionError(f"Mismatch {obj}/{exp} {label}: CSV={v_csv} vs JSON={v_json}")

    fieldnames = list(reconciled[0].keys())
    _write_csv(RESULTS_DIR / "nerfacto_no_app_all.csv", fieldnames, reconciled)
    _write_csv(BUNDLE_DIR / "nerfacto_no_app_reconciled.csv", fieldnames, reconciled)
    print("Verified & wrote canonical 14-row nerfacto_no_app_all.csv (100% JSON match).")
    return reconciled


# ---------------------------------------------------------------------------
# 2. Restore preserved hygiene-fixed files into ieee_bundle/
# ---------------------------------------------------------------------------
def restore_preserved_hygiene_files() -> None:
    preserved = [
        "box_1_trajectory_sfm_diagnostics.csv",
        "book_stack_1_trajectory_sfm_diagnostics.csv",
        "shoe_1_trajectory_sfm_diagnostics.csv",
        "fig_box_1_polar_coverage.png",
        "fig_book_stack_1_polar_coverage.png",
        "fig_shoe_1_polar_coverage.png",
        "fig_book_stack_2_multisession_lighting.png",
        "fig_head_to_head_shoe_1_f00.png",
        "fig_head_to_head_shoe_1_f10.png",
        "fig_head_to_head_shoe_1_f20.png",
    ]
    for name in preserved:
        src = IEEE_OUT_DIR / name
        dst = BUNDLE_DIR / name
        if not src.is_file():
            raise FileNotFoundError(f"Missing preserved hygiene file: {src}")
        shutil.copy2(src, dst)

    for obj in ("box_1", "book_stack_1", "shoe_1"):
        rows = _read_csv(BUNDLE_DIR / f"{obj}_trajectory_sfm_diagnostics.csv")
        for r in rows:
            if not r.get("laplacian_median") or not r.get("laplacian_iqr"):
                raise AssertionError(f"Empty Laplacian column in {obj} diagnostics after restore!")
    print(f"Restored {len(preserved)} preserved hygiene-fixed files into {BUNDLE_DIR.name}/.")


# ---------------------------------------------------------------------------
# 3. Generate final IEEE tables
# ---------------------------------------------------------------------------
def build_tables(noapp_rows: List[Dict[str, str]]) -> None:
    eff_rows = _read_csv(RESULTS_DIR / "efficiency_profile_all.csv")
    base_idx = {(r["object_id"], r["experiment"], r["method"]): r for r in eff_rows}
    noapp_idx = {(r["object_id"], r["experiment"]): r for r in noapp_rows}

    diag_idx: Dict[Tuple[str, str], Dict[str, str]] = {}
    for obj in ("box_1", "book_stack_1", "shoe_1"):
        for r in _read_csv(BUNDLE_DIR / f"{obj}_trajectory_sfm_diagnostics.csv"):
            cond = r["condition"]
            exp = "orbit_100" if cond == "orbit" else "spiral_100" if cond == "spiral" else f"{cond}_100" if cond != "holdout" else "holdout"
            diag_idx[(obj, exp)] = r

    # --- Table 1: Master Benchmark ---
    exp_order = [
        "orbit_100",
        "spiral_100",
        "blur_moderate_100",
        "blur_heavy_100",
        "orbit_050",
        "orbit_025",
    ]
    obj_order = ["box_1", "book_stack_1", "shoe_1"]
    t1_fields = [
        "object_id",
        "experiment",
        "aligned_for_accuracy",
        "nerf_def_fg_psnr",
        "nerf_def_ssim",
        "nerf_def_lpips",
        "nerf_noapp_fg_psnr",
        "nerf_noapp_ssim",
        "nerf_noapp_lpips",
        "splat_fg_psnr",
        "splat_ssim",
        "splat_lpips",
        "delta_noapp_vs_def_db",
        "delta_splat_vs_noapp_db",
        "nerf_noapp_fps",
        "splat_fps",
        "splat_num_gaussians",
        "notes",
    ]
    t1_rows: List[Dict[str, Any]] = []
    for obj in obj_order:
        for exp in exp_order:
            nd = base_idx[(obj, exp, "nerfacto")]
            sp = base_idx[(obj, exp, "splatfacto")]
            na = noapp_idx.get((obj, exp))
            aligned = not (obj == "shoe_1" and exp in {"orbit_100", "spiral_100", "orbit_050", "orbit_025"})
            note = (
                "Aligned"
                if aligned
                else "Excluded from pooled accuracy: Joint-SfM cross-take pose offset (~40-60px); no_app rerun skipped"
            )
            if na is not None:
                d_noapp = round(float(na["fg_psnr"]) - float(nd["fg_psnr"]), 2)
                d_splat = round(float(sp["fg_psnr"]) - float(na["fg_psnr"]), 2)
            else:
                d_noapp = ""
                d_splat = ""
            t1_rows.append(
                {
                    "object_id": obj,
                    "experiment": exp,
                    "aligned_for_accuracy": str(aligned),
                    "nerf_def_fg_psnr": nd["fg_psnr"],
                    "nerf_def_ssim": nd["ssim"],
                    "nerf_def_lpips": nd["lpips"],
                    "nerf_noapp_fg_psnr": na["fg_psnr"] if na else "",
                    "nerf_noapp_ssim": na["ssim"] if na else "",
                    "nerf_noapp_lpips": na["lpips"] if na else "",
                    "splat_fg_psnr": sp["fg_psnr"],
                    "splat_ssim": sp["ssim"],
                    "splat_lpips": sp["lpips"],
                    "delta_noapp_vs_def_db": d_noapp,
                    "delta_splat_vs_noapp_db": d_splat,
                    "nerf_noapp_fps": na["render_fps"] if na else "",
                    "splat_fps": sp["render_fps"],
                    "splat_num_gaussians": int(float(sp["num_gaussians"])),
                    "notes": note,
                }
            )

    def _mean_row(label: str, subset_rows: List[Dict[str, Any]], note: str) -> Dict[str, Any]:
        def _avg(col: str, dec: int) -> float:
            vals = [float(r[col]) for r in subset_rows if r[col] != ""]
            return round(sum(vals) / len(vals), dec)

        nd_p = _avg("nerf_def_fg_psnr", 2)
        na_p = _avg("nerf_noapp_fg_psnr", 2)
        sp_p = _avg("splat_fg_psnr", 2)
        return {
            "object_id": label,
            "experiment": "MEAN",
            "aligned_for_accuracy": "True",
            "nerf_def_fg_psnr": nd_p,
            "nerf_def_ssim": _avg("nerf_def_ssim", 4),
            "nerf_def_lpips": _avg("nerf_def_lpips", 4),
            "nerf_noapp_fg_psnr": na_p,
            "nerf_noapp_ssim": _avg("nerf_noapp_ssim", 4),
            "nerf_noapp_lpips": _avg("nerf_noapp_lpips", 4),
            "splat_fg_psnr": sp_p,
            "splat_ssim": _avg("splat_ssim", 4),
            "splat_lpips": _avg("splat_lpips", 4),
            "delta_noapp_vs_def_db": round(na_p - nd_p, 2),
            "delta_splat_vs_noapp_db": round(sp_p - na_p, 2),
            "nerf_noapp_fps": _avg("nerf_noapp_fps", 2),
            "splat_fps": _avg("splat_fps", 2),
            "splat_num_gaussians": int(round(_avg("splat_num_gaussians", 0))),
            "notes": note,
        }

    aligned_dense = [
        r
        for r in t1_rows
        if r["aligned_for_accuracy"] == "True" and r["experiment"] in {"orbit_100", "spiral_100", "blur_moderate_100", "blur_heavy_100"}
    ]
    aligned_40 = [r for r in t1_rows if r["aligned_for_accuracy"] == "True" and r["experiment"] == "orbit_050"]
    aligned_20 = [r for r in t1_rows if r["aligned_for_accuracy"] == "True" and r["experiment"] == "orbit_025"]
    t1_rows.append(_mean_row("POOLED_ALIGNED_DENSE_80V (n=10)", aligned_dense, "box_1 (4) + book_stack_1 (4) + shoe_1 blur (2)"))
    t1_rows.append(_mean_row("POOLED_ALIGNED_SPARSE_40V (n=2)", aligned_40, "box_1 orbit_050 + book_stack_1 orbit_050"))
    t1_rows.append(_mean_row("POOLED_ALIGNED_SPARSE_20V (n=2)", aligned_20, "box_1 orbit_025 + book_stack_1 orbit_025"))
    _write_csv(BUNDLE_DIR / "table_1_master_benchmark.csv", t1_fields, t1_rows)

    # --- Table 2: Trajectory & Blur Comparison ---
    t2_fields = [
        "object_id",
        "experiment",
        "nerf_def_fg_psnr",
        "nerf_def_ssim",
        "nerf_def_lpips",
        "nerf_noapp_fg_psnr",
        "nerf_noapp_ssim",
        "nerf_noapp_lpips",
        "splat_fg_psnr",
        "splat_ssim",
        "splat_lpips",
        "laplacian_median",
        "laplacian_iqr",
        "colmap_obs_per_img",
        "colmap_reproj_err_px",
        "test_nearest_ang_mean_deg",
    ]
    t2_rows: List[Dict[str, Any]] = []
    for obj, exps in [
        ("box_1", ["orbit_100", "spiral_100", "blur_moderate_100", "blur_heavy_100"]),
        ("book_stack_1", ["orbit_100", "spiral_100", "blur_moderate_100", "blur_heavy_100"]),
        ("shoe_1", ["blur_moderate_100", "blur_heavy_100"]),
    ]:
        for exp in exps:
            nd = base_idx[(obj, exp, "nerfacto")]
            sp = base_idx[(obj, exp, "splatfacto")]
            na = noapp_idx[(obj, exp)]
            dg = diag_idx[(obj, exp)]
            t2_rows.append(
                {
                    "object_id": obj,
                    "experiment": exp,
                    "nerf_def_fg_psnr": nd["fg_psnr"],
                    "nerf_def_ssim": nd["ssim"],
                    "nerf_def_lpips": nd["lpips"],
                    "nerf_noapp_fg_psnr": na["fg_psnr"],
                    "nerf_noapp_ssim": na["ssim"],
                    "nerf_noapp_lpips": na["lpips"],
                    "splat_fg_psnr": sp["fg_psnr"],
                    "splat_ssim": sp["ssim"],
                    "splat_lpips": sp["lpips"],
                    "laplacian_median": dg["laplacian_median"],
                    "laplacian_iqr": dg["laplacian_iqr"],
                    "colmap_obs_per_img": dg["colmap_obs_per_img"],
                    "colmap_reproj_err_px": dg["colmap_reproj_err_px"],
                    "test_nearest_ang_mean_deg": dg["test_nearest_ang_mean_deg"],
                }
            )
    _write_csv(BUNDLE_DIR / "table_2_trajectory_and_blur.csv", t2_fields, t2_rows)

    # --- Table 3: View Sparsity ---
    cov_rows = _read_csv(BUNDLE_DIR / "view_sparsity_coverage_summary.csv")
    cov_idx = {(r["object_id"], r["ratio_pct"]): r for r in cov_rows}
    t3_fields = [
        "object_id",
        "split_pct",
        "train_views",
        "status",
        "nerf_def_fg_psnr",
        "nerf_noapp_fg_psnr",
        "nerf_noapp_delta_vs_100_db",
        "nerf_noapp_ssim",
        "nerf_noapp_lpips",
        "splat_fg_psnr",
        "splat_delta_vs_100_db",
        "splat_ssim",
        "splat_lpips",
        "splat_num_gaussians",
        "gap_mean_deg",
        "gap_p90_deg",
    ]
    t3_rows: List[Dict[str, Any]] = []
    for obj in ("box_1", "book_stack_1"):
        base_na_100 = float(noapp_idx[(obj, "orbit_100")]["fg_psnr"])
        base_sp_100 = float(base_idx[(obj, "orbit_100", "splatfacto")]["fg_psnr"])
        for pct, exp, views in [("100", "orbit_100", 80), ("050", "orbit_050", 40), ("025", "orbit_025", 20)]:
            nd = base_idx[(obj, exp, "nerfacto")]
            na = noapp_idx[(obj, exp)]
            sp = base_idx[(obj, exp, "splatfacto")]
            cv = cov_idx[(obj, str(int(pct)))]
            t3_rows.append(
                {
                    "object_id": obj,
                    "split_pct": f"{int(pct)}%",
                    "train_views": views,
                    "status": "EXECUTED",
                    "nerf_def_fg_psnr": nd["fg_psnr"],
                    "nerf_noapp_fg_psnr": na["fg_psnr"],
                    "nerf_noapp_delta_vs_100_db": round(float(na["fg_psnr"]) - base_na_100, 2),
                    "nerf_noapp_ssim": na["ssim"],
                    "nerf_noapp_lpips": na["lpips"],
                    "splat_fg_psnr": sp["fg_psnr"],
                    "splat_delta_vs_100_db": round(float(sp["fg_psnr"]) - base_sp_100, 2),
                    "splat_ssim": sp["ssim"],
                    "splat_lpips": sp["lpips"],
                    "splat_num_gaussians": int(float(sp["num_gaussians"])),
                    "gap_mean_deg": cv["gap_mean_deg"],
                    "gap_p90_deg": cv["gap_p90_deg"],
                }
            )
        t3_rows.append(
            {
                "object_id": obj,
                "split_pct": "10%",
                "train_views": 8,
                "status": "UNEXECUTED",
                "nerf_def_fg_psnr": "",
                "nerf_noapp_fg_psnr": "",
                "nerf_noapp_delta_vs_100_db": "",
                "nerf_noapp_ssim": "",
                "nerf_noapp_lpips": "",
                "splat_fg_psnr": "",
                "splat_delta_vs_100_db": "",
                "splat_ssim": "",
                "splat_lpips": "",
                "splat_num_gaussians": "",
                "gap_mean_deg": "",
                "gap_p90_deg": "",
            }
        )
    # Pooled aligned means for 100%, 50%, 25%
    for pct_label, views in [("100%", 80), ("50%", 40), ("25%", 20)]:
        sub = [r for r in t3_rows if r["split_pct"] == pct_label and r["status"] == "EXECUTED"]
        t3_rows.append(
            {
                "object_id": "POOLED_ALIGNED_MEAN",
                "split_pct": pct_label,
                "train_views": views,
                "status": "EXECUTED (n=2 objects)",
                "nerf_def_fg_psnr": round(sum(float(r["nerf_def_fg_psnr"]) for r in sub) / 2, 2),
                "nerf_noapp_fg_psnr": round(sum(float(r["nerf_noapp_fg_psnr"]) for r in sub) / 2, 2),
                "nerf_noapp_delta_vs_100_db": round(sum(float(r["nerf_noapp_delta_vs_100_db"]) for r in sub) / 2, 2),
                "nerf_noapp_ssim": round(sum(float(r["nerf_noapp_ssim"]) for r in sub) / 2, 4),
                "nerf_noapp_lpips": round(sum(float(r["nerf_noapp_lpips"]) for r in sub) / 2, 4),
                "splat_fg_psnr": round(sum(float(r["splat_fg_psnr"]) for r in sub) / 2, 2),
                "splat_delta_vs_100_db": round(sum(float(r["splat_delta_vs_100_db"]) for r in sub) / 2, 2),
                "splat_ssim": round(sum(float(r["splat_ssim"]) for r in sub) / 2, 4),
                "splat_lpips": round(sum(float(r["splat_lpips"]) for r in sub) / 2, 4),
                "splat_num_gaussians": int(round(sum(float(r["splat_num_gaussians"]) for r in sub) / 2)),
                "gap_mean_deg": round(sum(float(r["gap_mean_deg"]) for r in sub) / 2, 2),
                "gap_p90_deg": round(sum(float(r["gap_p90_deg"]) for r in sub) / 2, 2),
            }
        )
    _write_csv(BUNDLE_DIR / "table_3_view_sparsity.csv", t3_fields, t3_rows)

    # --- Table 4: Efficiency & Hardware ---
    clean_bench = _read_csv(RESULTS_DIR / "clean_train_benchmark.csv")
    conv_rows = _read_csv(RESULTS_DIR / "convergence_10k_vs_30k.csv")
    clean_vram = {r["method"]: float(r["peak_train_vram_mb"]) for r in clean_bench}

    t4_fields = [
        "section",
        "eval_res",
        "objects_included",
        "method_variant",
        "iterations",
        "n_runs",
        "steady_wall_clock_mean_s",
        "steady_wall_clock_min_s",
        "steady_wall_clock_max_s",
        "render_fps_mean",
        "ms_per_frame_mean",
        "speedup_vs_nerf_noapp",
        "peak_train_vram_mb",
        "peak_eval_vram_alloc_mb",
        "checkpoint_size_mb",
        "num_parameters",
        "num_gaussians_range",
        "notes",
    ]
    t4_rows: List[Dict[str, Any]] = []

    def _agg_eff(section: str, res: str, objs_label: str, variant: str, rows: List[Dict[str, Any]], base_noapp_fps: float, train_vram: str, ckpt: str, params: str, note: str, steady_filter=None) -> Dict[str, Any]:
        times_all = [float(r["wall_clock_sec"]) if "wall_clock_sec" in r else float(r["orig_wall_clock_sec"]) for r in rows]
        times_steady = [t for t in times_all if steady_filter(t)] if steady_filter else times_all
        fps_list = [float(r["render_fps"]) for r in rows]
        fps_mean = sum(fps_list) / len(fps_list)
        ms_mean = 1000.0 / fps_mean
        vram_eval = sum(float(r["peak_eval_vram_alloc_mb"]) for r in rows) / len(rows)
        gs = [int(float(r["num_gaussians"])) for r in rows if r.get("num_gaussians")]
        g_range = f"{min(gs):,}-{max(gs):,}" if gs else "N/A (hashgrid MLP)"
        return {
            "section": section,
            "eval_res": res,
            "objects_included": objs_label,
            "method_variant": variant,
            "iterations": 10000,
            "n_runs": len(rows),
            "steady_wall_clock_mean_s": round(sum(times_steady) / len(times_steady), 1),
            "steady_wall_clock_min_s": round(min(times_steady), 1),
            "steady_wall_clock_max_s": round(max(times_steady), 1),
            "render_fps_mean": round(fps_mean, 2),
            "ms_per_frame_mean": round(ms_mean, 2),
            "speedup_vs_nerf_noapp": f"{fps_mean / base_noapp_fps:.1f}x",
            "peak_train_vram_mb": train_vram,
            "peak_eval_vram_alloc_mb": round(vram_eval, 2),
            "checkpoint_size_mb": ckpt,
            "num_parameters": params,
            "num_gaussians_range": g_range,
            "notes": note,
        }

    # 1080x1920 rows
    noapp_1080 = [r for r in noapp_rows if r["object_id"] in {"box_1", "book_stack_1"}]
    noapp_1080_fps = sum(float(r["render_fps"]) for r in noapp_1080) / len(noapp_1080)
    def_1080 = [r for r in eff_rows if r["object_id"] in {"box_1", "book_stack_1"} and r["method"] == "nerfacto"]
    sp_1080 = [r for r in eff_rows if r["object_id"] in {"box_1", "book_stack_1"} and r["method"] == "splatfacto"]

    t4_rows.append(_agg_eff("L4_10k_benchmark", "1080x1920", "box_1, book_stack_1", "nerfacto (default)", def_1080, noapp_1080_fps, str(clean_vram["nerfacto"]), "167.81-167.83", "16,307,848-16,310,128", "SO3xR3 + appearance embedding"))
    t4_rows.append(_agg_eff("L4_10k_benchmark", "1080x1920", "box_1, book_stack_1", "nerfacto (cam_opt=off, no_app)", noapp_1080, noapp_1080_fps, "~5316 (est. from nerfacto)", "167.77", "16,305,040", "Camera opt off + no appearance embedding"))
    t4_rows.append(
        _agg_eff(
            "L4_10k_benchmark",
            "1080x1920",
            "box_1, book_stack_1",
            "splatfacto (3DGS)",
            sp_1080,
            noapp_1080_fps,
            str(clean_vram["splatfacto"]),
            "63.58-197.21",
            "7,201,350-18,877,922",
            "Steady-state n=10 (excludes 2 JIT/IO cold-start outliers: 1117.4s box_1 orbit_100, 1138.5s book_stack_1 orbit_100)",
            steady_filter=lambda t: t < 1000.0,
        )
    )

    # 1080x607 rows (shoe_1)
    noapp_607 = [r for r in noapp_rows if r["object_id"] == "shoe_1"]
    noapp_607_fps = sum(float(r["render_fps"]) for r in noapp_607) / len(noapp_607)
    def_607 = [r for r in eff_rows if r["object_id"] == "shoe_1" and r["method"] == "nerfacto"]
    sp_607 = [r for r in eff_rows if r["object_id"] == "shoe_1" and r["method"] == "splatfacto"]
    t4_rows.append(_agg_eff("L4_10k_benchmark", "1080x607", "shoe_1 (all 6 eff runs)", "nerfacto (default)", def_607, noapp_607_fps, "N/A", "167.81-167.83", "16,307,848-16,310,128", "SO3xR3 + appearance embedding"))
    t4_rows.append(_agg_eff("L4_10k_benchmark", "1080x607", "shoe_1 (blur_mod, blur_heavy)", "nerfacto (cam_opt=off, no_app)", noapp_607, noapp_607_fps, "N/A", "167.77", "16,305,040", "Aligned blur conditions only"))
    t4_rows.append(_agg_eff("L4_10k_benchmark", "1080x607", "shoe_1 (all 6 eff runs)", "splatfacto (3DGS)", sp_607, noapp_607_fps, "N/A", "59.33-94.75", "6,829,945-9,925,085", "Valid FPS/VRAM across all 6 shoe_1 captures"))

    # 30k convergence check rows
    for cr in conv_rows:
        m = cr["method"]
        fps = float(cr["render_fps"])
        t4_rows.append(
            {
                "section": "30k_convergence_check",
                "eval_res": "1080x1920",
                "objects_included": "box_1 (orbit_100)",
                "method_variant": f"{m} (30k default)",
                "iterations": int(cr["iterations"]),
                "n_runs": 1,
                "steady_wall_clock_mean_s": round(float(cr["wall_clock_sec"]), 1),
                "steady_wall_clock_min_s": round(float(cr["wall_clock_sec"]), 1),
                "steady_wall_clock_max_s": round(float(cr["wall_clock_sec"]), 1),
                "render_fps_mean": fps,
                "ms_per_frame_mean": round(1000.0 / fps, 2),
                "speedup_vs_nerf_noapp": f"{fps / noapp_1080_fps:.1f}x",
                "peak_train_vram_mb": "",
                "peak_eval_vram_alloc_mb": "",
                "checkpoint_size_mb": "",
                "num_parameters": "",
                "num_gaussians_range": str(int(float(cr["num_gaussians"]))) if cr.get("num_gaussians") else "N/A",
                "notes": f"FG PSNR={cr['fg_psnr']} dB, SSIM={cr['ssim']}, LPIPS={cr['lpips']} (no gain over 10k)",
            }
        )
    _write_csv(BUNDLE_DIR / "table_4_efficiency_and_hardware.csv", t4_fields, t4_rows)

    # --- Table 5: Ablations & SfM Diagnostics ---
    t5_fields = [
        "ablation_group",
        "object_id",
        "variant_or_protocol",
        "fg_psnr",
        "ssim",
        "lpips",
        "reg_pct_or_pts",
        "render_fps",
        "wall_clock_sec",
        "key_finding",
    ]
    t5_rows: List[Dict[str, Any]] = []
    for path, obj_label in [
        (RESULTS_DIR / "camera_opt_ablation.csv", "box_1"),
        (RESULTS_DIR / "camera_opt_ablation_book_stack_1.csv", "book_stack_1"),
    ]:
        for r in _read_csv(path):
            t5_rows.append(
                {
                    "ablation_group": "A_nerfacto_config_orbit_100",
                    "object_id": obj_label,
                    "variant_or_protocol": r["variant"],
                    "fg_psnr": r["fg_psnr"],
                    "ssim": r["ssim"],
                    "lpips": r["lpips"],
                    "reg_pct_or_pts": f"shift={r['shift_mag_px_mean']}px; bright_diff={r['mean_brightness_diff']}",
                    "render_fps": r["render_fps"],
                    "wall_clock_sec": r["wall_clock_sec"],
                    "key_finding": "Appearance embedding collapse (~+4.3 to +7.4 dB pilot lift) dominates pose drift",
                }
            )
    leak_map = {r["object_id"]: r for r in _read_csv(BUNDLE_DIR / "sfm_leakage_audit.csv")}
    for r in _read_csv(RESULTS_DIR / "train_only_colmap_ablation.csv"):
        lk = leak_map[r["object_id"]]
        t5_rows.append(
            {
                "ablation_group": "B_train_only_colmap_orbit_100",
                "object_id": r["object_id"],
                "variant_or_protocol": f"train_only_{r['method']}",
                "fg_psnr": r["fg_psnr"],
                "ssim": r["ssim"],
                "lpips": r["lpips"],
                "reg_pct_or_pts": f"pts={r['init_3d_points']}/{lk['total_points3d']}; rot={r['rot_err_vs_joint_deg']}deg",
                "render_fps": "",
                "wall_clock_sec": r["wall_clock_sec"],
                "key_finding": "-1.70 dB on splatfacto (seed loss); -0.44 dB on nerfacto; 0.16 deg pose diff",
            }
        )
    for r in _read_csv(RESULTS_DIR / "book_stack_2_ablation.csv"):
        t5_rows.append(
            {
                "ablation_group": "C_book_stack_2_multisession_sfm",
                "object_id": "book_stack_2",
                "variant_or_protocol": r["variant"],
                "fg_psnr": "",
                "ssim": "",
                "lpips": "",
                "reg_pct_or_pts": f"{r['all_submodels_registered']}/362 ({r['all_submodels_reg_pct']}%); cross_edges={r['verified_cross_session_edges']}",
                "render_fps": "",
                "wall_clock_sec": "",
                "key_finding": "v2 collapsed (0.55%) from strict seed check under multiple_models=0; v3 relaxed thresholds -> 100%",
            }
        )
    _write_csv(BUNDLE_DIR / "table_5_ablations_and_sfm.csv", t5_fields, t5_rows)

    # --- Update view_sparsity_gap_correlations.csv with nerfacto_no_app correlations ---
    gap_rows = _read_csv(BUNDLE_DIR / "view_sparsity_per_frame_gaps.csv")
    corr_rows = _read_csv(BUNDLE_DIR / "view_sparsity_gap_correlations.csv")

    def _spearman_pearson(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
            return 0.0, 0.0
        pr = float(np.corrcoef(x, y)[0, 1])
        rx = np.argsort(np.argsort(x)).astype(np.float64)
        ry = np.argsort(np.argsort(y)).astype(np.float64)
        # Tie-safe rank
        for arr_src, r_out in ((x, rx), (y, ry)):
            order = np.argsort(arr_src, kind="mergesort")
            sv = arr_src[order]
            i = 0
            while i < len(sv):
                j = i + 1
                while j < len(sv) and sv[j] == sv[i]:
                    j += 1
                r_out[order[i:j]] = 0.5 * (i + j - 1) + 1.0
                i = j
        sr = float(np.corrcoef(rx, ry)[0, 1])
        return sr, pr

    new_corr_rows: List[Dict[str, Any]] = []
    for cr in corr_rows:
        obj = cr["object_id"]
        out_r = dict(cr)
        if obj in {"box_1", "book_stack_1"}:
            j100 = json.loads((RESULTS_DIR / "per_frame_metrics_no_app" / f"{obj}_orbit_100_nerfacto.json").read_text(encoding="utf-8"))
            j025 = json.loads((RESULTS_DIR / "per_frame_metrics_no_app" / f"{obj}_orbit_025_nerfacto.json").read_text(encoding="utf-8"))
            m100 = {Path(it["filename"]).name: float(it["fg_psnr"]) for it in j100["per_frame"]}
            m025 = {Path(it["filename"]).name: float(it["fg_psnr"]) for it in j025["per_frame"]}
            sub_gaps = [g for g in gap_rows if g["object_id"] == obj]
            dgaps = np.array([float(g["delta_gap_100_to_025_deg"]) for g in sub_gaps], dtype=np.float64)
            drops = np.array([m100[g["filename"]] - m025[g["filename"]] for g in sub_gaps], dtype=np.float64)
            sr, pr = _spearman_pearson(dgaps, drops)
            worst_idx = int(sub_gaps[int(np.argmax(drops))]["frame_idx"])
            out_r["nerfacto_no_app_spearman_rho"] = round(sr, 4)
            out_r["nerfacto_no_app_pearson_r"] = round(pr, 4)
            out_r["nerfacto_no_app_worst_drop_idx"] = worst_idx
        else:
            out_r["nerfacto_no_app_spearman_rho"] = ""
            out_r["nerfacto_no_app_pearson_r"] = ""
            out_r["nerfacto_no_app_worst_drop_idx"] = ""
        new_corr_rows.append(out_r)
    _write_csv(BUNDLE_DIR / "view_sparsity_gap_correlations.csv", list(new_corr_rows[0].keys()), new_corr_rows)
    print("Generated table_1..5 CSVs and updated view_sparsity_gap_correlations.csv.")


# ---------------------------------------------------------------------------
# 4. Charts rendered cleanly via 2x-supersampled Pillow + LANCZOS
# ---------------------------------------------------------------------------
def build_view_sparsity_curves(noapp_rows: List[Dict[str, str]]) -> None:
    eff_rows = _read_csv(RESULTS_DIR / "efficiency_profile_all.csv")
    base_idx = {(r["object_id"], r["experiment"], r["method"]): r for r in eff_rows}
    noapp_idx = {(r["object_id"], r["experiment"]): r for r in noapp_rows}

    S = 2
    W, H = 1920 * S, 640 * S
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = _font(22 * S, bold=True)
    f_sub = _font(14 * S, bold=False)
    f_axis = _font(14 * S, bold=True)
    f_tick = _font(12 * S, bold=False)
    f_leg = _font(13 * S, bold=False)
    f_note = _font(12 * S, bold=True)

    _draw_centered_text(draw, W / 2, 24 * S, "View Sparsity Degradation on Aligned Objects (10,000 Iterations)", f_title, (15, 15, 15))
    _draw_centered_text(
        draw,
        W / 2,
        50 * S,
        "Objects: box_1 & book_stack_1 (Mean +/- Std shaded; shoe_1 orbit omitted due to SfM pose offset; 10% [8v] unexecuted)",
        f_sub,
        (70, 70, 70),
    )

    panels = [
        ("fg_psnr", "FG PSNR (dB) (up)", 9.0, 25.5, [10, 12, 14, 16, 18, 20, 22, 24], "{:.0f}"),
        ("ssim", "Cropped SSIM (up)", 0.40, 0.86, [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85], "{:.2f}"),
        ("lpips", "Masked LPIPS (down)", 0.045, 0.245, [0.050, 0.075, 0.100, 0.125, 0.150, 0.175, 0.200, 0.225], "{:.3f}"),
    ]

    # Method styling
    methods = [
        ("splatfacto", (214, 39, 40), (249, 218, 218), "solid"),
        ("nerfacto_noapp", (44, 160, 44), (212, 239, 212), "solid"),
        ("nerfacto_def", (70, 130, 180), (222, 234, 245), "dashed"),
    ]
    exps = [("orbit_025", 20, "20 (25%)"), ("orbit_050", 40, "40 (50%)"), ("orbit_100", 80, "80 (100%)")]
    x_positions = [20, 40, 80]

    top_y = 82 * S
    bot_y = 530 * S
    panel_gap = 78 * S
    left_margin = 92 * S
    right_margin = 36 * S
    plot_w = (W - left_margin - right_margin - 2 * panel_gap) / 3.0

    for p_idx, (col, ylabel, ymin, ymax, yticks, fmt) in enumerate(panels):
        px0 = left_margin + p_idx * (plot_w + panel_gap)
        px1 = px0 + plot_w
        py0, py1 = top_y, bot_y

        def x_map(v: float) -> float:
            frac = (v - 14.0) / (86.0 - 14.0)
            return px0 + frac * (px1 - px0)

        def y_map(v: float) -> float:
            frac = (v - ymin) / (ymax - ymin)
            return py1 - frac * (py1 - py0)

        # Grid & ticks
        for yt in yticks:
            yy = y_map(yt)
            _draw_dotted_line(draw, [(px0, yy), (px1, yy)], fill=(215, 215, 215), width=max(1, S))
            draw.line([(px0 - 5 * S, yy), (px0, yy)], fill=(40, 40, 40), width=max(1, S))
            _draw_centered_text(draw, px0 - 10 * S, yy, fmt.format(yt), f_tick, (40, 40, 40), anchor="rm")

        for xv, xlbl in [(20, "20 (25%)"), (40, "40 (50%)"), (80, "80 (100%)")]:
            xx = x_map(xv)
            _draw_dotted_line(draw, [(xx, py0), (xx, py1)], fill=(215, 215, 215), width=max(1, S))
            draw.line([(xx, py1), (xx, py1 + 5 * S)], fill=(40, 40, 40), width=max(1, S))
            _draw_centered_text(draw, xx, py1 + 18 * S, xlbl, f_tick, (30, 30, 30), anchor="mt")

        _draw_centered_text(draw, (px0 + px1) / 2, py1 + 44 * S, "Training Views (Orbit)", f_axis, (20, 20, 20))
        _draw_centered_text(draw, (px0 + px1) / 2, py0 - 14 * S, ylabel, f_axis, (20, 20, 20))

        # Plot bands first, then individual object lines, then mean curves
        for m_key, col_rgb, band_rgb, mean_style in methods:
            obj_vals = {}
            for obj in ("box_1", "book_stack_1"):
                vals = []
                for exp, _, _ in exps:
                    if m_key == "nerfacto_noapp":
                        vals.append(float(noapp_idx[(obj, exp)][col]))
                    elif m_key == "splatfacto":
                        vals.append(float(base_idx[(obj, exp, "splatfacto")][col]))
                    else:
                        vals.append(float(base_idx[(obj, exp, "nerfacto")][col]))
                obj_vals[obj] = vals

            arr = np.array([obj_vals["box_1"], obj_vals["book_stack_1"]], dtype=np.float64)
            mean_v = np.mean(arr, axis=0)
            std_v = np.std(arr, axis=0)

            upper = [(x_map(xv), y_map(mv + sv)) for xv, mv, sv in zip(x_positions, mean_v, std_v)]
            lower = [(x_map(xv), y_map(mv - sv)) for xv, mv, sv in zip(x_positions, mean_v, std_v)]
            poly = upper + list(reversed(lower))
            band_img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            ImageDraw.Draw(band_img).polygon(poly, fill=(*band_rgb, 115))
            img = Image.alpha_composite(img.convert("RGBA"), band_img).convert("RGB")
            draw = ImageDraw.Draw(img)

        # Re-draw lines cleanly over composite bands
        for m_key, col_rgb, _, mean_style in methods:
            obj_vals = {}
            for obj in ("box_1", "book_stack_1"):
                vals = []
                for exp, _, _ in exps:
                    if m_key == "nerfacto_noapp":
                        vals.append(float(noapp_idx[(obj, exp)][col]))
                    elif m_key == "splatfacto":
                        vals.append(float(base_idx[(obj, exp, "splatfacto")][col]))
                    else:
                        vals.append(float(base_idx[(obj, exp, "nerfacto")][col]))
                obj_vals[obj] = vals

            pts_box = [(x_map(xv), y_map(v)) for xv, v in zip(x_positions, obj_vals["box_1"])]
            pts_book = [(x_map(xv), y_map(v)) for xv, v in zip(x_positions, obj_vals["book_stack_1"])]
            faded = tuple(int(c * 0.65 + 255 * 0.35) for c in col_rgb)
            _draw_dashed_line(draw, pts_box, fill=faded, width=max(2, S), dash_px=10 * S, gap_px=6 * S)
            _draw_dotted_line(draw, pts_book, fill=faded, width=max(2, S))

            arr = np.array([obj_vals["box_1"], obj_vals["book_stack_1"]], dtype=np.float64)
            mean_v = np.mean(arr, axis=0)
            pts_mean = [(x_map(xv), y_map(v)) for xv, v in zip(x_positions, mean_v)]
            if mean_style == "solid":
                draw.line(pts_mean, fill=col_rgb, width=max(3, 2 * S + 1))
            else:
                _draw_dashed_line(draw, pts_mean, fill=col_rgb, width=max(2, 2 * S), dash_px=12 * S, gap_px=7 * S)
            for cx, cy in pts_mean:
                _draw_marker(draw, cx, cy, "o", 5.0 * S, fill=col_rgb, outline=(255, 255, 255), outline_w=max(1, S))

        if col == "fg_psnr":
            # Clean annotation highlighting the 80v -> 40v volumetric cliff on nerfacto (no_app)
            cx_mid = x_map(36)
            cy_mid = y_map(17.2)
            draw.rectangle([cx_mid - 64 * S, cy_mid - 19 * S, cx_mid + 64 * S, cy_mid + 19 * S], fill=(250, 253, 250))
            _draw_centered_text(draw, cx_mid, cy_mid - 8 * S, "Nerfacto no_app", f_note, (25, 115, 25))
            _draw_centered_text(draw, cx_mid, cy_mid + 8 * S, "cliff <=40v (-8.4 dB)", f_note, (25, 115, 25))

        # Frame box last
        draw.rectangle([px0, py0, px1, py1], outline=(30, 30, 30), width=max(2, S))

    # Bottom horizontal legend (centered cleanly, zero collisions)
    ly = 604 * S
    leg_items = [
        ("line_red", "Splatfacto (3DGS) Mean +/- Std"),
        ("line_green", "Nerfacto (cam_opt=off, no_app) Mean +/- Std"),
        ("line_blue", "Nerfacto (default) Mean +/- Std"),
        ("dash_box", "Dashed: box_1"),
        ("dot_book", "Dotted: book_stack_1"),
    ]
    total_leg_w = 0
    item_widths = []
    for _, txt in leg_items:
        tw, _ = _text_size(draw, txt, f_leg)
        iw = 36 * S + tw + 30 * S
        item_widths.append(iw)
        total_leg_w += iw
    cur_x = (W - total_leg_w + 30 * S) / 2.0
    for (kind, txt), iw in zip(leg_items, item_widths):
        if kind == "line_red":
            draw.line([(cur_x, ly), (cur_x + 28 * S, ly)], fill=(214, 39, 40), width=3 * S)
            _draw_marker(draw, cur_x + 14 * S, ly, "o", 4.5 * S, (214, 39, 40), (255, 255, 255), S)
        elif kind == "line_green":
            draw.line([(cur_x, ly), (cur_x + 28 * S, ly)], fill=(44, 160, 44), width=3 * S)
            _draw_marker(draw, cur_x + 14 * S, ly, "o", 4.5 * S, (44, 160, 44), (255, 255, 255), S)
        elif kind == "line_blue":
            _draw_dashed_line(draw, [(cur_x, ly), (cur_x + 28 * S, ly)], fill=(70, 130, 180), width=2 * S, dash_px=10 * S, gap_px=6 * S)
            _draw_marker(draw, cur_x + 14 * S, ly, "o", 4.0 * S, (70, 130, 180), (255, 255, 255), S)
        elif kind == "dash_box":
            _draw_dashed_line(draw, [(cur_x, ly), (cur_x + 28 * S, ly)], fill=(90, 90, 90), width=2 * S, dash_px=9 * S, gap_px=5 * S)
        elif kind == "dot_book":
            _draw_dotted_line(draw, [(cur_x, ly), (cur_x + 28 * S, ly)], fill=(90, 90, 90), width=2 * S)
        draw.text((cur_x + 36 * S, ly), txt, font=f_leg, fill=(25, 25, 25), anchor="lm")
        cur_x += iw

    out_small = img.resize((W // S, H // S), Image.Resampling.LANCZOS)
    out_p = BUNDLE_DIR / "fig_view_sparsity_curves.png"
    out_small.save(out_p, dpi=(300, 300))
    print(f"Saved {out_p} {out_small.size}")


def build_efficiency_pareto(noapp_rows: List[Dict[str, str]]) -> None:
    eff_rows = _read_csv(RESULTS_DIR / "efficiency_profile_all.csv")
    base_idx = {(r["object_id"], r["experiment"], r["method"]): r for r in eff_rows}
    noapp_idx = {(r["object_id"], r["experiment"]): r for r in noapp_rows}

    S = 2
    W, H = 1290 * S, 660 * S
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = _font(20 * S, bold=True)
    f_sub = _font(13 * S, bold=False)
    f_axis = _font(14 * S, bold=True)
    f_tick = _font(12 * S, bold=False)
    f_note = _font(12 * S, bold=True)
    f_leg_h = _font(13 * S, bold=True)
    f_leg = _font(12 * S, bold=False)

    px0, py0, px1, py1 = 96 * S, 82 * S, 845 * S, 585 * S
    _draw_centered_text(draw, (px0 + px1) / 2, 26 * S, "Quality vs. Rendering Throughput (Aligned Conditions, 10k Iters, L4 GPU)", f_title, (15, 15, 15))
    _draw_centered_text(draw, (px0 + px1) / 2, 52 * S, "Resolution-stratified: 1080x1920 (box_1, book_stack_1 orbit_100) vs. 1080x607 (shoe_1 blur_moderate_100)", f_sub, (70, 70, 70))

    xmin_log, xmax_log = math.log10(0.11), math.log10(450.0)
    ymin, ymax = 9.0, 25.5

    def x_map(fps: float) -> float:
        return px0 + (math.log10(fps) - xmin_log) / (xmax_log - xmin_log) * (px1 - px0)

    def y_map(psnr: float) -> float:
        return py1 - (psnr - ymin) / (ymax - ymin) * (py1 - py0)

    # Minor + major log grid
    for dec in [0.1, 1.0, 10.0, 100.0]:
        for mult in range(1, 10):
            v = dec * mult
            if 0.11 <= v <= 450.0:
                xx = x_map(v)
                _draw_dotted_line(draw, [(xx, py0), (xx, py1)], fill=(232, 232, 232), width=max(1, S))
    for xv, xlbl in [(0.2, "0.2"), (1, "1"), (10, "10"), (100, "100"), (250, "250")]:
        xx = x_map(xv)
        _draw_dotted_line(draw, [(xx, py0), (xx, py1)], fill=(200, 200, 200), width=max(1, S))
        draw.line([(xx, py1), (xx, py1 + 5 * S)], fill=(30, 30, 30), width=max(1, S))
        _draw_centered_text(draw, xx, py1 + 17 * S, xlbl, f_tick, (30, 30, 30), anchor="mt")

    for yt in [10, 12, 14, 16, 18, 20, 22, 24]:
        yy = y_map(yt)
        _draw_dotted_line(draw, [(px0, yy), (px1, yy)], fill=(205, 205, 205), width=max(1, S))
        draw.line([(px0 - 5 * S, yy), (px0, yy)], fill=(30, 30, 30), width=max(1, S))
        _draw_centered_text(draw, px0 - 10 * S, yy, f"{yt}", f_tick, (30, 30, 30), anchor="rm")

    _draw_centered_text(draw, (px0 + px1) / 2, py1 + 42 * S, "Inference Speed -- Render FPS (log scale, higher is faster)", f_axis, (20, 20, 20))
    # Y axis label (rotated cleanly)
    y_lbl_img = Image.new("RGBA", (320 * S, 40 * S), (255, 255, 255, 0))
    ImageDraw.Draw(y_lbl_img).text((160 * S, 20 * S), "Foreground PSNR on Held-Out Views (dB)", font=f_axis, fill=(20, 20, 20), anchor="mm")
    rot_y = y_lbl_img.rotate(90, expand=True)
    img.paste(rot_y, (18 * S, int((py0 + py1) / 2 - rot_y.height / 2)), rot_y)
    draw = ImageDraw.Draw(img)

    pts_spec = [
        ("box_1", "orbit_100", "o", "1080x1920"),
        ("book_stack_1", "orbit_100", "s", "1080x1920"),
        ("shoe_1", "blur_moderate_100", "^", "1080x607"),
    ]
    c_def = (31, 119, 180)
    c_noapp = (44, 160, 44)
    c_splat = (214, 39, 40)

    # Vertical dashed lift lines from default nerfacto -> no_app nerfacto
    for obj, exp, shape, _ in pts_spec:
        nd = base_idx[(obj, exp, "nerfacto")]
        na = noapp_idx[(obj, exp)]
        p0 = (x_map(float(nd["render_fps"])), y_map(float(nd["fg_psnr"])))
        p1 = (x_map(float(na["render_fps"])), y_map(float(na["fg_psnr"])))
        _draw_dashed_line(draw, [p0, p1], fill=c_noapp, width=max(2, S), dash_px=8 * S, gap_px=5 * S)

    # Plot markers
    for obj, exp, shape, _ in pts_spec:
        nd = base_idx[(obj, exp, "nerfacto")]
        na = noapp_idx[(obj, exp)]
        sp = base_idx[(obj, exp, "splatfacto")]
        _draw_marker(draw, x_map(float(nd["render_fps"])), y_map(float(nd["fg_psnr"])), shape, 7.5 * S, c_def, (20, 20, 20), max(1, S))
        _draw_marker(draw, x_map(float(na["render_fps"])), y_map(float(na["fg_psnr"])), shape, 8.0 * S, c_noapp, (20, 20, 20), max(1, S))
        _draw_marker(draw, x_map(float(sp["render_fps"])), y_map(float(sp["fg_psnr"])), shape, 8.0 * S, c_splat, (20, 20, 20), max(1, S))

    # Non-overlapping clean callout labels
    draw.text((x_map(0.24) + 8 * S, y_map(19.65)), "no_app fix: +4.2 to +8.3 dB", font=f_note, fill=(28, 120, 28), anchor="lm")
    draw.text((x_map(0.76) + 8 * S, y_map(17.9)), "no_app: +8.2 dB", font=f_note, fill=(28, 120, 28), anchor="lm")

    # Non-overlapping red splatfacto callouts (box_1 & book_stack_1 left; shoe_1 cleanly below-right)
    draw.text((x_map(126.83) - 14 * S, y_map(23.76)), "box_1: 23.8 dB @ 127 FPS", font=f_note, fill=(175, 25, 25), anchor="rm")
    draw.text((x_map(131.80) - 14 * S, y_map(22.12)), "book_stack_1: 22.1 dB @ 132 FPS", font=f_note, fill=(175, 25, 25), anchor="rm")
    sx, sy = x_map(254.28), y_map(23.14)
    lx_sh, ly_sh = x_map(254.28) + 8 * S, y_map(21.15)
    draw.line([(sx, sy + 10 * S), (x_map(254.28) - 10 * S, ly_sh - 10 * S)], fill=(195, 95, 95), width=max(1, S))
    draw.text((x_map(410), ly_sh), "shoe_1: 23.1 dB @ 254 FPS", font=f_note, fill=(175, 25, 25), anchor="rm")

    draw.rectangle([px0, py0, px1, py1], outline=(30, 30, 30), width=max(2, S))

    # Legend box on the right
    lx0, ly0, lx1, ly1 = 870 * S, 118 * S, 1265 * S, 515 * S
    draw.rectangle([lx0, ly0, lx1, ly1], fill=(250, 250, 252), outline=(170, 170, 175), width=max(1, S))
    draw.text((lx0 + 16 * S, ly0 + 20 * S), "Legend (Shape = Object, Color = Method)", font=f_leg_h, fill=(20, 20, 20), anchor="lm")

    leg_rows = [
        ("o", c_def, "box_1 (orbit_100, 1080x1920) -- nerfacto (def)"),
        ("o", c_noapp, "box_1 (orbit_100, 1080x1920) -- nerfacto (no_app)"),
        ("o", c_splat, "box_1 (orbit_100, 1080x1920) -- splatfacto"),
        ("s", c_def, "book_stack_1 (orbit_100, 1080x1920) -- nerfacto (def)"),
        ("s", c_noapp, "book_stack_1 (orbit_100, 1080x1920) -- nerfacto (no_app)"),
        ("s", c_splat, "book_stack_1 (orbit_100, 1080x1920) -- splatfacto"),
        ("^", c_def, "shoe_1 (blur_mod, 1080x607) -- nerfacto (def)"),
        ("^", c_noapp, "shoe_1 (blur_mod, 1080x607) -- nerfacto (no_app)"),
        ("^", c_splat, "shoe_1 (blur_mod, 1080x607) -- splatfacto"),
    ]
    for i, (shape, col_rgb, text) in enumerate(leg_rows):
        cy = ly0 + (58 + i * 38) * S
        _draw_marker(draw, lx0 + 28 * S, cy, shape, 6.5 * S, col_rgb, (20, 20, 20), max(1, S))
        draw.text((lx0 + 46 * S, cy), text, font=f_leg, fill=(25, 25, 25), anchor="lm")

    out_small = img.resize((W // S, H // S), Image.Resampling.LANCZOS)
    out_p = BUNDLE_DIR / "fig_efficiency_pareto.png"
    out_small.save(out_p, dpi=(300, 300))
    print(f"Saved {out_p} {out_small.size}")


def build_trajectory_blur_comparison(noapp_rows: List[Dict[str, str]]) -> None:
    eff_rows = _read_csv(RESULTS_DIR / "efficiency_profile_all.csv")
    base_idx = {(r["object_id"], r["experiment"], r["method"]): r for r in eff_rows}
    noapp_idx = {(r["object_id"], r["experiment"]): r for r in noapp_rows}

    conds = [
        ("box_1", "orbit_100", "box\nOrbit"),
        ("box_1", "spiral_100", "box\nSpiral"),
        ("box_1", "blur_moderate_100", "box\nBlur Mod"),
        ("box_1", "blur_heavy_100", "box\nBlur Hvy"),
        ("book_stack_1", "orbit_100", "books\nOrbit"),
        ("book_stack_1", "spiral_100", "books\nSpiral"),
        ("book_stack_1", "blur_moderate_100", "books\nBlur Mod"),
        ("book_stack_1", "blur_heavy_100", "books\nBlur Hvy"),
        ("shoe_1", "blur_moderate_100", "shoe*\nBlur Mod"),
        ("shoe_1", "blur_heavy_100", "shoe*\nBlur Hvy"),
    ]

    S = 2
    W, H = 1640 * S, 640 * S
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = _font(21 * S, bold=True)
    f_sub = _font(13 * S, bold=False)
    f_axis = _font(14 * S, bold=True)
    f_tick = _font(11 * S, bold=False)
    f_val = _font(8 * S, bold=True)
    f_val_lp = _font(7 * S, bold=True)
    f_leg = _font(13 * S, bold=False)
    f_grp = _font(13 * S, bold=True)

    _draw_centered_text(draw, W / 2, 24 * S, "Dense Capture Conditions: Trajectory & Motion-Blur Sensitivity (80 Train Views, 10k Iters)", f_title, (15, 15, 15))
    _draw_centered_text(draw, W / 2, 50 * S, "*shoe_1 orbit & spiral excluded due to Joint-SfM cross-take pose offset (~40-60 px); LPIPS captures blur degradation even when PSNR stays flat", f_sub, (70, 70, 70))

    panels = [
        ("fg_psnr", "FG PSNR (dB) -- Higher is Better", 0.0, 27.5, [0, 5, 10, 15, 20, 25], "{:.0f}"),
        ("lpips", "Masked LPIPS -- Lower is Better", 0.0, 0.265, [0.00, 0.05, 0.10, 0.15, 0.20, 0.25], "{:.2f}"),
    ]

    colors = {
        "nerfacto_def": (70, 130, 180),
        "nerfacto_noapp": (44, 160, 44),
        "splatfacto": (214, 39, 40),
    }

    top_y, bot_y = 104 * S, 515 * S
    left_m, gap_p, right_m = 82 * S, 76 * S, 36 * S
    pw = (W - left_m - right_m - gap_p) / 2.0

    for pidx, (col, ylabel, ymin, ymax, yticks, fmt) in enumerate(panels):
        px0 = left_m + pidx * (pw + gap_p)
        px1 = px0 + pw
        py0, py1 = top_y, bot_y

        def y_map(v: float) -> float:
            return py1 - (v - ymin) / (ymax - ymin) * (py1 - py0)

        for yt in yticks:
            yy = y_map(yt)
            _draw_dotted_line(draw, [(px0, yy), (px1, yy)], fill=(215, 215, 215), width=max(1, S))
            draw.line([(px0 - 5 * S, yy), (px0, yy)], fill=(30, 30, 30), width=max(1, S))
            _draw_centered_text(draw, px0 - 10 * S, yy, fmt.format(yt), f_tick, (30, 30, 30), anchor="rm")

        _draw_centered_text(draw, (px0 + px1) / 2, py0 - 18 * S, ylabel, f_axis, (20, 20, 20))

        # Bars: 10 groups, leave small extra gap between objects (indices 3->4 and 7->8)
        slots = []
        cur = 0.75
        for i in range(len(conds)):
            slots.append(cur)
            cur += 1.0
            if i in (3, 7):
                cur += 0.35
        total_slots = cur - 0.15
        unit_w = (px1 - px0) / total_slots
        bar_w = unit_w * 0.25

        # Group dividers & headers
        for sep_after in (3, 7):
            sx = px0 + (slots[sep_after] + slots[sep_after + 1]) / 2.0 * unit_w
            _draw_dashed_line(draw, [(sx, py0 + 6 * S), (sx, py1)], fill=(180, 180, 185), width=max(1, S), dash_px=6 * S, gap_px=6 * S)

        for g_lbl, s0, s1 in [("box_1", 0, 3), ("book_stack_1", 4, 7), ("shoe_1*", 8, 9)]:
            gx = px0 + (slots[s0] + slots[s1]) / 2.0 * unit_w
            _draw_centered_text(draw, gx, py0 + 14 * S, g_lbl, f_grp, (45, 45, 55))

        for idx, (obj, exp, clbl) in enumerate(conds):
            cx = px0 + slots[idx] * unit_w
            v_def = float(base_idx[(obj, exp, "nerfacto")][col])
            v_noapp = float(noapp_idx[(obj, exp)][col])
            v_splat = float(base_idx[(obj, exp, "splatfacto")][col])

            bars = [
                ("nerfacto_def", -bar_w * 1.08, v_def),
                ("nerfacto_noapp", 0.0, v_noapp),
                ("splatfacto", bar_w * 1.08, v_splat),
            ]
            for bkey, offset, val in bars:
                bx0 = cx + offset - bar_w / 2.0
                bx1 = cx + offset + bar_w / 2.0
                by0 = y_map(val)
                draw.rectangle([bx0, by0, bx1, py1], fill=colors[bkey], outline=(35, 35, 35), width=max(1, S // 2))
                if bkey in {"nerfacto_noapp", "splatfacto"}:
                    vtxt = f"{val:.1f}" if col == "fg_psnr" else f".{int(round(val * 1000)):03d}"
                    vfont = f_val if col == "fg_psnr" else f_val_lp
                    _draw_centered_text(draw, (bx0 + bx1) / 2, by0 - 7 * S, vtxt, vfont, (25, 25, 25), anchor="mb")

            short_c = clbl.split("\n")[1]
            _draw_centered_text(draw, cx, py1 + 14 * S, short_c, f_tick, (25, 25, 25), anchor="mt")

        draw.rectangle([px0, py0, px1, py1], outline=(30, 30, 30), width=max(2, S))

    # Bottom Legend
    ly = 590 * S
    leg_entries = [
        (colors["nerfacto_def"], "Nerfacto (default: SO3xR3 + app emb)"),
        (colors["nerfacto_noapp"], "Nerfacto (cam_opt=off, no_app)"),
        (colors["splatfacto"], "Splatfacto (3DGS)"),
    ]
    total_w = sum(44 * S + _text_size(draw, t, f_leg)[0] + 34 * S for _, t in leg_entries) - 34 * S
    cx = (W - total_w) / 2.0
    for c_rgb, txt in leg_entries:
        draw.rectangle([cx, ly - 8 * S, cx + 24 * S, ly + 8 * S], fill=c_rgb, outline=(30, 30, 30), width=max(1, S))
        draw.text((cx + 32 * S, ly), txt, font=f_leg, fill=(25, 25, 25), anchor="lm")
        cx += 44 * S + _text_size(draw, txt, f_leg)[0] + 34 * S

    out_small = img.resize((W // S, H // S), Image.Resampling.LANCZOS)
    out_p = BUNDLE_DIR / "fig_trajectory_blur_comparison.png"
    out_small.save(out_p, dpi=(300, 300))
    print(f"Saved {out_p} {out_small.size}")


# ---------------------------------------------------------------------------
# 5. Update Head-to-Head, New Shoe Blur Panel, and Sparsity Strips
# ---------------------------------------------------------------------------
def _lookup_frame_metric(json_path: Path, frame_idx: int) -> str:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    for fr in data.get("per_frame", []):
        if int(fr["frame_idx"]) == frame_idx:
            return f"({fr['fg_psnr']:.2f} dB / SSIM {fr['ssim']:.3f})"
    raise KeyError(f"Frame {frame_idx} not found in {json_path}")


def _lookup_frame_psnr(json_path: Path, frame_idx: int) -> float:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    for fr in data.get("per_frame", []):
        if int(fr["frame_idx"]) == frame_idx:
            return float(fr["fg_psnr"])
    raise KeyError(f"Frame {frame_idx} not found in {json_path}")


def update_head_to_head_and_visuals() -> None:
    pad = 12
    header_h = 38
    target_h = 460

    for obj in ("box_1", "book_stack_1"):
        rdir = RESULTS_DIR / "renders_no_app" / obj / "orbit_100_nerfacto"
        nerf_json = RESULTS_DIR / "per_frame_metrics_no_app" / f"{obj}_orbit_100_nerfacto.json"
        splat_json = RESULTS_DIR / "per_frame_metrics" / f"{obj}_orbit_100_splatfacto.json"

        for fidx in (0, 10, 20):
            existing_p = IEEE_OUT_DIR / f"fig_head_to_head_{obj}_f{fidx:02d}.png"
            existing = np.asarray(Image.open(existing_p).convert("RGB"))
            H, W = existing.shape[:2]
            if H != header_h + target_h + 2 * pad or (W - 6 * pad) % 5 != 0:
                raise AssertionError(f"Unexpected dimensions in {existing_p.name}: {(W, H)}")
            panel_w = (W - 6 * pad) // 5

            def _slice_panel(idx_p: int) -> np.ndarray:
                x0_p = pad + idx_p * (panel_w + pad)
                y0_p = header_h + pad
                return existing[y0_p : y0_p + target_h, x0_p : x0_p + panel_w].copy()

            old_gt_panel = _slice_panel(0)
            splat_panel = _slice_panel(2)
            err_splat_panel = _slice_panel(4)

            tag = f"frame_{fidx:04d}"
            gt = _load_rgb(rdir / f"{tag}_gt_masked.png")
            mask = cv2.imread(str(rdir / f"{tag}_mask.png"), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                mask = np.full(gt.shape[:2], 255, dtype=np.uint8)
            nerf_noapp = _load_rgb(rdir / f"{tag}_pred_masked.png")

            x0, y0, x1, y1 = _fg_bbox(mask)
            gt_c = gt[y0:y1, x0:x1]
            nerf_c = nerf_noapp[y0:y1, x0:x1]
            mask_c = mask[y0:y1, x0:x1]
            zoom_box = _auto_detail_patch(gt_c, mask_c)

            gt_panel = _resize_to_height(_add_zoom_inset(gt_c, zoom_box), target_h)
            if gt_panel.shape[1] != panel_w:
                raise AssertionError(f"GT width mismatch for {obj} f{fidx:02d}: {gt_panel.shape[1]} vs {panel_w}")
            mad = float(np.mean(np.abs(gt_panel.astype(np.float32) - old_gt_panel.astype(np.float32))))
            if mad >= 3.0:
                raise AssertionError(f"GT pixel alignment MAD too high for {obj} f{fidx:02d}: {mad:.2f}")

            nerf_panel = _resize_to_height(_add_zoom_inset(nerf_c, zoom_box), target_h)
            err_nerf_panel = _resize_to_height(_error_heatmap(gt_c, nerf_c, mask_c), target_h)

            titles = [
                "Ground Truth (Masked)",
                f"Nerfacto no_app {_lookup_frame_metric(nerf_json, fidx)}",
                f"Splatfacto (10k) {_lookup_frame_metric(splat_json, fidx)}",
                "|GT - Nerfacto| x4",
                "|GT - Splatfacto| x4",
            ]
            out_img = _annotate_grid([gt_panel, nerf_panel, splat_panel, err_nerf_panel, err_splat_panel], titles)
            out_p = BUNDLE_DIR / f"fig_head_to_head_{obj}_f{fidx:02d}.png"
            out_img.save(out_p, dpi=(300, 300))
            print(f"Updated {out_p.name} (GT alignment MAD={mad:.2f})")

    # New aligned shoe_1 blur comparison panel at frame 10
    shoe_mod_dir = RESULTS_DIR / "renders_no_app" / "shoe_1" / "blur_moderate_100_nerfacto"
    shoe_hvy_dir = RESULTS_DIR / "renders_no_app" / "shoe_1" / "blur_heavy_100_nerfacto"
    shoe_mod_json = RESULTS_DIR / "per_frame_metrics_no_app" / "shoe_1_blur_moderate_100_nerfacto.json"
    shoe_hvy_json = RESULTS_DIR / "per_frame_metrics_no_app" / "shoe_1_blur_heavy_100_nerfacto.json"

    fidx = 10
    tag = f"frame_{fidx:04d}"
    gt = _load_rgb(shoe_mod_dir / f"{tag}_gt_masked.png")
    mask = cv2.imread(str(shoe_mod_dir / f"{tag}_mask.png"), cv2.IMREAD_GRAYSCALE)
    pred_mod = _load_rgb(shoe_mod_dir / f"{tag}_pred_masked.png")
    pred_hvy = _load_rgb(shoe_hvy_dir / f"{tag}_pred_masked.png")
    x0, y0, x1, y1 = _fg_bbox(mask)
    gt_c, mod_c, hvy_c, mask_c = gt[y0:y1, x0:x1], pred_mod[y0:y1, x0:x1], pred_hvy[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    zbox = _auto_detail_patch(gt_c, mask_c)
    shoe_panels = [
        _add_zoom_inset(gt_c, zbox),
        _add_zoom_inset(mod_c, zbox),
        _add_zoom_inset(hvy_c, zbox),
        _error_heatmap(gt_c, mod_c, mask_c),
        _error_heatmap(gt_c, hvy_c, mask_c),
    ]
    shoe_titles = [
        "Ground Truth (Masked)",
        f"Nerfacto no_app Blur Mod {_lookup_frame_metric(shoe_mod_json, fidx)}",
        f"Nerfacto no_app Blur Hvy {_lookup_frame_metric(shoe_hvy_json, fidx)}",
        "|GT - Blur Mod| x4",
        "|GT - Blur Hvy| x4",
    ]
    shoe_canvas = _annotate_grid(shoe_panels, shoe_titles)
    shoe_out = BUNDLE_DIR / "fig_shoe_1_blur_nerfacto_no_app_f10.png"
    shoe_canvas.save(shoe_out, dpi=(300, 300))
    print(f"Saved {shoe_out.name} {shoe_canvas.size}")

    # Rebuild nerfacto sparsity strips with no_app renders (f00 for box_1 & book_stack_1 + uncropped f10 for book_stack_1)
    strip_specs = [
        ("box_1", 0, BUNDLE_DIR / "fig_sparsity_strip_box_1_nerfacto.png"),
        ("book_stack_1", 0, BUNDLE_DIR / "fig_sparsity_strip_book_stack_1_nerfacto.png"),
        ("book_stack_1", 10, BUNDLE_DIR / "fig_sparsity_strip_book_stack_1_nerfacto_f10.png"),
    ]
    for obj, fidx_s, out_path in strip_specs:
        tag_s = f"frame_{fidx_s:04d}"
        dirs = [
            RESULTS_DIR / "renders_no_app" / obj / "orbit_100_nerfacto",
            RESULTS_DIR / "renders_no_app" / obj / "orbit_050_nerfacto",
            RESULTS_DIR / "renders_no_app" / obj / "orbit_025_nerfacto",
        ]
        gt = _load_rgb(dirs[0] / f"{tag_s}_gt_masked.png")
        mask = cv2.imread(str(dirs[0] / f"{tag_s}_mask.png"), cv2.IMREAD_GRAYSCALE)
        x0, y0, x1, y1 = _fg_bbox(mask)
        panels = [gt[y0:y1, x0:x1]] + [_load_rgb(d / f"{tag_s}_pred_masked.png")[y0:y1, x0:x1] for d in dirs]
        p100 = _lookup_frame_psnr(RESULTS_DIR / "per_frame_metrics_no_app" / f"{obj}_orbit_100_nerfacto.json", fidx_s)
        p050 = _lookup_frame_psnr(RESULTS_DIR / "per_frame_metrics_no_app" / f"{obj}_orbit_050_nerfacto.json", fidx_s)
        p025 = _lookup_frame_psnr(RESULTS_DIR / "per_frame_metrics_no_app" / f"{obj}_orbit_025_nerfacto.json", fidx_s)
        titles = [
            "Ground Truth (no_app)",
            f"100% (80v) [{p100:.2f} dB]",
            f"50% (40v) [{p050:.2f} dB]",
            f"25% (20v) [{p025:.2f} dB]",
        ]
        strip_img = _annotate_grid(panels, titles)
        strip_img.save(out_path, dpi=(300, 300))
        print(f"Saved {out_path.name} {strip_img.size}")

    # Upgrade top 48px white header bar on existing splatfacto sparsity strips + shoe_1_nerfacto baseline strip
    f_hdr = _font(18, bold=False)
    for obj, method in [
        ("box_1", "splatfacto"),
        ("book_stack_1", "splatfacto"),
        ("shoe_1", "splatfacto"),
        ("shoe_1", "nerfacto"),
    ]:
        fname = f"fig_sparsity_strip_{obj}_{method}.png"
        src = IEEE_OUT_DIR / fname
        im = Image.open(src).convert("RGB")
        W, H = im.size
        if (W - 5 * pad) % 4 != 0:
            raise AssertionError(f"Unexpected strip width {W} in {fname}")
        pw = (W - 5 * pad) // 4
        draw = ImageDraw.Draw(im)
        # Clear only top 46 px header strip (panels start at y=50)
        draw.rectangle([0, 0, W, 46], fill=(255, 255, 255))
        p100 = _lookup_frame_psnr(RESULTS_DIR / "per_frame_metrics" / f"{obj}_orbit_100_{method}.json", 0)
        p050 = _lookup_frame_psnr(RESULTS_DIR / "per_frame_metrics" / f"{obj}_orbit_050_{method}.json", 0)
        p025 = _lookup_frame_psnr(RESULTS_DIR / "per_frame_metrics" / f"{obj}_orbit_025_{method}.json", 0)
        suffix = " (SfM offset)" if obj == "shoe_1" else ""
        titles = [
            f"Ground Truth{suffix}",
            f"100% (80v) [{p100:.2f} dB]",
            f"50% (40v) [{p050:.2f} dB]",
            f"25% (20v) [{p025:.2f} dB]",
        ]
        x = pad
        for t in titles:
            draw.text((x + 4, 8), t, fill=(15, 15, 15), font=f_hdr)
            x += pw + pad
        out_p = BUNDLE_DIR / fname
        im.save(out_p, dpi=(300, 300))
        print(f"Upgraded crisp Arial headers on {fname}")


# ---------------------------------------------------------------------------
# 6. Summary markdown & directory sync
# ---------------------------------------------------------------------------
def write_markdown_summary(noapp_rows: List[Dict[str, str]]) -> None:
    t1 = _read_csv(BUNDLE_DIR / "table_1_master_benchmark.csv")
    t3 = _read_csv(BUNDLE_DIR / "table_3_view_sparsity.csv")
    corr = _read_csv(BUNDLE_DIR / "view_sparsity_gap_correlations.csv")

    lines = [
        "# IEEE Final Tables & Figures Manifest (Reconciled 14-Run `nerfacto no_app` Update)",
        "",
        "All metrics verified against `per_frame_metrics/*.json` and `per_frame_metrics_no_app/*.json`.",
        "All models trained at `10,000` iterations on NVIDIA L4 GPU (30k check on `box_1 orbit_100` yielded no PSNR gain). `10%` (8-view) sparsity split was unexecuted.",
        "`shoe_1` `orbit`/`spiral` are excluded from pooled accuracy means due to verified Joint-SfM cross-take pose offset (~40-60 px), while `shoe_1` `blur_moderate_100` & `blur_heavy_100` and all `shoe_1` FPS/VRAM profiles remain included.",
        "",
        "## Table 1 Summary -- Master Comparison Across All 18 Runs + Pooled Aligned Means",
        "",
        "| Object | Experiment | Aligned | Nerf (def) PSNR | Nerf (no_app) PSNR | Splat PSNR | no_app Lift | Splat vs no_app | Nerf no_app SSIM / LPIPS | Splat SSIM / LPIPS |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in t1:
        na_str = f"{float(r['nerf_noapp_fg_psnr']):.2f}" if r["nerf_noapp_fg_psnr"] != "" else "-- (skipped)"
        dl_na = f"{float(r['delta_noapp_vs_def_db']):+.2f} dB" if r["delta_noapp_vs_def_db"] != "" else "--"
        dl_sp = f"{float(r['delta_splat_vs_noapp_db']):+.2f} dB" if r["delta_splat_vs_noapp_db"] != "" else "--"
        na_sl = f"{float(r['nerf_noapp_ssim']):.3f} / {float(r['nerf_noapp_lpips']):.3f}" if r["nerf_noapp_ssim"] != "" else "--"
        sp_sl = f"{float(r['splat_ssim']):.3f} / {float(r['splat_lpips']):.3f}"
        lines.append(
            f"| `{r['object_id']}` | `{r['experiment']}` | {r['aligned_for_accuracy']} | {float(r['nerf_def_fg_psnr']):.2f} | **{na_str}** | **{float(r['splat_fg_psnr']):.2f}** | {dl_na} | {dl_sp} | {na_sl} | {sp_sl} |"
        )

    lines.extend(
        [
            "",
            "## Table 3 Summary -- View Sparsity (`100% -> 50% -> 25%`; `10%` Unexecuted)",
            "",
            "| Object | Split (Views) | Nerf (no_app) PSNR (dB) | Nerf no_app Delta vs 100% | Splatfacto PSNR (dB) | Splat Delta vs 100% | Splat #Gaussians | Mean Gap (deg) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in t3:
        if r["status"] == "UNEXECUTED":
            lines.append(f"| `{r['object_id']}` | {r['split_pct']} ({r['train_views']}v) | UNEXECUTED | -- | UNEXECUTED | -- | -- | -- |")
        else:
            lines.append(
                f"| `{r['object_id']}` | {r['split_pct']} ({r['train_views']}v) | {float(r['nerf_noapp_fg_psnr']):.2f} | {float(r['nerf_noapp_delta_vs_100_db']):+.2f} dB | {float(r['splat_fg_psnr']):.2f} | {float(r['splat_delta_vs_100_db']):+.2f} dB | {int(r['splat_num_gaussians']):,} | {float(r['gap_mean_deg']):.2f} |"
            )

    lines.extend(
        [
            "",
            "## View-Gap vs. PSNR-Drop Correlations (`view_sparsity_gap_correlations.csv`)",
            "",
            "| Object | Nerf (def) Spearman rho | Nerf (no_app) Spearman rho | Splatfacto Spearman rho |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for r in corr:
        na_rho = r["nerfacto_no_app_spearman_rho"] if r["nerfacto_no_app_spearman_rho"] != "" else "--"
        lines.append(f"| `{r['object_id']}` | {r['nerfacto_spearman_rho']} | {na_rho} | {r['splatfacto_spearman_rho']} |")

    (BUNDLE_DIR / "IEEE_FINAL_TABLES_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote IEEE_FINAL_TABLES_SUMMARY.md.")


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_bundles_and_zip() -> None:
    if IEEE_OUT_DIR.exists():
        for item in IEEE_OUT_DIR.iterdir():
            if item.is_file():
                item.unlink()
    IEEE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    for item in BUNDLE_DIR.iterdir():
        if item.is_file():
            shutil.copy2(item, IEEE_OUT_DIR / item.name)

    b_files = sorted(p.name for p in BUNDLE_DIR.iterdir() if p.is_file())
    o_files = sorted(p.name for p in IEEE_OUT_DIR.iterdir() if p.is_file())
    if b_files != o_files:
        raise AssertionError("File list mismatch after sync!")
    for name in b_files:
        if _md5(BUNDLE_DIR / name) != _md5(IEEE_OUT_DIR / name):
            raise AssertionError(f"MD5 mismatch on synced file: {name}")

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in o_files:
            zf.write(IEEE_OUT_DIR / name, arcname=name)
    print(f"Synced {len(b_files)} MD5-identical files across ieee_bundle/ & ieee_figures_and_tables/ and updated {ZIP_PATH.name}.")


def main() -> None:
    noapp_rows = reconcile_no_app_data()
    restore_preserved_hygiene_files()
    build_tables(noapp_rows)
    build_view_sparsity_curves(noapp_rows)
    build_efficiency_pareto(noapp_rows)
    build_trajectory_blur_comparison(noapp_rows)
    update_head_to_head_and_visuals()
    write_markdown_summary(noapp_rows)
    sync_bundles_and_zip()
    print("ALL FINAL IEEE ASSETS BUILT, VERIFIED, AND SYNCED.")


if __name__ == "__main__":
    main()
