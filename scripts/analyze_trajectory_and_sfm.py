"""Analyze camera coverage, trajectory smoothness, test-view proximity, and COLMAP quality."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from colmap_binary_utils import (
    cameras_to_spherical,
    estimate_object_center,
    infer_condition,
    read_images_bin,
    read_points3d_bin,
)

CONDITIONS = ("orbit", "spiral", "blur_moderate", "blur_heavy", "holdout")
EXPECTED_COUNTS = {
    "orbit": 80,
    "spiral": 80,
    "blur_moderate": 80,
    "blur_heavy": 80,
    "holdout": 42,
}


def _frame_sort_key(filename: str) -> Tuple[int, str]:
    m = re.search(r"(\d+)(?=\.[^.]+$)", filename)
    return (int(m.group(1)) if m else 0, filename)


def _azimuth_max_gap_deg(az_deg: np.ndarray) -> float:
    if len(az_deg) < 2:
        return 360.0
    s = np.sort(az_deg % 360.0)
    diffs = np.diff(s)
    wrap_gap = (360.0 - s[-1]) + s[0]
    return float(max(float(np.max(diffs)), float(wrap_gap)))


def _find_manifest_csv(manifests_dir: Optional[Path], object_id: str, cond: str) -> Optional[Path]:
    if manifests_dir is None or not manifests_dir.is_dir():
        return None
    cand_names = [
        f"{object_id}_{cond}_clean_audit.csv",
        f"{object_id}_{cond}_audit.csv",
        f"{cond}_clean_audit.csv",
        f"{cond}_audit.csv",
    ]
    if cond == "orbit":
        cand_names.extend([f"{object_id}_orbit_clean_audit.csv", "orbit_audit.csv"])
    elif cond == "spiral":
        cand_names.extend([f"{object_id}_spiral_clean_audit.csv", "spiral_audit.csv"])
    for name in cand_names:
        p = manifests_dir / name
        if p.is_file():
            return p
    return None


def _laplacian_stats(csv_path: Optional[Path]) -> Tuple[Optional[float], Optional[float]]:
    if csv_path is None or not csv_path.is_file():
        return None, None
    kept_vals: List[float] = []
    all_vals: List[float] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_v = row.get("laplacian_var")
            if raw_v is None or raw_v == "":
                continue
            v = float(raw_v)
            all_vals.append(v)
            keep_flag = str(row.get("keep", "")).strip().lower()
            if keep_flag in ("true", "1", "yes"):
                kept_vals.append(v)
    vals = kept_vals if kept_vals else all_vals
    if not vals:
        return None, None
    arr = np.asarray(vals, dtype=np.float64)
    iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
    return round(float(np.median(arr)), 2), round(iqr, 2)


def _colmap_stats_by_condition(
    sfm_dir: Path,
) -> Dict[str, Dict[str, float]]:
    """Compute per-condition triangulated obs/image, point reprojection error, and track length."""
    sparse_dir = sfm_dir / "colmap" / "sparse" / "0"
    if not (sparse_dir / "images.bin").is_file():
        sparse_dir = sfm_dir / "sparse" / "0"
    img_bin = sparse_dir / "images.bin"
    pts_bin = sparse_dir / "points3D.bin"
    if not img_bin.is_file() or not pts_bin.is_file():
        return {}

    images = read_images_bin(img_bin)
    points3d = read_points3d_bin(pts_bin)

    img_cond: Dict[int, str] = {iid: infer_condition(rec.name) for iid, rec in images.items()}
    obs_per_cond: Dict[str, List[int]] = {c: [] for c in CONDITIONS}
    for rec in images.values():
        c = infer_condition(rec.name)
        if c in obs_per_cond:
            obs_per_cond[c].append(int(np.sum(rec.point3D_ids >= 0)))

    pt_errors: Dict[str, List[float]] = {c: [] for c in CONDITIONS}
    pt_tracks: Dict[str, List[int]] = {c: [] for c in CONDITIONS}
    for pt in points3d.values():
        seen_conds = {img_cond.get(int(iid), "other") for iid in pt.image_ids}
        tlen = len(pt.image_ids)
        for c in seen_conds:
            if c in pt_errors:
                pt_errors[c].append(pt.error)
                pt_tracks[c].append(tlen)

    out: Dict[str, Dict[str, float]] = {}
    for c in CONDITIONS:
        out[c] = {
            "mean_obs_per_img": round(float(np.mean(obs_per_cond[c])), 1) if obs_per_cond[c] else 0.0,
            "mean_reproj_err_px": round(float(np.mean(pt_errors[c])), 4) if pt_errors[c] else 0.0,
            "mean_track_len": round(float(np.mean(pt_tracks[c])), 2) if pt_tracks[c] else 0.0,
        }
    return out


def analyze_object(
    object_id: str,
    sfm_dir: Path,
    manifests_dir: Optional[Path],
    output_dir: Path,
) -> None:
    """Run full trajectory, test-proximity, and COLMAP diagnostics for one object."""
    transforms_path = sfm_dir / "transforms.json"
    if not transforms_path.is_file():
        raise FileNotFoundError(f"Missing {transforms_path}")
    meta = json.loads(transforms_path.read_text(encoding="utf-8"))
    frames = meta.get("frames", [])
    if not frames:
        raise SystemExit(f"No frames in {transforms_path}")

    # Load canonical test filenames if split exists; else use all holdout frames
    test_names_set = set()
    split_100 = sfm_dir / "transforms_orbit_views_100.json"
    if split_100.is_file():
        s_meta = json.loads(split_100.read_text(encoding="utf-8"))
        test_names_set = {Path(n).name for n in s_meta.get("test_filenames", [])}

    names: List[str] = []
    conds: List[str] = []
    centers: List[np.ndarray] = []
    view_dirs: List[np.ndarray] = []
    ups: List[np.ndarray] = []

    for fr in frames:
        fname = Path(fr["file_path"]).name
        c2w = np.asarray(fr["transform_matrix"], dtype=np.float64)
        c = c2w[:3, 3]
        v = -c2w[:3, 2]
        v /= max(1e-12, float(np.linalg.norm(v)))
        names.append(fname)
        conds.append(infer_condition(fname))
        centers.append(c)
        view_dirs.append(v)
        ups.append(c2w[:3, 1])

    centers_arr = np.asarray(centers, dtype=np.float64)
    views_arr = np.asarray(view_dirs, dtype=np.float64)
    up_hint = np.mean(np.asarray(ups, dtype=np.float64), axis=0)
    obj_center = estimate_object_center(centers_arr, views_arr)
    az_all, el_all, rad_all = cameras_to_spherical(centers_arr, obj_center, up_hint=up_hint)

    hold_idx = [i for i, c in enumerate(conds) if c == "holdout"]
    median_hold_rad = float(np.median(rad_all[hold_idx])) if hold_idx else float(np.median(rad_all))
    norm_rad = max(1e-8, median_hold_rad)

    if test_names_set:
        test_idx = [i for i, n in enumerate(names) if n in test_names_set]
    else:
        test_idx = hold_idx
    test_centers = centers_arr[test_idx]
    test_views = views_arr[test_idx]
    test_names = [names[i] for i in test_idx]

    sfm_stats = _colmap_stats_by_condition(sfm_dir)

    diag_rows: List[Dict[str, Any]] = []
    prox_rows: List[Dict[str, Any]] = []
    cond_spherical: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for cond in CONDITIONS:
        idxs = [i for i, c in enumerate(conds) if c == cond]
        if not idxs:
            continue
        idxs_sorted = sorted(idxs, key=lambda i: _frame_sort_key(names[i]))
        c_pts = centers_arr[idxs_sorted]
        v_pts = views_arr[idxs_sorted]
        az_c = az_all[idxs_sorted]
        el_c = el_all[idxs_sorted]
        r_c = rad_all[idxs_sorted] / norm_rad
        cond_spherical[cond] = (az_c, el_c, r_c)

        # Consecutive-frame spacing & angular smoothness
        if len(c_pts) >= 2:
            steps = np.linalg.norm(np.diff(c_pts, axis=0), axis=1) / norm_rad
            step_mean = float(np.mean(steps))
            step_std = float(np.std(steps))
            step_cv = step_std / max(1e-12, step_mean)
        else:
            steps = np.zeros((0,), dtype=np.float64)
            step_mean, step_cv = 0.0, 0.0

        if len(v_pts) >= 3:
            v_second_diff = np.linalg.norm(v_pts[2:] - 2.0 * v_pts[1:-1] + v_pts[:-2], axis=1)
            ang_jitter = float(np.mean(v_second_diff))
        else:
            ang_jitter = 0.0

        # Test-to-train nearest viewpoint proximity
        if cond != "holdout" and len(test_views) > 0:
            dots = np.clip(test_views @ v_pts.T, -1.0, 1.0)
            nearest_ang = np.degrees(np.arccos(np.max(dots, axis=1)))
            dists = np.linalg.norm(test_centers[:, None, :] - c_pts[None, :, :], axis=2) / norm_rad
            nearest_dist = np.min(dists, axis=1)
            for ti, tname in enumerate(test_names):
                prox_rows.append(
                    {
                        "object_id": object_id,
                        "condition": cond,
                        "test_filename": tname,
                        "nearest_angle_deg": round(float(nearest_ang[ti]), 3),
                        "nearest_norm_dist": round(float(nearest_dist[ti]), 4),
                    }
                )
            prox_ang_mean = round(float(np.mean(nearest_ang)), 2)
            prox_ang_p90 = round(float(np.percentile(nearest_ang, 90)), 2)
            prox_dist_mean = round(float(np.mean(nearest_dist)), 4)
        else:
            prox_ang_mean, prox_ang_p90, prox_dist_mean = None, None, None

        lap_med, lap_iqr = _laplacian_stats(_find_manifest_csv(manifests_dir, object_id, cond))
        col_c = sfm_stats.get(cond, {})
        expected = EXPECTED_COUNTS[cond]

        diag_rows.append(
            {
                "object_id": object_id,
                "condition": cond,
                "submitted": expected,
                "registered": len(idxs_sorted),
                "reg_pct": round(100.0 * len(idxs_sorted) / expected, 1),
                "el_min_deg": round(float(np.min(el_c)), 1),
                "el_median_deg": round(float(np.median(el_c)), 1),
                "el_max_deg": round(float(np.max(el_c)), 1),
                "el_iqr_deg": round(float(np.percentile(el_c, 75) - np.percentile(el_c, 25)), 1),
                "az_max_gap_deg": round(_azimuth_max_gap_deg(az_c), 1),
                "norm_radius_mean": round(float(np.mean(r_c)), 3),
                "norm_radius_std": round(float(np.std(r_c)), 3),
                "step_mean_norm": round(step_mean, 4),
                "step_cv": round(step_cv, 3),
                "ray_jitter": round(ang_jitter, 4),
                "test_nearest_ang_mean_deg": prox_ang_mean,
                "test_nearest_ang_p90_deg": prox_ang_p90,
                "test_nearest_dist_mean": prox_dist_mean,
                "colmap_obs_per_img": col_c.get("mean_obs_per_img"),
                "colmap_reproj_err_px": col_c.get("mean_reproj_err_px"),
                "colmap_track_len": col_c.get("mean_track_len"),
                "laplacian_median": lap_med,
                "laplacian_iqr": lap_iqr,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    diag_csv = output_dir / f"{object_id}_trajectory_sfm_diagnostics.csv"
    with diag_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(diag_rows[0].keys()))
        w.writeheader()
        w.writerows(diag_rows)
    print(f"Wrote {diag_csv}")

    if prox_rows:
        prox_csv = output_dir / f"{object_id}_test_proximity.csv"
        with prox_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(prox_rows[0].keys()))
            w.writeheader()
            w.writerows(prox_rows)
        print(f"Wrote {prox_csv}")

    # Optional 300-DPI polar coverage plot
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        train_conds = [c for c in ("orbit", "spiral", "blur_moderate", "blur_heavy") if c in cond_spherical]
        if train_conds:
            fig, axes = plt.subplots(
                1,
                len(train_conds),
                figsize=(3.5 * len(train_conds), 3.6),
                subplot_kw={"projection": "polar"},
                dpi=300,
            )
            if len(train_conds) == 1:
                axes = [axes]
            test_az_rad = np.radians(az_all[test_idx])
            test_zenith = 90.0 - el_all[test_idx]

            for ax, cond in zip(axes, train_conds):
                az_c, el_c, _ = cond_spherical[cond]
                ax.scatter(
                    np.radians(az_c),
                    90.0 - el_c,
                    s=18,
                    alpha=0.85,
                    color="#1f77b4",
                    label=f"{cond} ({len(az_c)})",
                )
                ax.scatter(
                    test_az_rad,
                    test_zenith,
                    s=36,
                    marker="*",
                    color="#d62728",
                    edgecolors="black",
                    linewidths=0.3,
                    label=f"test ({len(test_idx)})",
                )
                ax.set_ylim(0, 90)
                ax.set_yticks([30, 60, 90])
                ax.set_yticklabels(["60°", "30°", "0°"], fontsize=7)
                ax.set_title(cond, fontsize=10, pad=22)
                ax.legend(loc="lower right", fontsize=7, frameon=True)
            fig.suptitle(f"{object_id}: Polar Camera Hemisphere Coverage (Elevation Rings vs. Holdout Test)", fontsize=11, y=1.03)
            fig.tight_layout()
            out_fig = output_dir / f"fig_{object_id}_polar_coverage.png"
            fig.savefig(out_fig, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved {out_fig}")
    except Exception as exc:
        print(f"Skipping polar plot ({exc})")


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze camera trajectory coverage, smoothness, and COLMAP quality.")
    p.add_argument("--object-id", required=True)
    p.add_argument("--sfm-dir", type=Path, required=True)
    p.add_argument("--manifests-dir", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    analyze_object(args.object_id, args.sfm_dir, args.manifests_dir, args.output_dir)


if __name__ == "__main__":
    main()
