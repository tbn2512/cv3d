"""Audit holdout leakage and per-condition 3D point support in joint COLMAP reconstructions."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from colmap_binary_utils import (
    infer_condition,
    read_images_bin,
    read_points3d_bin,
)

CONDITIONS = ("orbit", "spiral", "blur_moderate", "blur_heavy", "holdout")


def audit_single_sfm(object_id: str, sfm_dir: Path) -> Dict[str, object]:
    """Classify every COLMAP 3D point by its observation support across capture conditions."""
    sparse_dir = sfm_dir / "colmap" / "sparse" / "0"
    if not (sparse_dir / "images.bin").is_file():
        sparse_dir = sfm_dir / "sparse" / "0"
    images_bin = sparse_dir / "images.bin"
    points_bin = sparse_dir / "points3D.bin"
    if not images_bin.is_file() or not points_bin.is_file():
        raise FileNotFoundError(f"Missing COLMAP binary model in {sparse_dir}")

    images = read_images_bin(images_bin)
    points3d = read_points3d_bin(points_bin)

    img_to_cond: Dict[int, str] = {
        img_id: infer_condition(rec.name) for img_id, rec in images.items()
    }
    reg_counts = {c: sum(1 for v in img_to_cond.values() if v == c) for c in CONDITIONS}

    total_pts = len(points3d)
    any_holdout = 0
    holdout_only_or_triangulated_with_holdout = 0
    orbit_ge2_no_holdout = 0
    orbit_ge2_and_holdout = 0
    missing_under_orbit_only = 0
    cond_ge2 = {c: 0 for c in CONDITIONS}
    mean_errors: List[float] = []

    for pt in points3d.values():
        mean_errors.append(pt.error)
        counts = {c: 0 for c in CONDITIONS}
        for img_id in pt.image_ids:
            cond = img_to_cond.get(int(img_id), "other")
            if cond in counts:
                counts[cond] += 1

        for c in CONDITIONS:
            if counts[c] >= 2:
                cond_ge2[c] += 1

        has_holdout = counts["holdout"] >= 1
        if has_holdout:
            any_holdout += 1
        if counts["orbit"] >= 2 and not has_holdout:
            orbit_ge2_no_holdout += 1
        elif counts["orbit"] >= 2 and has_holdout:
            orbit_ge2_and_holdout += 1
        if counts["orbit"] < 2:
            missing_under_orbit_only += 1
            if has_holdout:
                holdout_only_or_triangulated_with_holdout += 1

    denom = max(1, total_pts)
    return {
        "object_id": object_id,
        "registered_images": len(images),
        "reg_orbit": reg_counts["orbit"],
        "reg_spiral": reg_counts["spiral"],
        "reg_blur_moderate": reg_counts["blur_moderate"],
        "reg_blur_heavy": reg_counts["blur_heavy"],
        "reg_holdout": reg_counts["holdout"],
        "total_points3d": total_pts,
        "mean_reproj_error_px": round(float(sum(mean_errors) / denom), 4) if total_pts else 0.0,
        "pts_with_any_holdout": any_holdout,
        "pct_with_any_holdout": round(100.0 * any_holdout / denom, 2),
        "pts_orbit_only_ge2_no_holdout": orbit_ge2_no_holdout,
        "pct_orbit_only_ge2_no_holdout": round(100.0 * orbit_ge2_no_holdout / denom, 2),
        "pts_orbit_ge2_and_holdout": orbit_ge2_and_holdout,
        "pct_orbit_ge2_and_holdout": round(100.0 * orbit_ge2_and_holdout / denom, 2),
        "pts_missing_under_orbit_only": missing_under_orbit_only,
        "pct_missing_under_orbit_only": round(100.0 * missing_under_orbit_only / denom, 2),
        "pts_non_orbit_assisted_by_holdout": holdout_only_or_triangulated_with_holdout,
        "pts_spiral_ge2": cond_ge2["spiral"],
        "pts_blur_moderate_ge2": cond_ge2["blur_moderate"],
        "pts_blur_heavy_ge2": cond_ge2["blur_heavy"],
    }


def _parse_kv(items: List[str]) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected object_id=path, got {item!r}")
        k, v = item.split("=", 1)
        out.append((k.strip(), Path(v.strip())))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Audit joint COLMAP 3D point provenance and holdout leakage.")
    p.add_argument(
        "--sfm-dirs",
        nargs="+",
        required=True,
        help="Pairs of object_id=/path/to/joint_sfm",
    )
    p.add_argument("--output-csv", type=Path, required=True)
    args = p.parse_args()

    rows = [audit_single_sfm(obj_id, sfm_dir) for obj_id, sfm_dir in _parse_kv(args.sfm_dirs)]
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with args.output_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {args.output_csv}")
    print("\n| Object | Total 3D Pts | Any Holdout Obs | Orbit>=2 (No Holdout) | Missing Under Orbit-Only |")
    print("|---|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['object_id']} | {r['total_points3d']:,} | "
            f"{r['pts_with_any_holdout']:,} ({r['pct_with_any_holdout']}%) | "
            f"{r['pts_orbit_only_ge2_no_holdout']:,} ({r['pct_orbit_only_ge2_no_holdout']}%) | "
            f"{r['pts_missing_under_orbit_only']:,} ({r['pct_missing_under_orbit_only']}%) |"
        )


if __name__ == "__main__":
    main()
