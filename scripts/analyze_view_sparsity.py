"""Analyze view sparsity degradation (100% / 50% / 25%) and critical viewpoint loss."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from colmap_binary_utils import cameras_to_spherical, estimate_object_center


SPARSITY_SPLITS = (
    ("100", "transforms_orbit_views_100.json", "orbit_100"),
    ("050", "transforms_orbit_views_050.json", "orbit_050"),
    ("025", "transforms_orbit_views_025.json", "orbit_025"),
)


def _spearman_pearson(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Pure-NumPy Pearson r and Spearman rho (averaged tie ranks)."""
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0, 0.0
    pearson = float(np.corrcoef(x, y)[0, 1])

    def _rank(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty(len(arr), dtype=np.float64)
        sorted_v = arr[order]
        i = 0
        while i < len(sorted_v):
            j = i + 1
            while j < len(sorted_v) and sorted_v[j] == sorted_v[i]:
                j += 1
            avg_rank = 0.5 * (i + j - 1) + 1.0
            ranks[order[i:j]] = avg_rank
            i = j
        return ranks

    rx, ry = _rank(x), _rank(y)
    spearman = float(np.corrcoef(rx, ry)[0, 1])
    return spearman, pearson


def _load_pose_table(split_path: Path) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], List[str], List[str]]:
    meta = json.loads(split_path.read_text(encoding="utf-8"))
    pose_map: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for fr in meta.get("frames", []):
        c2w = np.asarray(fr["transform_matrix"], dtype=np.float64)
        center = c2w[:3, 3]
        view_dir = -c2w[:3, 2]
        view_dir /= max(1e-12, float(np.linalg.norm(view_dir)))
        up_vec = c2w[:3, 1]
        pose_map[Path(fr["file_path"]).name] = (center, view_dir, up_vec)
    train_names = [Path(n).name for n in meta.get("train_filenames", [])]
    test_names = [Path(n).name for n in meta.get("test_filenames", [])]
    return pose_map, train_names, test_names


def _load_per_frame_psnr(per_frame_dir: Path | None, obj_id: str, exp_name: str, method: str) -> Dict[str, float]:
    """Load per-test-frame FG PSNR keyed by filename if profile_and_render JSON exists."""
    if per_frame_dir is None:
        return {}
    candidates = [
        per_frame_dir / f"{obj_id}_{exp_name}_{method}.json",
        per_frame_dir / obj_id / f"{exp_name}_{method}.json",
    ]
    for cand in candidates:
        if cand.is_file():
            data = json.loads(cand.read_text(encoding="utf-8"))
            return {
                Path(item["filename"]).name: float(item["fg_psnr"])
                for item in data.get("per_frame", [])
                if item.get("filename")
            }
    return {}


def analyze_object_sparsity(
    obj_id: str,
    sfm_dir: Path,
    per_frame_dir: Path | None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Compute elevation-ring retention, angular gaps, and gap-vs-PSNR-drop correlations."""
    base_split = sfm_dir / "transforms_orbit_views_100.json"
    if not base_split.is_file():
        raise FileNotFoundError(f"Missing {base_split}")

    pose_map_100, train_100, test_names = _load_pose_table(base_split)
    all_centers = np.array([v[0] for v in pose_map_100.values()], dtype=np.float64)
    all_views = np.array([v[1] for v in pose_map_100.values()], dtype=np.float64)
    up_hint = np.mean([v[2] for v in pose_map_100.values()], axis=0)
    obj_center = estimate_object_center(all_centers, all_views)
    all_names = list(pose_map_100.keys())
    az_all, el_all, _ = cameras_to_spherical(all_centers, obj_center, up_hint=up_hint)
    sph_map = {n: (float(az_all[i]), float(el_all[i])) for i, n in enumerate(all_names)}

    summary_rows: List[Dict[str, Any]] = []
    per_frame_rows: List[Dict[str, Any]] = []
    gaps_by_ratio: Dict[str, np.ndarray] = {}
    train_sph_by_ratio: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    test_views = np.array([pose_map_100[n][1] for n in test_names], dtype=np.float64)
    test_az = np.array([sph_map[n][0] for n in test_names], dtype=np.float64)
    test_el = np.array([sph_map[n][1] for n in test_names], dtype=np.float64)

    for ratio_tag, split_file, exp_name in SPARSITY_SPLITS:
        split_path = sfm_dir / split_file
        if not split_path.is_file():
            continue
        pose_map, train_names, _ = _load_pose_table(split_path)
        tr_views = np.array([pose_map[n][1] for n in train_names], dtype=np.float64)
        tr_el = np.array([sph_map[n][1] for n in train_names], dtype=np.float64)
        tr_az = np.array([sph_map[n][0] for n in train_names], dtype=np.float64)
        train_sph_by_ratio[ratio_tag] = (tr_az, tr_el)

        dots = np.clip(test_views @ tr_views.T, -1.0, 1.0)
        min_ang_deg = np.degrees(np.arccos(np.max(dots, axis=1)))
        gaps_by_ratio[ratio_tag] = min_ang_deg

        low_cnt = int(np.sum(tr_el < 25.0))
        mid_cnt = int(np.sum((tr_el >= 25.0) & (tr_el <= 55.0)))
        high_cnt = int(np.sum(tr_el > 55.0))
        n_tr = max(1, len(train_names))

        summary_rows.append(
            {
                "object_id": obj_id,
                "ratio_pct": int(ratio_tag),
                "train_views": len(train_names),
                "test_views": len(test_names),
                "ring_low_lt25": low_cnt,
                "ring_mid_25_55": mid_cnt,
                "ring_high_gt55": high_cnt,
                "ring_high_pct": round(100.0 * high_cnt / n_tr, 1),
                "gap_mean_deg": round(float(np.mean(min_ang_deg)), 2),
                "gap_median_deg": round(float(np.median(min_ang_deg)), 2),
                "gap_p90_deg": round(float(np.percentile(min_ang_deg, 90)), 2),
                "gap_max_deg": round(float(np.max(min_ang_deg)), 2),
                "worst_test_frame_idx": int(np.argmax(min_ang_deg)),
                "worst_test_filename": test_names[int(np.argmax(min_ang_deg))],
            }
        )

    psnr_nerf_100 = _load_per_frame_psnr(per_frame_dir, obj_id, "orbit_100", "nerfacto")
    psnr_nerf_025 = _load_per_frame_psnr(per_frame_dir, obj_id, "orbit_025", "nerfacto")
    psnr_3dgs_100 = _load_per_frame_psnr(per_frame_dir, obj_id, "orbit_100", "splatfacto")
    psnr_3dgs_025 = _load_per_frame_psnr(per_frame_dir, obj_id, "orbit_025", "splatfacto")

    g100 = gaps_by_ratio.get("100", np.zeros(len(test_names)))
    g050 = gaps_by_ratio.get("050", np.zeros(len(test_names)))
    g025 = gaps_by_ratio.get("025", np.zeros(len(test_names)))

    for idx, tname in enumerate(test_names):
        n_drop = (
            round(psnr_nerf_100[tname] - psnr_nerf_025[tname], 4)
            if tname in psnr_nerf_100 and tname in psnr_nerf_025
            else None
        )
        g_drop = (
            round(psnr_3dgs_100[tname] - psnr_3dgs_025[tname], 4)
            if tname in psnr_3dgs_100 and tname in psnr_3dgs_025
            else None
        )
        per_frame_rows.append(
            {
                "object_id": obj_id,
                "frame_idx": idx,
                "filename": tname,
                "test_az_deg": round(float(test_az[idx]), 2),
                "test_el_deg": round(float(test_el[idx]), 2),
                "gap_100_deg": round(float(g100[idx]), 2),
                "gap_050_deg": round(float(g050[idx]), 2),
                "gap_025_deg": round(float(g025[idx]), 2),
                "delta_gap_100_to_025_deg": round(float(g025[idx] - g100[idx]), 2),
                "nerfacto_psnr_drop_100_to_025": n_drop,
                "splatfacto_psnr_drop_100_to_025": g_drop,
            }
        )

    corr_info: Dict[str, Any] = {"object_id": obj_id}
    delta_gap = g025 - g100
    for label, p100, p025 in (
        ("nerfacto", psnr_nerf_100, psnr_nerf_025),
        ("splatfacto", psnr_3dgs_100, psnr_3dgs_025),
    ):
        valid_idx = [i for i, n in enumerate(test_names) if n in p100 and n in p025]
        if len(valid_idx) >= 3:
            drops = np.array([p100[test_names[i]] - p025[test_names[i]] for i in valid_idx])
            rho, r_val = _spearman_pearson(delta_gap[valid_idx], drops)
            corr_info[f"{label}_spearman_rho"] = round(rho, 4)
            corr_info[f"{label}_pearson_r"] = round(r_val, 4)
            corr_info[f"{label}_worst_drop_idx"] = int(valid_idx[int(np.argmax(drops))])
        else:
            corr_info[f"{label}_spearman_rho"] = None
            corr_info[f"{label}_pearson_r"] = None
            corr_info[f"{label}_worst_drop_idx"] = int(np.argmax(delta_gap))

    corr_info["train_sph_by_ratio"] = train_sph_by_ratio
    corr_info["test_az"] = test_az
    corr_info["test_el"] = test_el
    corr_info["delta_gap"] = delta_gap
    return summary_rows, per_frame_rows, corr_info


def _load_results_csvs(paths: List[Path]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for p in paths:
        if p.is_file():
            with p.open("r", encoding="utf-8") as f:
                rows.extend(list(csv.DictReader(f)))
    return rows


def _plot_figures(
    results_rows: List[Dict[str, str]],
    coverage_extras: Dict[str, Dict[str, Any]],
    output_dir: Path,
    exclude_sparsity_objects: Tuple[str, ...] = ("shoe_1",),
    ablation_rows: List[Dict[str, str]] | None = None,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping matplotlib figures ({exc})")
        return

    # 1. View Sparsity Degradation Curves (100% -> 50% -> 25%) on aligned objects
    view_counts = {"orbit_025": 20, "orbit_050": 40, "orbit_100": 80}
    sparsity_rows = [
        r for r in results_rows
        if r.get("experiment") in view_counts and r.get("object_id") not in set(exclude_sparsity_objects)
    ]
    if sparsity_rows:
        fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), dpi=300)
        metrics = [
            ("fg_psnr", "FG PSNR (dB) ↑"),
            ("ssim", "Cropped SSIM ↑"),
            ("lpips", "Masked LPIPS ↓"),
        ]
        colors = {"nerfacto": "#1f77b4", "splatfacto": "#d62728"}
        labels = {"nerfacto": "Nerfacto (default)", "splatfacto": "Splatfacto (3DGS)"}
        obj_styles = {"box_1": "--", "book_stack_1": ":"}
        objects = sorted({r["object_id"] for r in sparsity_rows})

        for ax, (col, ylabel) in zip(axes, metrics):
            for method in ("nerfacto", "splatfacto"):
                xs = [20, 40, 80]
                obj_series = []
                for obj in objects:
                    vals = []
                    for exp in ("orbit_025", "orbit_050", "orbit_100"):
                        match = [
                            r for r in sparsity_rows
                            if r["object_id"] == obj and r["experiment"] == exp and r["method"] == method
                        ]
                        vals.append(float(match[0][col]) if match and match[0].get(col) else np.nan)
                    if not all(np.isnan(vals)):
                        obj_series.append(vals)
                        ax.plot(
                            xs,
                            vals,
                            color=colors[method],
                            alpha=0.45,
                            linewidth=1.3,
                            linestyle=obj_styles.get(obj, "--"),
                            label=f"{obj} ({method})" if col == "fg_psnr" else None,
                        )
                if obj_series:
                    arr = np.asarray(obj_series, dtype=np.float64)
                    mean_v = np.nanmean(arr, axis=0)
                    std_v = np.nanstd(arr, axis=0)
                    ax.plot(
                        xs,
                        mean_v,
                        marker="o",
                        linewidth=2.4,
                        color=colors[method],
                        label=f"{labels[method]} Mean ± Std" if col == "fg_psnr" else None,
                    )
                    ax.fill_between(xs, mean_v - std_v, mean_v + std_v, color=colors[method], alpha=0.14)

            if ablation_rows:
                # Support either full 3-point nerfacto_no_app CSV rows (camera_optimizer_mode=off, use_appearance_embedding=False)
                # or legacy 80-view pilot rows (variant=nerfacto_cam_opt_off_no_app).
                full_noapp_series = []
                for obj in objects:
                    vals = []
                    for exp in ("orbit_025", "orbit_050", "orbit_100"):
                        match = [
                            ar
                            for ar in ablation_rows
                            if ar.get("object_id") == obj
                            and ar.get("experiment") == exp
                            and str(ar.get("use_appearance_embedding", "")).lower() == "false"
                            and ar.get(col)
                        ]
                        vals.append(float(match[0][col]) if match else np.nan)
                    if not all(np.isnan(vals)):
                        full_noapp_series.append((obj, vals))

                if full_noapp_series:
                    for obj, vals in full_noapp_series:
                        ax.plot(
                            xs,
                            vals,
                            color="#2ca02c",
                            alpha=0.45,
                            linewidth=1.3,
                            linestyle=obj_styles.get(obj, "--"),
                        )
                    arr_na = np.asarray([v for _, v in full_noapp_series], dtype=np.float64)
                    mean_na = np.nanmean(arr_na, axis=0)
                    std_na = np.nanstd(arr_na, axis=0)
                    ax.plot(
                        xs,
                        mean_na,
                        marker="o",
                        linewidth=2.4,
                        color="#2ca02c",
                        label="Nerfacto (cam_opt=off, no_app) Mean ± Std" if col == "fg_psnr" else None,
                    )
                    ax.fill_between(xs, mean_na - std_na, mean_na + std_na, color="#2ca02c", alpha=0.14)
                else:
                    no_app_vals = []
                    for ar in ablation_rows:
                        if ar.get("variant") == "nerfacto_cam_opt_off_no_app" and ar.get("object_id") in set(objects) and ar.get(col):
                            no_app_vals.append(float(ar[col]))
                    if no_app_vals:
                        ax.scatter(
                            [80] * len(no_app_vals),
                            no_app_vals,
                            marker="*",
                            s=120,
                            color="#2ca02c",
                            edgecolors="black",
                            linewidths=0.6,
                            zorder=5,
                            label="Nerfacto (cam_opt=off, no_app @ 80v)" if col == "fg_psnr" else None,
                        )

            ax.set_xticks([20, 40, 80])
            ax.set_xticklabels(["20\n(25%)", "40\n(50%)", "80\n(100%)"])
            ax.set_xlabel("Training Views (Orbit)")
            ax.set_ylabel(ylabel)
            ax.grid(True, linestyle=":", alpha=0.5)
        axes[0].legend(frameon=True, fontsize=7.2, loc="best")
        excl_note = f"; {', '.join(exclude_sparsity_objects)} orbit omitted (SfM pose offset)" if exclude_sparsity_objects else ""
        fig.suptitle(
            f"View Sparsity Degradation on Aligned Objects (10k Iters; 10% [8v] unexecuted{excl_note})",
            fontsize=11,
        )
        fig.tight_layout()
        out_p = output_dir / "fig_view_sparsity_curves.png"
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_p}")

    # 2. Coverage Loss Plot per Object (Azimuth x Elevation)
    for obj_id, extra in coverage_extras.items():
        tr_sph = extra.get("train_sph_by_ratio", {})
        if not tr_sph:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), dpi=300, sharex=True, sharey=True)
        for ax, ratio in zip(axes, ("100", "050", "025")):
            if ratio not in tr_sph:
                continue
            az_tr, el_tr = tr_sph[ratio]
            sc = ax.scatter(
                extra["test_az"],
                extra["test_el"],
                c=extra["delta_gap"],
                cmap="YlOrRd",
                marker="*",
                s=85,
                edgecolors="black",
                linewidths=0.4,
                label="Holdout Test",
            )
            ax.scatter(az_tr, el_tr, c="#1f77b4", s=24, alpha=0.85, label=f"Train ({len(az_tr)})")
            ax.set_title(f"Orbit {int(ratio)}% ({len(az_tr)} views)")
            ax.set_xlim(0, 360)
            ax.set_ylim(-5, 90)
            ax.set_xlabel("Azimuth (deg)")
            ax.grid(True, linestyle=":", alpha=0.5)
            if ratio == "100":
                ax.set_ylabel("Elevation (deg)")
        axes[0].legend(loc="upper right", fontsize=7.5)
        fig.colorbar(sc, ax=axes, fraction=0.02, pad=0.02, label="Δ Nearest-View Gap 100%→25% (deg)")
        fig.suptitle(f"{obj_id}: FPS Camera Coverage & Holdout Angular Gap", fontsize=11.5)
        out_cov = output_dir / f"fig_view_sparsity_coverage_{obj_id}.png"
        fig.savefig(out_cov, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_cov}")

    # 3. Efficiency vs Quality Pareto Plot (stratified by resolution/object; aligned shoe_1 blur_moderate)
    eff_rows = [
        r for r in results_rows
        if r.get("render_fps") and r.get("fg_psnr") and (
            (r.get("object_id") != "shoe_1" and r.get("experiment") == "orbit_100")
            or (r.get("object_id") == "shoe_1" and r.get("experiment") == "blur_moderate_100")
        )
    ]
    if eff_rows:
        fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=300)
        markers = {"box_1": "o", "book_stack_1": "s", "shoe_1": "^"}
        res_note = {
            "box_1": "orbit_100, 1080×1920",
            "book_stack_1": "orbit_100, 1080×1920",
            "shoe_1": "blur_mod, 1080×607",
        }
        colors = {"nerfacto": "#1f77b4", "splatfacto": "#d62728"}
        for r in eff_rows:
            obj = r["object_id"]
            m = r["method"]
            ax.scatter(
                float(r["render_fps"]),
                float(r["fg_psnr"]),
                color=colors.get(m, "gray"),
                marker=markers.get(obj, "D"),
                s=100,
                edgecolors="black",
                linewidths=0.6,
                label=f"{obj} ({res_note.get(obj, '')}) — {m}",
            )
        if ablation_rows:
            for ar in ablation_rows:
                is_pilot = ar.get("variant") == "nerfacto_cam_opt_off_no_app"
                is_full_aligned = (
                    str(ar.get("use_appearance_embedding", "")).lower() == "false"
                    and (
                        (ar.get("object_id") != "shoe_1" and ar.get("experiment") == "orbit_100")
                        or (ar.get("object_id") == "shoe_1" and ar.get("experiment") == "blur_moderate_100")
                    )
                )
                if (is_pilot or is_full_aligned) and ar.get("render_fps") and ar.get("fg_psnr"):
                    obj = ar["object_id"]
                    ax.scatter(
                        float(ar["render_fps"]),
                        float(ar["fg_psnr"]),
                        color="#2ca02c",
                        marker=markers.get(obj, "D"),
                        s=105,
                        edgecolors="black",
                        linewidths=0.7,
                        label=f"{obj} ({res_note.get(obj, '')}) — nerfacto (no_app)",
                    )
        ax.set_xscale("log")
        ax.set_xlabel("Inference Speed — Render FPS (log scale) ↑")
        ax.set_ylabel("Foreground PSNR on Held-Out Views (dB) ↑")
        ax.set_title("Quality vs. Rendering Throughput (Aligned Conditions, 10k Iters, L4 GPU)")
        ax.grid(True, which="both", linestyle=":", alpha=0.5)
        ax.legend(fontsize=7.8, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True)
        fig.tight_layout()
        out_pareto = output_dir / "fig_efficiency_pareto.png"
        fig.savefig(out_pareto, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_pareto}")


def _parse_kv(items: List[str]) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected object_id=path, got {item!r}")
        k, v = item.split("=", 1)
        out.append((k.strip(), Path(v.strip())))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze view sparsity (100/50/25%) and critical viewpoint loss.")
    p.add_argument("--sfm-dirs", nargs="+", required=True, help="object_id=/path/to/joint_sfm")
    p.add_argument("--results-csvs", nargs="*", default=[], help="Optional results.csv files for plotting")
    p.add_argument("--per-frame-dir", type=Path, default=None, help="Directory with profile_and_render JSONs")
    p.add_argument("--ablation-csvs", nargs="*", default=[], help="Optional camera_opt_ablation*.csv files for no_app overlay")
    p.add_argument("--exclude-sparsity-objects", nargs="*", default=["shoe_1"], help="Objects excluded from pooled sparsity curves")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_summary: List[Dict[str, Any]] = []
    all_per_frame: List[Dict[str, Any]] = []
    corr_rows: List[Dict[str, Any]] = []
    extras: Dict[str, Dict[str, Any]] = {}

    for obj_id, sfm_dir in _parse_kv(args.sfm_dirs):
        s_rows, pf_rows, extra = analyze_object_sparsity(obj_id, sfm_dir, args.per_frame_dir)
        all_summary.extend(s_rows)
        all_per_frame.extend(pf_rows)
        extras[obj_id] = extra
        corr_rows.append(
            {
                k: v
                for k, v in extra.items()
                if k not in {"train_sph_by_ratio", "test_az", "test_el", "delta_gap"}
            }
        )

    if all_summary:
        p1 = args.output_dir / "view_sparsity_coverage_summary.csv"
        with p1.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_summary[0].keys()))
            w.writeheader()
            w.writerows(all_summary)
        print(f"Wrote {p1}")

    if all_per_frame:
        p2 = args.output_dir / "view_sparsity_per_frame_gaps.csv"
        with p2.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_per_frame[0].keys()))
            w.writeheader()
            w.writerows(all_per_frame)
        print(f"Wrote {p2}")

    if corr_rows:
        p3 = args.output_dir / "view_sparsity_gap_correlations.csv"
        with p3.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(corr_rows[0].keys()))
            w.writeheader()
            w.writerows(corr_rows)
        print(f"Wrote {p3}")

    results_rows = _load_results_csvs([Path(x) for x in args.results_csvs])
    ablation_rows = _load_results_csvs([Path(x) for x in args.ablation_csvs])
    _plot_figures(
        results_rows,
        extras,
        args.output_dir,
        exclude_sparsity_objects=tuple(args.exclude_sparsity_objects),
        ablation_rows=ablation_rows,
    )


if __name__ == "__main__":
    main()
