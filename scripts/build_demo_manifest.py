"""Build demo/viewer/manifest.json indexing all local renders, videos, IEEE figures, 3D assets, and metrics."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
PF_DIR = REPO_ROOT / "professor_feedback"
DEMO_DIR = REPO_ROOT / "demo"


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_manifest(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    pf_dir = repo_root / "professor_feedback"
    demo_dir = repo_root / "demo"
    renders_root = pf_dir / "renders_no_app"
    pf_metrics_no_app = pf_dir / "per_frame_metrics_no_app"
    vid_dir = demo_dir / "videos"
    asset_dir = demo_dir / "assets"

    # 1. Index all interactive render comparison pairs
    comparisons: List[Dict[str, Any]] = []
    if renders_root.is_dir():
        for obj_dir in sorted(p for p in renders_root.iterdir() if p.is_dir()):
            obj = obj_dir.name
            for run_dir in sorted(p for p in obj_dir.iterdir() if p.is_dir()):
                exp = run_dir.name[:-len("_nerfacto")] if run_dir.name.endswith("_nerfacto") else run_dir.name
                m_path = pf_metrics_no_app / f"{obj}_{exp}_nerfacto.json"
                m_data = json.loads(m_path.read_text(encoding="utf-8")) if m_path.is_file() else {}
                pf_map = {int(fr["frame_idx"]): fr for fr in m_data.get("per_frame", [])}
                frames = []
                for fidx in (0, 5, 10, 15, 20, 25):
                    tag = f"frame_{fidx:04d}"
                    if not (run_dir / f"{tag}_pred_raw.png").is_file():
                        continue
                    rel_base = f"../../professor_feedback/renders_no_app/{obj}/{run_dir.name}/{tag}"
                    fr_m = pf_map.get(fidx, {})
                    frames.append(
                        {
                            "frame_idx": fidx,
                            "label": f"f{fidx:02d}",
                            "gt_raw": f"{rel_base}_gt_raw.png",
                            "gt_masked": f"{rel_base}_gt_masked.png",
                            "pred_masked": f"{rel_base}_pred_masked.png",
                            "pred_raw": f"{rel_base}_pred_raw.png",
                            "fg_psnr": fr_m.get("fg_psnr"),
                            "ssim": fr_m.get("ssim"),
                            "lpips": fr_m.get("lpips"),
                        }
                    )
                if frames:
                    comparisons.append(
                        {
                            "object_id": obj,
                            "experiment": exp,
                            "summary": m_data.get("metrics", {}),
                            "frames": frames,
                        }
                    )

    # 2. Index demo videos
    videos: List[Dict[str, Any]] = []
    if vid_dir.is_dir():
        for mp4 in sorted(vid_dir.glob("*.mp4")):
            gif_p = mp4.with_suffix(".gif")
            videos.append(
                {
                    "name": mp4.stem.replace("_", " ").title(),
                    "filename": mp4.name,
                    "url": f"../videos/{mp4.name}",
                    "gif_url": f"../videos/{gif_p.name}" if gif_p.is_file() else None,
                    "size_mb": round(mp4.stat().st_size / (1024.0 * 1024.0), 2),
                }
            )

    # 3. Index 3D .splat / .ply assets (.splat prioritized first for fast WebGL loading)
    assets_3d: List[Dict[str, Any]] = []
    if asset_dir.is_dir():
        asset_files = sorted(
            (p for p in asset_dir.glob("*") if p.suffix.lower() in {".splat", ".ply"}),
            key=lambda p: (0 if p.suffix.lower() == ".splat" else 1, p.name),
        )
        for p in asset_files:
            assets_3d.append(
                {
                    "name": p.name,
                    "url": f"../assets/{p.name}",
                    "format": p.suffix.lstrip(".").lower(),
                    "size_mb": round(p.stat().st_size / (1024.0 * 1024.0), 2),
                }
            )

    # 4. Key forensic & IEEE figures
    fig_specs = [
        ("Nerfacto Billboard Trap (rejection_sample_mask=True)", "fig_nerfacto_rejection_mask_trap.png"),
        ("Rejection-Mask Ablation Recovery (box_1)", "fig_rejection_mask_ablation_box_1.png"),
        ("shoe_1 Static-Desk Physical Rotation Proof", "fig_shoe_1_physical_rotation_proof.png"),
        ("Head-to-Head: box_1 (f00)", "fig_head_to_head_box_1_f00.png"),
        ("Head-to-Head: book_stack_1 (f10)", "fig_head_to_head_book_stack_1_f10.png"),
        ("Sparsity Curves (80 -> 40 -> 20 Views)", "fig_view_sparsity_curves.png"),
        ("Efficiency Pareto Frontier (L4 GPU)", "fig_efficiency_pareto.png"),
        ("Trajectory & Motion Blur Sensitivity", "fig_trajectory_blur_comparison.png"),
        ("Splatfacto Sparsity Strip: box_1", "fig_sparsity_strip_box_1_splatfacto.png"),
    ]
    figures = []
    for title, fname in fig_specs:
        if (pf_dir / "ieee_bundle" / fname).is_file():
            figures.append({"title": title, "url": f"../../professor_feedback/ieee_bundle/{fname}"})

    # 5. Master benchmark & forensics tables
    master_table = _read_csv(pf_dir / "ieee_bundle" / "table_1_master_benchmark.csv")
    shoe_forensics_p = pf_dir / "shoe_1_physical_rotation_forensics.json"
    shoe_forensics = (
        json.loads(shoe_forensics_p.read_text(encoding="utf-8")).get("summary_by_condition", {})
        if shoe_forensics_p.is_file()
        else {}
    )
    mask_forensics = _read_csv(pf_dir / "rejection_mask_trap_forensics.csv")

    manifest = {
        "project": "From Photos to 3D: An Empirical Benchmark of Nerfacto and 3D Gaussian Splatting Under Casual Smartphone Capture",
        "comparisons": comparisons,
        "videos": videos,
        "assets_3d": assets_3d,
        "figures": figures,
        "master_benchmark": master_table,
        "shoe_physical_rotation": shoe_forensics,
        "rejection_mask_forensics": mask_forensics,
    }
    out_path = demo_dir / "viewer" / "manifest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    m = build_manifest()
    print(
        f"Built demo/viewer/manifest.json: {len(m['comparisons'])} runs, "
        f"{len(m['videos'])} videos, {len(m['figures'])} figures, {len(m['assets_3d'])} 3D assets"
    )


if __name__ == "__main__":
    main()
