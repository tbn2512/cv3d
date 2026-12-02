"""Ingest Roadmap 2 Colab L4 results bundle (CSVs, turntable videos, .ply/.splat) into the local repository.

After executing ``notebooks/cv3d_roadmap2_experiments_and_demo.ipynb`` on Google Colab Pro L4,
download ``roadmap2_results_bundle.zip`` (or point to the extracted folder) and run:

    python scripts/ingest_roadmap2_results.py --bundle path/to/roadmap2_results_bundle.zip

This script copies verified CSVs into ``professor_feedback/``, turntable MP4/GIF videos
into ``demo/videos/``, 3D ``.splat``/``.ply`` exports into ``demo/assets/``, and rebuilds
the interactive demo manifest (``demo/viewer/manifest.json``).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent


def _csv_to_markdown(csv_path: Path, heading: str, max_rows: int = 40) -> str:
    """Format a CSV file as a compact Markdown table for quick report updates."""
    if not csv_path.is_file():
        return ""
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return ""
    cols = list(rows[0].keys())
    lines = [f"### {heading} (`{csv_path.name}`)", ""]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join("---" for _ in cols) + " |")
    for r in rows[:max_rows]:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    if len(rows) > max_rows:
        lines.append(f"\n*Showing {max_rows} of {len(rows)} rows; see `{csv_path.name}` for full table.*")
    lines.append("")
    return "\n".join(lines)


def build_roadmap2_summary_md(pf_dir: Path, copied: Dict[str, List[str]]) -> str:
    """Build a ready-to-paste Markdown summary of ingested Roadmap 2 GPU metrics and demo assets."""
    sections = [
        "# Roadmap 2 Ingested GPU Results & Demo Summary",
        "",
        "Ready-to-paste metrics for updating `CVD3_report.docx` and verifying `demo/viewer/index.html`.",
        "",
    ]
    csv_specs = [
        ("rejection_mask_ablation.csv", "Priority #1: `rejection_sample_mask=True` Ablation"),
        ("train_only_colmap_no_app.csv", "Priority #2A: Train-Only COLMAP (`nerfacto no_app`)"),
        ("convergence_30k_no_app.csv", "Priority #2A: 30,000-Iteration Check (`nerfacto no_app`)"),
        ("cropped_lpips_all.csv", "Priority #2B: Full vs. Bbox-Cropped AlexNet LPIPS Backfill"),
    ]
    any_csv = False
    for fname, heading in csv_specs:
        md = _csv_to_markdown(pf_dir / fname, heading)
        if md:
            any_csv = True
            sections.append(md)
    if not any_csv:
        sections.append("_No Roadmap 2 metric CSVs found in this bundle._\n")

    sections.append("## Ingested Media & 3D Assets")
    sections.append(f"- **Videos (`demo/videos/`):** {', '.join(copied['videos']) if copied['videos'] else 'None in bundle'}")
    sections.append(f"- **3D Assets (`demo/assets/`):** {', '.join(copied['assets_3d']) if copied['assets_3d'] else 'None in bundle'}")
    sections.append(f"- **Figures (`professor_feedback/ieee_bundle/`):** {', '.join(copied['figures']) if copied['figures'] else 'None in bundle'}")
    sections.append("")
    return "\n".join(sections)


def ingest_bundle(bundle_path: Path, repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    """Extract/sync Roadmap 2 outputs from a zip archive or folder into the repository."""
    if not bundle_path.exists():
        raise FileNotFoundError(f"Bundle not found: {bundle_path}")

    pf_dir = repo_root / "professor_feedback"
    vid_dir = repo_root / "demo" / "videos"
    asset_dir = repo_root / "demo" / "assets"
    pf_dir.mkdir(parents=True, exist_ok=True)
    vid_dir.mkdir(parents=True, exist_ok=True)
    asset_dir.mkdir(parents=True, exist_ok=True)

    copied: Dict[str, List[str]] = {
        "csv_json": [],
        "videos": [],
        "assets_3d": [],
        "figures": [],
        "renders": [],
    }

    def _sync_from_dir(src_root: Path) -> None:
        all_files = sorted(p for p in src_root.rglob("*") if p.is_file())
        has_named_ply = any(
            p.suffix.lower() == ".ply" and p.name.lower() != "splat.ply" for p in all_files
        )
        for p in all_files:
            ext = p.suffix.lower()
            rel_parts = p.relative_to(src_root).parts
            if ext in {".csv", ".json"} and p.name != "manifest.json":
                dst = pf_dir / p.name
                shutil.copy2(p, dst)
                copied["csv_json"].append(p.name)
            elif ext in {".mp4", ".gif"}:
                dst = vid_dir / p.name
                shutil.copy2(p, dst)
                copied["videos"].append(p.name)
            elif ext in {".splat", ".ply"}:
                if ext == ".ply" and p.name.lower() == "splat.ply" and has_named_ply:
                    continue
                dst = asset_dir / p.name
                shutil.copy2(p, dst)
                copied["assets_3d"].append(p.name)
            elif ext == ".png" and p.name.startswith("fig_"):
                for folder in (pf_dir / "ieee_bundle", pf_dir / "ieee_figures_and_tables"):
                    if folder.is_dir():
                        shutil.copy2(p, folder / p.name)
                copied["figures"].append(p.name)
            elif ext == ".png" and "renders_rejection_mask" in rel_parts:
                idx = rel_parts.index("renders_rejection_mask")
                dst = pf_dir.joinpath(*rel_parts[idx:])
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
                copied["renders"].append(Path(*rel_parts[idx:]).as_posix())

    if bundle_path.is_file() and bundle_path.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory(prefix="cv3d_r2_") as tmp:
            with zipfile.ZipFile(bundle_path, "r") as zf:
                zf.extractall(tmp)
            _sync_from_dir(Path(tmp))
    elif bundle_path.is_dir():
        _sync_from_dir(bundle_path)
    else:
        raise ValueError(f"Expected a .zip archive or directory, got: {bundle_path}")

    # Rebuild full demo manifest via build_demo_manifest so gif_url and all sections stay intact
    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    import build_demo_manifest

    build_demo_manifest.build_manifest(repo_root)

    summary_md_path = pf_dir / "roadmap2_summary.md"
    summary_text = build_roadmap2_summary_md(pf_dir, copied)
    summary_md_path.write_text(summary_text, encoding="utf-8")
    copied["summary_md"] = [str(summary_md_path)]

    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Roadmap 2 Colab results bundle into the repo.")
    parser.add_argument("--bundle", type=Path, required=True, help="Path to roadmap2_results_bundle.zip or directory")
    args = parser.parse_args()
    summary = ingest_bundle(args.bundle)
    print(json.dumps(summary, indent=2))
    md_paths = summary.get("summary_md", [])
    if md_paths and Path(md_paths[0]).is_file():
        print("\n" + Path(md_paths[0]).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
