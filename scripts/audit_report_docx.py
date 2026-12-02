"""Apply and audit verified formatting, naming, and scientific consistency fixes on CVD3_report.docx.

Operates via exact, assertion-checked XML text-run replacements directly on
``word/document.xml`` while preserving all OOXML namespaces, two-column IEEE layout,
embedded fonts, OMML math equations, styles, relationships, and embedded figures
byte-for-byte. Supports idempotent re-runs and a read-only ``--audit-only`` mode.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
from xml.sax.saxutils import escape as xml_escape

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCX = REPO_ROOT / "CVD3_report.docx"
DEFAULT_SHOE_CSV = REPO_ROOT / "results" / "shoe_1_physical_rotation_forensics.csv"

# Each entry: (old_candidates, canonical_new_text, expected_occurrences)
# Entries wrapped in >...< match XML tag boundaries directly without escaping >/<.
ReplacementRule = Tuple[Tuple[str, ...], str, int]

POLISH_RULES: List[ReplacementRule] = [
    # 1. Co-author block check
    (("First Author", "To Bich Ngoc", "Bich Ngoc To"), "Bich Ngoc To", 1),

    # 2. Section & subsection heading formatting fixes
    (("I. introduction",), "I. Introduction", 1),
    (("Implicit Neural Radiance Fields",), "A. Implicit Neural Radiance Fields", 1),

    # 3. Typo, punctuation, & metadata scope fixes
    (("rendering.  Despite",), "rendering. Despite", 1),
    (("cross-session lightning drift",), "cross-session lighting drift", 1),
    (("and no_apps reruns.",), "and no_app reruns.", 1),
    (("14.08 dB FG- PSNR",), "14.08 dB FG-PSNR", 1),
    (
        ("lower sensor noise at ISO 64 on blurred book_stack_1 takes may also partially mask this drop in pixel-wise PSNR.",),
        "lower sensor noise at ISO 64 on blurred takes (verified across all objects via ProRes QuickTime tags) may also partially mask this drop in pixel-wise PSNR.",
        1,
    ),
    (
        ("Matte books; Nov 06 warm vs. Nov 11 daylight",),
        "Matte books; 2-session (Nov 06 evening & Nov 11 afternoon, locked 5500 K WB)",
        1,
    ),

    # 4. Full-frame masked LPIPS background dilution disclosure + tight-bbox backfill (Section III-E)
    (
        (
            "and full-frame masked AlexNet LPIPS [36] on [−1, 1]. Because zeroed black background occupies 71.3%–77.0% of holdout pixels (box_1 77.0%, book_stack_1 71.3%, shoe_1 72.4%), absolute full-frame LPIPS is diluted while preserving relative blur rankings; scripts/profile_and_render.py additionally logs ±10 px bbox-cropped LPIPS.",
            "and masked AlexNet LPIPS [36] on [−1, 1].",
        ),
        "and full-frame masked AlexNet LPIPS [36] on [−1, 1]. Because zeroed black background occupies 71.0%–77.2% of holdout pixels across the no_app suite (box_1 77.2%, book_stack_1 71.0%, shoe_1 72.2%), backfilling ±10 px tight-bbox cropped AlexNet LPIPS across all 14 no_app baselines raises LPIPS by 1.84×–3.32× (box_1 2.92×–3.32×, e.g., 0.1029 → 0.3412 on orbit_100; book_stack_1 2.25×–2.32×, 0.0737 → 0.1658; shoe_1 1.84×–1.85×) while strictly preserving blur degradation rankings (box_1 cropped LPIPS: 0.3412 → 0.3462 → 0.4090; scripts/profile_and_render.py and scripts/compute_cropped_lpips.py).",
        1,
    ),

    # 5. Reconcile 30k default-settings qualifier & Train-Only COLMAP no_app control
    (
        ("The longer schedule therefore offers no benefit, and the 10,000-iteration budget does not disadvantage either method.",),
        "The longer schedule therefore offers no benefit under these default settings, confirming 10k convergence for Splatfacto and Default Nerfacto (a calibrated no_app 30k control is included in our verification suite).",
        1,
    ),
    (
        ("Although minor pose coupling cannot be ruled out, Joint-SfM primarily provides a denser initialization advantage of ~1.7 dB for Splatfacto.",),
        "To isolate this effect without appearance-embedding confounding, we also ran a calibrated no_app Train-Only COLMAP control on box_1 orbit_100 (582.92 s, masked training; Table VII): FG-PSNR reached 16.50 dB (0.590 SSIM, 0.1216 full / 0.4031 cropped LPIPS, 0.21 FPS), a −2.11 dB drop below Joint-SfM no_app (18.61 dB). Although minor pose coupling cannot be ruled out, Joint-SfM primarily imparts a consistent ~1.7–2.1 dB dense-seed prior advantage rather than substantial pose leakage.",
        1,
    ),

    # 6. Explain rejection_sample_mask=True near-camera billboard trap + verified recovery (Section IV-C & Conclusion)
    (
        ("Without per-image appearance embeddings, the hash-grid representation appears more prone to geometric breakdown once view coverage becomes sparse.",),
        "Inspecting unmasked holdout renders (scripts/analyze_rejection_mask_trap.py) reveals opaque near-camera billboards facing training cameras at ≤40 views (99.3%–99.9% non-black unsupervised background energy), identifying Nerfacto's default rejection_sample_mask=True—which drops all mask==0 rays and removes free-space density carving—as the root cause. A controlled eval-only-mask ablation on box_1 (no_app, cam_opt=off, 10k iters, identical foreground evaluation masks via scripts/prepare_nomask_transforms.py; Table VII) confirms complete recovery: keeping full-scene background rays during training lifts 40-view orbit_050 FG-PSNR from 11.04 to 24.02 dB (+12.98 dB; 0.664 SSIM, 0.088 full / 0.275 cropped LPIPS) and 80-view orbit_100 from 18.61 to 24.24 dB (+5.63 dB; 0.672 SSIM, 0.087 full / 0.274 cropped LPIPS), matching or slightly exceeding Splatfacto (21.63 and 23.76 dB).",
        1,
    ),
    (
        ("whereas calibrated Nerfacto requires denser captures near 80 views;",),
        "whereas masked calibrated Nerfacto requires denser captures near 80 views unless full-scene background supervision is retained;",
        1,
    ),
    (
        ("which suggests that the embeddings also compensate for missing views.",),
        "reflecting sparse-view near-camera billboard overfitting under rejection_sample_mask=True when empty-space background rays are excluded from training supervision; when full-scene background rays are kept for free-space carving and masks are applied only at evaluation, box_1 no_app Nerfacto recovers from 11.04 dB to 24.02 dB at 40 views and 24.24 dB at 80 views.",
        1,
    ),

    # 7. Verified shoe_1 static-desk SIFT homography proof & book_stack_2 5500 K WB / seed non-determinism
    (
        ("Independently verifying raw frames via static-desk SIFT homography (scripts/measure_shoe_physical_rotation.py)",),
        "Independently verifying raw frames via static-desk SIFT homography (scripts/measure_shoe_physical_rotation.py) confirms 12°–28° projected mask-PCA yaw and 1.5–2.3 cm projected centroid shift across 636–1,422 desk inliers on top-ranked orbit/spiral pairs (179–1,422 across all 8 matched pairs) at 0.67–1.54 px RMSE, with oblique mask IoU dropping to 0.52–0.63 vs. 0.85–0.91 on top-ranked aligned blur passes (Fig. 9, top).",
        1,
    ),
    (
        ("showing that the early and late takes do not coincide (40–60 px silhouette shift).",),
        "showing that the early and late takes do not coincide (physical ~18.5° 3D rotation / 40–60 px silhouette shift; verified via static-desk SIFT homography at 0.67–1.54 px RMSE).",
        1,
    ),
    (
        ("Under locked 5510 K white balance, matched views from both sessions",),
        "Under locked 5500 K white balance, matched views from both sessions",
        1,
    ),
    (
        ("unlike the original run, whereas stratified pairing",),
        "unlike the original run (reflecting COLMAP's non-deterministic RANSAC and two-view seed selection), whereas stratified pairing",
        1,
    ),
    (
        ("locked 5510 K white balance; 549 RANSAC inliers; R/B = 1.19 vs. 1.17",),
        "locked 5500 K white balance; 549 RANSAC inliers; R/B = 1.19 vs. 1.17",
        1,
    ),

    # 8. Abstract, Conclusion recommendations, & reproducible artifacts
    (
        ("Nerfacto was more sensitive to the number of views and dropped to 11–13 dB with 40 views. With default settings it also trailed Splatfacto by about 9 dB; disabling its per-image appearance embedding and pose refinement reduced this gap to 3.7 dB. Splatfacto remained more accurate in all ten dense comparisons with aligned test views and rendered 345–562× faster. For casual object capture, we recommend 3D Gaussian splatting, at least 40 views, reporting a perceptual metric alongside PSNR, and checking model defaults that assume changing illumination.",),
        "Nerfacto was more sensitive under masked training (rejection_sample_mask=True), dropping to 11–13 dB at 40 views due to near-camera floater overfitting; removing training masks (eval-only mask) on box_1 recovers no_app Nerfacto to 24.02 dB at 40 views (+12.98 dB) and 24.24 dB at 80 views, while a calibrated Train-Only COLMAP control yields 16.50 dB (−2.11 dB vs. Joint SfM). With default settings, masked Nerfacto trailed Splatfacto by about 9 dB (3.7 dB without appearance/pose refinement), whereas Splatfacto still delivered higher masked-training accuracy across all ten aligned dense baselines and rendered 345–562× faster. For casual object capture, we recommend 3D Gaussian splatting, at least 40 views, reporting both full-frame and bbox-cropped perceptual metrics alongside PSNR, and checking supervision defaults that drop empty-space background rays.",
        1,
    ),
    (
        ("For casual object capture, we therefore recommend 3D Gaussian splatting, 40 or more well-distributed views, a perceptual metric in addition to PSNR, and model defaults consistent with the capture conditions.",),
        "For casual object capture, we therefore recommend 3D Gaussian splatting for fast, high-fidelity deployment, 40 or more well-distributed views, reporting both full-frame and bbox-cropped perceptual metrics in addition to PSNR, and never excluding empty-space background rays from neural volume supervision.",
        1,
    ),
    (
        ("Future work should include more objects and random seeds and should vary the shutter time independently of walking speed.",),
        "Future work should include more objects and random seeds and should vary the shutter time independently of walking speed. To support reproducible visual inspection, all preprocessing and forensic scripts, synchronized comparison and 360° unmasked turntable reels (demo/videos/), interactive .ply/.splat 3DGS assets (demo/assets/), and a self-contained offline WebGL2 comparator (demo/launch_demo.py) are released with this project.",
        1,
    ),
]

FORBIDDEN_STRINGS: Tuple[str, ...] = (
    "I. introduction",
    "First Author",
    "Box-1",
    "box-1",
    "Shoe-1",
    "shoe-1",
    "Book-Stack-1",
    "−22.0",
    "row).(1)",
    "452–1,422",
    "452-1,422",
    "Nov 06 warm",
    "warm-lamp and Nov 11 daylight",
    "11.77→ 12.57 dB",
    "rendering.  Despite",
    "[default SO3×R3+app] [default SO3×R3+app]",
    "default default",
    "released with this project. To support reproducible",
    "71.3%–77.0%",
    "19.26 dB",
    "audit_cropped_lpips.py",
    "no_apps",
    "lightning drift",
    "FG- PSNR",
    "which suggests that the embeddings also compensate for missing views",
)

REQUIRED_STRINGS: Tuple[str, ...] = (
    "Bich Ngoc To",
    "I. Introduction",
    "A. Implicit Neural Radiance Fields",
    "measure_shoe_physical_rotation.py",
    "compute_cropped_lpips.py",
    "12°–28°",
    "1.5–2.3 cm",
    "Training-Mask Ablation",
    "636–1,422",
    "179–1,422",
    "0.67–1.54 px RMSE",
    "0.52–0.63",
    "0.85–0.91",
    "rejection_sample_mask=True",
    "−13.83",
    "71.0%–77.2%",
    "1.84×–3.32×",
    "24.02 dB",
    "24.24 dB",
    "16.50 dB",
    "11.77 → 12.57 dB",
    "R/B = 1.19 vs. 1.17",
    "locked 5500 K WB",
    "demo/launch_demo.py",
    "demo/videos/",
    "demo/assets/",
)


def _encode_xml_token(raw: str) -> str:
    if raw.startswith(">") and raw.endswith("<"):
        return ">" + xml_escape(raw[1:-1]) + "<"
    return xml_escape(raw)


def _extract_docx_text(docx_path: Path) -> Tuple[str, int]:
    """Read word/document.xml, validate well-formed XML, and return (plain_text, media_count)."""
    with zipfile.ZipFile(docx_path, "r") as zin:
        media_count = sum(1 for name in zin.namelist() if name.startswith("word/media/"))
        root = ET.fromstring(zin.read("word/document.xml"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    full_text = "\n".join(
        "".join(t.text or "" for t in p.findall(".//w:t", ns))
        for p in root.findall(".//w:p", ns)
    )
    return full_text, media_count


def _format_int_commas(value: int) -> str:
    return f"{value:,}"


def audit_docx(
    docx_path: Path,
    shoe_csv_path: Path | None = DEFAULT_SHOE_CSV,
    expected_media_count: int = 10,
) -> Dict[str, Any]:
    """Verify formatting, XML integrity, required polished sections, and shoe_1 CSV consistency."""
    if not docx_path.is_file():
        raise FileNotFoundError(f"DOCX not found: {docx_path}")

    full_text, media_count = _extract_docx_text(docx_path)
    issues: List[str] = []

    if media_count != expected_media_count:
        issues.append(f"Expected {expected_media_count} embedded media files, found {media_count}.")

    for forbidden in FORBIDDEN_STRINGS:
        if forbidden in full_text:
            issues.append(f"Forbidden/stale text still present: {forbidden!r}")

    for required in REQUIRED_STRINGS:
        if required not in full_text:
            issues.append(f"Expected polished text missing: {required!r}")

    csv_checked = False
    if shoe_csv_path is not None and shoe_csv_path.is_file():
        csv_checked = True
        with shoe_csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        early = [r for r in rows if r["condition"] in {"orbit", "spiral"}]
        early_top = [r for r in early if int(r["rank"]) == 1]
        blur_top = [r for r in rows if r["condition"] in {"blur_moderate", "blur_heavy"} and int(r["rank"]) == 1]

        top_inl = f"{_format_int_commas(min(int(r['desk_inliers']) for r in early_top))}–{_format_int_commas(max(int(r['desk_inliers']) for r in early_top))}"
        all_inl = f"{_format_int_commas(min(int(r['desk_inliers']) for r in early))}–{_format_int_commas(max(int(r['desk_inliers']) for r in early))}"
        rmse_rng = f"{min(float(r['desk_rmse_px']) for r in early):.2f}–{max(float(r['desk_rmse_px']) for r in early):.2f} px RMSE"
        early_iou = f"{min(float(r['mask_iou']) for r in early_top):.2f}–{max(float(r['mask_iou']) for r in early_top):.2f}"
        blur_iou = f"{min(float(r['mask_iou']) for r in blur_top):.2f}–{max(float(r['mask_iou']) for r in blur_top):.2f}"

        for label, expected_str in (
            ("top-pair orbit/spiral desk inliers", top_inl),
            ("all-pair orbit/spiral desk inliers", all_inl),
            ("orbit/spiral desk RMSE", rmse_rng),
            ("top-pair orbit/spiral mask IoU", early_iou),
            ("top-pair blur mask IoU", blur_iou),
        ):
            if expected_str not in full_text:
                issues.append(f"CSV mismatch for {label}: expected {expected_str!r} in DOCX.")

    return {
        "docx_path": str(docx_path),
        "passed": len(issues) == 0,
        "xml_valid": True,
        "media_count": media_count,
        "word_count_estimate": len(re.findall(r"\S+", full_text)),
        "shoe_csv_checked": csv_checked,
        "issues": issues,
    }


def polish_docx(
    docx_path: Path,
    output_path: Path | None = None,
    rules: Sequence[ReplacementRule] = POLISH_RULES,
    shoe_csv_path: Path | None = DEFAULT_SHOE_CSV,
) -> Dict[str, Any]:
    """Apply pending formatting/scientific fixes idempotently and audit the resulting DOCX."""
    if not docx_path.is_file():
        raise FileNotFoundError(f"DOCX not found: {docx_path}")
    target_path = output_path or docx_path

    applied = 0
    already_satisfied = 0

    with zipfile.ZipFile(docx_path, "r") as zin:
        updated_xml = zin.read("word/document.xml").decode("utf-8")
        plain_text, _ = _extract_docx_text(docx_path)

        for old_candidates, new_raw, expected in rules:
            new_tok = _encode_xml_token(new_raw)
            non_sub_olds = [
                _encode_xml_token(o) for o in old_candidates if _encode_xml_token(o) not in new_tok
            ]
            non_sub_olds_raw = [o for o in old_candidates if o not in new_raw]
            # Check target state first (both raw XML and plain text in case Word split XML runs)
            if (updated_xml.count(new_tok) == expected and all(updated_xml.count(ot) == 0 for ot in non_sub_olds)) or (
                not new_raw.startswith(">")
                and plain_text.count(new_raw) == expected
                and all(plain_text.count(o) == 0 for o in non_sub_olds_raw)
            ):
                already_satisfied += 1
                continue

            matched_old: str | None = None
            for old_raw in old_candidates:
                old_tok = _encode_xml_token(old_raw)
                cnt = updated_xml.count(old_tok)
                if cnt == expected:
                    matched_old = old_tok
                    break
                if cnt > 0:
                    raise AssertionError(
                        f"Expected {expected} occurrence(s) of {old_raw!r}, found {cnt}."
                    )

            if matched_old is not None:
                updated_xml = updated_xml.replace(matched_old, new_tok)
                applied += 1
            else:
                raise AssertionError(
                    f"Neither source candidate {old_candidates!r} nor target {new_raw!r} matched {expected} occurrence(s)."
                )

        # Validate well-formed XML before writing
        root = ET.fromstring(updated_xml.encode("utf-8"))
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        full_text = "\n".join(
            "".join(t.text or "" for t in p.findall(".//w:t", ns))
            for p in root.findall(".//w:p", ns)
        )
        word_count = len(re.findall(r"\S+", full_text))

        should_write = applied > 0 or target_path.resolve() != docx_path.resolve()
        if should_write:
            with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tf:
                tmp_out = Path(tf.name)
            try:
                with zipfile.ZipFile(tmp_out, "w") as zout:
                    for info in zin.infolist():
                        data = (
                            updated_xml.encode("utf-8")
                            if info.filename == "word/document.xml"
                            else zin.read(info.filename)
                        )
                        zout.writestr(info, data, compress_type=info.compress_type)
                shutil.move(str(tmp_out), str(target_path))
            finally:
                if tmp_out.exists():
                    tmp_out.unlink()

    audit = audit_docx(target_path, shoe_csv_path=shoe_csv_path)
    if not audit["passed"]:
        raise AssertionError(f"Post-polish DOCX audit failed: {audit['issues']}")

    return {
        "docx_path": str(target_path),
        "status": "updated" if applied > 0 else "already_polished",
        "replacements_applied": applied,
        "rules_already_satisfied": already_satisfied,
        "word_count_estimate": word_count,
        "xml_valid": True,
        "audit_passed": audit["passed"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply or audit verified formatting & scientific fixes on CVD3_report.docx."
    )
    parser.add_argument("--docx", type=Path, default=DEFAULT_DOCX)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--shoe-csv", type=Path, default=DEFAULT_SHOE_CSV)
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Verify DOCX integrity, polished strings, and CSV consistency without modifying the file.",
    )
    args = parser.parse_args()

    if args.audit_only:
        res = audit_docx(args.docx, shoe_csv_path=args.shoe_csv)
        print(json.dumps(res, indent=2))
        if not res["passed"]:
            raise SystemExit(1)
        return

    res = polish_docx(args.docx, args.output, shoe_csv_path=args.shoe_csv)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
