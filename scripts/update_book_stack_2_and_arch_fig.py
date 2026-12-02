"""Fix fig_book_stack_2_multisession_lighting.png subtitles, generate fig_pipeline_architecture.png, and sync bundles."""
from __future__ import annotations

import hashlib
import shutil
import zipfile
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
BUNDLE_DIR = RESULTS_DIR / "ieee_bundle"
IEEE_OUT_DIR = RESULTS_DIR / "ieee_figures_and_tables"
ZIP_PATH = RESULTS_DIR / "ieee_figures_and_tables.zip"


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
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


def fix_book_stack_2_subtitle() -> Path:
    src = BUNDLE_DIR / "fig_book_stack_2_multisession_lighting.png"
    arr = np.asarray(Image.open(src).convert("RGB"))
    H, W = arr.shape[:2]

    # Detect exact top border row of the right blue-framed image and left brown-framed image
    # Sample at x=1170 below the header text (search from y=130 down)
    col_r = arr[130:220, 1170]
    blue_rows = np.where((col_r[:, 2] > 140) & (col_r[:, 0] < 100))[0]
    if len(blue_rows) == 0:
        raise RuntimeError("Could not detect top photo border row in fig_book_stack_2_multisession_lighting.png")
    y_border = 130 + int(blue_rows[0])
    if not (155 <= y_border <= 185):
        raise AssertionError(f"Unexpected photo border y={y_border} (expected ~165)")

    # Detect left and right frame horizontal centers at y = y_border + 60
    row = arr[y_border + 60]
    non_white = np.where(np.any(row < 245, axis=1))[0]
    gaps = np.where(np.diff(non_white) > 20)[0]
    if len(gaps) != 1:
        raise RuntimeError(f"Expected 2 side-by-side panels separated by a gutter, found gaps={gaps}")
    g = int(gaps[0])
    lx0, lx1 = int(non_white[0]), int(non_white[g])
    rx0, rx1 = int(non_white[g + 1]), int(non_white[-1])
    cx_left = (lx0 + lx1) / 2.0
    cx_right = (rx0 + rx1) / 2.0

    # Render crisp 2x supersampled top header band for y = 0 .. y_border - 5
    S = 2
    hdr_h = y_border - 5
    hdr = Image.new("RGB", (W * S, hdr_h * S), (255, 255, 255))
    d = ImageDraw.Draw(hdr)

    f_title = _font(32 * S, bold=True)
    f_sub = _font(23 * S, bold=True)
    f_meta = _font(19 * S, bold=False)

    d.text(
        (W * S / 2.0, 34 * S),
        "book_stack_2: 5-Day Multi-Session Capture Pair (Matched Viewpoint, 549 RANSAC Inliers)",
        font=f_title,
        fill=(15, 15, 15),
        anchor="mm",
    )
    d.text(
        (cx_left * S, 86 * S),
        "Session 1: Nov 06, 19:11 (orbit_00035) -- Initial Take",
        font=f_sub,
        fill=(150, 75, 20),
        anchor="mm",
    )
    d.text(
        (cx_left * S, 122 * S),
        "1/50 s, ISO 100, WB 5510K | Mean RGB: (140.4, 136.6, 117.8), R/B = 1.19",
        font=f_meta,
        fill=(65, 65, 65),
        anchor="mm",
    )
    d.text(
        (cx_right * S, 86 * S),
        "Session 2: Nov 11, 15:07 (holdout_00010) -- 5 Days Later",
        font=f_sub,
        fill=(25, 85, 155),
        anchor="mm",
    )
    d.text(
        (cx_right * S, 122 * S),
        "1/50 s, ISO 100, WB 5510K | Mean RGB: (139.7, 139.4, 119.8), R/B = 1.17",
        font=f_meta,
        fill=(65, 65, 65),
        anchor="mm",
    )

    hdr_1x = hdr.resize((W, hdr_h), Image.Resampling.LANCZOS)
    out = Image.fromarray(arr)
    out.paste(hdr_1x, (0, 0))
    out.save(src, dpi=(300, 300))
    print(f"Updated {src.name} header band (y=0..{hdr_h}, photo border at y={y_border})")
    return src


def _rounded_box(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[float, float, float, float],
    radius: float,
    fill: Tuple[int, int, int],
    outline: Tuple[int, int, int],
    width: int,
) -> None:
    draw.rounded_rectangle(list(xy), radius=radius, fill=fill, outline=outline, width=width)


def _arrow(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: Tuple[int, int, int],
    width: int,
    head: float,
) -> None:
    draw.line([(x0, y0), (x1, y1)], fill=color, width=width)
    dx, dy = x1 - x0, y1 - y0
    dist = max(1e-6, (dx * dx + dy * dy) ** 0.5)
    ux, uy = dx / dist, dy / dist
    px, py = -uy, ux
    tip = (x1, y1)
    left = (x1 - ux * head + px * head * 0.55, y1 - uy * head + py * head * 0.55)
    right = (x1 - ux * head - px * head * 0.55, y1 - uy * head - py * head * 0.55)
    draw.polygon([tip, left, right], fill=color)


def build_pipeline_architecture() -> Path:
    S = 2
    W, H = 1800 * S, 620 * S
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)

    f_title = _font(22 * S, bold=True)
    f_sub = _font(13 * S, bold=False)
    f_stage = _font(15 * S, bold=True)
    f_head = _font(13 * S, bold=True)
    f_body = _font(12 * S, bold=False)
    f_pill = _font(11 * S, bold=True)

    d.text(
        (W / 2.0, 26 * S),
        "Split Local-Cloud Benchmarking Architecture: Casual Capture to Verified Reconstruction",
        font=f_title,
        fill=(15, 20, 30),
        anchor="mm",
    )
    d.text(
        (W / 2.0, 52 * S),
        "Shared Coordinate Frame via Joint COLMAP + Dual 10,000-Iteration Training (Colab L4) + Masked Evaluation & Forensic Ablations",
        font=f_sub,
        fill=(75, 85, 100),
        anchor="mm",
    )

    # 4 Column stage cards
    top_y, bot_y = 78 * S, 588 * S
    margin_x = 28 * S
    gap_x = 34 * S
    card_w = (W - 2 * margin_x - 3 * gap_x) / 4.0

    stages = [
        (
            "STAGE 1: LOCAL CAPTURE & CURATION",
            "Windows 11 Workstation",
            (239, 246, 255),
            (37, 99, 235),
            [
                ("Hardware & Protocol", [
                    "iPhone 16 Pro Max (1x, f/1.78)",
                    "4K ProRes 422 HQ, 25 fps, locked 5510K",
                    "5 takes: orbit, spiral, blur_mod/hvy,",
                    "  + separate holdout (362 frames/obj)",
                ]),
                ("Extraction & Curation", [
                    "2 fps FFmpeg decode + SHA-256 manifest",
                    "Laplacian sharpness & blur audit",
                ]),
                ("Foreground Masking", [
                    "IS-Net (rembg) + HSV / morph cleanup",
                    "Multi-scale pyramids (1x, 2x, 4x)",
                ]),
            ],
        ),
        (
            "STAGE 2: JOINT SfM & VIEW SPLITS",
            "Google Colab Pro (NVIDIA L4)",
            (240, 253, 250),
            (13, 148, 136),
            [
                ("Joint COLMAP Reconstruction", [
                    "SIFT features + FP16 GPU matching",
                    "Top-35 graph pruning; SQLite DELETE",
                    "Truncated global BA (max 25 iters)",
                ]),
                ("Shared Coordinate Frame", [
                    "Unified extrinsics + sparse_pc.ply",
                    "Deterministic 27-view holdout test set",
                ]),
                ("Nested Sparsity Subsets (FPS)", [
                    "100% (80v) -> 50% (40v) -> 25% (20v)",
                    "10% (8v) split omitted / unexecuted",
                ]),
            ],
        ),
        (
            "STAGE 3: 10k-ITER RECONSTRUCTION",
            "Nerfstudio (downscale=2, images_on_gpu=False)",
            (255, 247, 237),
            (217, 119, 6),
            [
                ("Nerfacto (Implicit Hash-Grid MLP)", [
                    "16.31M params; fixed 167.8 MB ckpt",
                    "Default: SO3xR3 + appearance emb.",
                    "Fixed rerun (14x): cam_opt=off, no_app",
                ]),
                ("Splatfacto (Explicit 3DGS / gsplat)", [
                    "Initialized directly from sparse_pc.ply",
                    "Adaptive density control -> 74k-278k GS",
                    "Ckpt: 59-197 MB; 2.20 GB train VRAM",
                ]),
                ("Equal Iteration Budget", [
                    "10,000 iterations across all 36 + 14 runs",
                    "30k sanity check on box_1 orbit_100",
                ]),
            ],
        ),
        (
            "STAGE 4: EVAL & FORENSIC AUDITS",
            "Quality, Efficiency & Diagnostics",
            (245, 243, 255),
            (124, 58, 237),
            [
                ("Masked Holdout Metrics (27 Views)", [
                    "FG-Only PSNR, Cropped SSIM, Masked LPIPS",
                    "Fixes ~11 dB background black-mask trap",
                ]),
                ("True L4 Hardware Profiling", [
                    "CUDA-synced warmed FPS (0.22 vs 124+)",
                    "Steady vs cold-start time; peak VRAM",
                ]),
                ("Controlled Root-Cause Ablations", [
                    "Train-only COLMAP (leakage: +1.70 dB)",
                    "shoe_1 cross-take pose-drift forensics",
                    "book_stack_2 seed fragility (0.6->100%)",
                ]),
            ],
        ),
    ]

    xs_cards = []
    for idx, (st_title, st_sub, bg_rgb, acc_rgb, blocks) in enumerate(stages):
        x0 = margin_x + idx * (card_w + gap_x)
        x1 = x0 + card_w
        xs_cards.append((x0, x1))
        _rounded_box(d, (x0, top_y, x1, bot_y), radius=14 * S, fill=bg_rgb, outline=acc_rgb, width=max(2, S + 1))

        # Top header bar inside card
        hdr_bot = top_y + 62 * S
        _rounded_box(d, (x0, top_y, x1, hdr_bot), radius=14 * S, fill=acc_rgb, outline=acc_rgb, width=max(1, S))
        d.rectangle([x0, hdr_bot - 14 * S, x1, hdr_bot], fill=acc_rgb)
        d.text(((x0 + x1) / 2.0, top_y + 22 * S), st_title, font=f_stage, fill=(255, 255, 255), anchor="mm")
        d.text(((x0 + x1) / 2.0, top_y + 45 * S), st_sub, font=f_pill, fill=(242, 246, 255), anchor="mm")

        # Sub-cards inside each stage
        sub_y = hdr_bot + 16 * S
        sub_gap = 12 * S
        avail_h = bot_y - sub_y - 14 * S
        total_lines = sum(len(b[1]) for b in blocks)
        used_sub = sub_y
        for b_idx, (b_head, b_lines) in enumerate(blocks):
            b_h = (avail_h - (len(blocks) - 1) * sub_gap) * ((len(b_lines) + 1.1) / (total_lines + len(blocks) * 1.1))
            bx0, by0, bx1, by1 = x0 + 12 * S, used_sub, x1 - 12 * S, used_sub + b_h
            _rounded_box(d, (bx0, by0, bx1, by1), radius=8 * S, fill=(255, 255, 255), outline=(210, 218, 230), width=max(1, S))
            d.text((bx0 + 12 * S, by0 + 18 * S), b_head, font=f_head, fill=acc_rgb, anchor="lm")
            line_step = (b_h - 32 * S) / max(1, len(b_lines))
            for li, line in enumerate(b_lines):
                ly = by0 + 36 * S + li * line_step
                d.text((bx0 + 14 * S, ly), "- " + line if not line.startswith("  ") else line, font=f_body, fill=(35, 42, 54), anchor="lm")
            used_sub = by1 + sub_gap

    # Inter-stage arrows
    mid_y = (top_y + bot_y) / 2.0
    for i in range(3):
        ax0 = xs_cards[i][1] + 4 * S
        ax1 = xs_cards[i + 1][0] - 4 * S
        _arrow(d, ax0, mid_y, ax1, mid_y, color=(55, 65, 81), width=3 * S, head=11 * S)

    out_small = img.resize((W // S, H // S), Image.Resampling.LANCZOS)
    out_p = BUNDLE_DIR / "fig_pipeline_architecture.png"
    out_small.save(out_p, dpi=(300, 300))
    print(f"Saved {out_p.name} {out_small.size}")
    return out_p


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_bundles_and_zip() -> None:
    IEEE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    for item in BUNDLE_DIR.iterdir():
        if item.is_file():
            shutil.copy2(item, IEEE_OUT_DIR / item.name)
    files = sorted(p.name for p in BUNDLE_DIR.iterdir() if p.is_file())
    for name in files:
        if _md5(BUNDLE_DIR / name) != _md5(IEEE_OUT_DIR / name):
            raise AssertionError(f"MD5 mismatch on {name}")
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in files:
            zf.write(IEEE_OUT_DIR / name, arcname=name)
    print(f"Synced {len(files)} MD5-identical files across ieee_bundle/ & ieee_figures_and_tables/ and updated {ZIP_PATH.name}.")


def main() -> None:
    fix_book_stack_2_subtitle()
    build_pipeline_architecture()
    sync_bundles_and_zip()


if __name__ == "__main__":
    main()
