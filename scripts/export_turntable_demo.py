"""Export side-by-side visual comparison demo videos (.mp4 and .gif).

Supports two execution modes:
1. ``local-showcase`` (runs locally with OpenCV + FFmpeg, zero GPU/checkpoint dependency):
   Builds crisp H.264 MP4 + GIF comparison reels directly from curated orbit captures,
   holdout renders (``professor_feedback/renders_no_app/``), head-to-head/sparsity
   panels, and forensic figures:
   - ``cv3d_benchmark_showcase.mp4`` (+ ``.gif``): Multi-scene overview reel covering
     smartphone capture orbit, calibrated Nerfacto vs. Splatfacto quality, 80->40->20
     sparsity collapse, and shoe_1 static-desk physical rotation proof.
   - ``nerfacto_billboard_trap_box_1.mp4`` (+ ``.gif``) and
     ``nerfacto_billboard_trap_book_stack_1.mp4`` (+ ``.gif``): Synchronized holdout
     sweep comparing GT Raw | Nerfacto (no_app) Masked | Nerfacto (no_app) Unmasked Raw
     across 80v / 40v / 20v with live FG-PSNR/SSIM/LPIPS overlays.
2. ``checkpoint-turntable`` (runs on Colab L4 with paired Nerfstudio checkpoints):
   Synthesizes a smooth 360-degree circular orbit around the reconstructed object center
   and renders side-by-side ``Nerfacto (no_app) | Splatfacto`` unmasked turntable frames
   (revealing volumetric floaters/billboards alongside clean 3DGS splats) to MP4 + GIF.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
PF_DIR = REPO_ROOT / "professor_feedback"
RENDERS_NO_APP = PF_DIR / "renders_no_app"
PER_FRAME_NO_APP = PF_DIR / "per_frame_metrics_no_app"
IEEE_BUNDLE = PF_DIR / "ieee_bundle"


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
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _fit_panel(img: np.ndarray, box_w: int, box_h: int, bg: Tuple[int, int, int] = (15, 23, 42)) -> np.ndarray:
    """Letterbox-resize an RGB image into (box_h, box_w, 3) preserving aspect ratio."""
    h, w = img.shape[:2]
    scale = min(box_w / max(1, w), box_h / max(1, h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    rs = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((box_h, box_w, 3), bg, dtype=np.uint8)
    y0 = (box_h - nh) // 2
    x0 = (box_w - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = rs
    return canvas


def encode_frames_to_mp4_and_gif(
    frames_rgb: List[np.ndarray],
    out_mp4: Path,
    fps: int = 12,
    out_gif: Optional[Path] = None,
    gif_width: int = 720,
    gif_fps: int = 8,
) -> Dict[str, Any]:
    """Encode RGB uint8 frames to H.264 MP4 (and optional palette-optimized GIF) using FFmpeg."""
    if not frames_rgb:
        raise ValueError("No frames provided for encoding.")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg executable not found on PATH.")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_rgb[0].shape[:2]
    # Ensure even dimensions for yuv420p H.264
    even_w = w - (w % 2)
    even_h = h - (h % 2)

    with tempfile.TemporaryDirectory(prefix="cv3d_vid_") as tmpdir:
        tmp = Path(tmpdir)
        for idx, fr in enumerate(frames_rgb):
            if fr.shape[0] != even_h or fr.shape[1] != even_w:
                fr = fr[:even_h, :even_w]
            cv2.imwrite(str(tmp / f"f_{idx:05d}.png"), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(fps),
                "-i",
                str(tmp / "f_%05d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "20",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ],
            check=True,
        )

        gif_size_mb = None
        if out_gif is not None:
            out_gif.parent.mkdir(parents=True, exist_ok=True)
            palette = tmp / "palette.png"
            vf_base = f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(out_mp4),
                    "-vf",
                    f"{vf_base},palettegen=max_colors=128",
                    str(palette),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(out_mp4),
                    "-i",
                    str(palette),
                    "-lavfi",
                    f"{vf_base}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
                    str(out_gif),
                ],
                check=True,
            )
            gif_size_mb = round(out_gif.stat().st_size / (1024.0 * 1024.0), 2)

    return {
        "mp4": str(out_mp4),
        "gif": str(out_gif) if out_gif else None,
        "num_frames": len(frames_rgb),
        "fps": fps,
        "resolution": f"{even_w}x{even_h}",
        "mp4_size_mb": round(out_mp4.stat().st_size / (1024.0 * 1024.0), 2),
        "gif_size_mb": gif_size_mb,
    }


def _crossfade_frames(a: np.ndarray, b: np.ndarray, steps: int = 6) -> List[np.ndarray]:
    out = []
    for k in range(1, steps + 1):
        alpha = k / float(steps + 1)
        out.append(cv2.addWeighted(a, 1.0 - alpha, b, alpha, 0.0))
    return out


def _draw_billboard_slide(
    obj: str,
    exp: str,
    fidx: int,
    metrics: Dict[str, Any],
    renders_root: Path,
    out_w: int = 1280,
    out_h: int = 720,
) -> np.ndarray:
    """Render one 1280x720 comparison frame: GT Raw | Nerfacto (no_app) Masked | Nerfacto (no_app) Unmasked Raw."""
    run_dir = renders_root / obj / f"{exp}_nerfacto"
    gt_raw = _load_rgb(run_dir / f"frame_{fidx:04d}_gt_raw.png")
    pred_masked = _load_rgb(run_dir / f"frame_{fidx:04d}_pred_masked.png")
    pred_raw = _load_rgb(run_dir / f"frame_{fidx:04d}_pred_raw.png")
    mask_u8 = (cv2.imread(str(run_dir / f"frame_{fidx:04d}_mask.png"), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(pred_raw, contours, -1, (255, 230, 0), 5)

    canvas = Image.new("RGB", (out_w, out_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    f_title = _font(24, bold=True)
    f_sub = _font(17, bold=False)
    f_hdr = _font(18, bold=True)
    f_badge = _font(16, bold=True)

    views_label = {"orbit_100": "100% (80 Views)", "orbit_050": "50% (40 Views)", "orbit_025": "25% (20 Views)"}.get(
        exp, exp
    )
    draw.text(
        (24, 16),
        f"{obj}  |  {views_label}  |  Holdout View f{fidx:02d}",
        fill=(248, 250, 252),
        font=f_title,
    )
    is_collapse = exp in {"orbit_050", "orbit_025"}
    badge_col = (248, 113, 113) if is_collapse else (74, 222, 128)
    draw.text(
        (24, 48),
        (
            f"Frame FG-PSNR: {metrics['frame_fg_psnr']:.2f} dB  |  27-View Mean FG-PSNR: {metrics['mean_fg_psnr']:.2f} dB  |  "
            f"SSIM: {metrics['mean_ssim']:.3f}  |  LPIPS: {metrics['mean_lpips']:.3f}"
        ),
        fill=badge_col,
        font=f_sub,
    )

    pad = 18
    top_y = 108
    box_h = out_h - top_y - 44
    box_w = (out_w - pad * 4) // 3
    triples = [
        ("Ground Truth (Raw Holdout)", gt_raw, (226, 232, 240)),
        ("Nerfacto no_app (Masked)", pred_masked, (147, 197, 253)),
        ("Nerfacto no_app (Unmasked Raw)", pred_raw, (253, 224, 71)),
    ]
    for idx, (label, img, col) in enumerate(triples):
        x0 = pad + idx * (box_w + pad)
        draw.text((x0 + box_w // 2, top_y - 16), label, fill=col, font=f_hdr, anchor="mm")
        fitted = _fit_panel(img, box_w, box_h, bg=(2, 6, 23))
        canvas.paste(Image.fromarray(fitted), (x0, top_y))
        draw.rectangle([x0, top_y, x0 + box_w, top_y + box_h], outline=(51, 65, 85), width=2)

    foot = (
        "Yellow contour = GT foreground silhouette. Unmasked raw renders expose near-camera billboards under rejection_sample_mask=True."
        if is_collapse
        else "Yellow contour = GT foreground silhouette. At 80 views, foreground object converges while unsupervised background exhibits volumetric mist."
    )
    draw.text((out_w // 2, out_h - 20), foot, fill=(148, 163, 184), font=f_badge, anchor="mm")
    return np.asarray(canvas)


def build_local_billboard_video(
    obj: str,
    out_mp4: Path,
    out_gif: Optional[Path] = None,
    renders_root: Path = RENDERS_NO_APP,
    metrics_root: Path = PER_FRAME_NO_APP,
) -> Dict[str, Any]:
    """Generate an MP4/GIF sweeping 80v -> 40v -> 20v across holdout frames for one object."""
    fps = 12
    hold_frames = 14
    all_frames: List[np.ndarray] = []
    prev_slide: Optional[np.ndarray] = None

    for exp in ("orbit_100", "orbit_050", "orbit_025"):
        m_path = metrics_root / f"{obj}_{exp}_nerfacto.json"
        mdata = json.loads(m_path.read_text(encoding="utf-8"))
        pf_map = {int(fr["frame_idx"]): float(fr["fg_psnr"]) for fr in mdata.get("per_frame", [])}
        m_sum = mdata["metrics"]
        for fidx in (0, 5, 10, 15, 20, 25):
            if not (renders_root / obj / f"{exp}_nerfacto" / f"frame_{fidx:04d}_pred_raw.png").is_file():
                continue
            slide = _draw_billboard_slide(
                obj=obj,
                exp=exp,
                fidx=fidx,
                metrics={
                    "frame_fg_psnr": pf_map.get(fidx, float(m_sum["foreground_only_psnr_mean"])),
                    "mean_fg_psnr": float(m_sum["foreground_only_psnr_mean"]),
                    "mean_ssim": float(m_sum["ssim_mean"]),
                    "mean_lpips": float(m_sum["lpips_mean"]),
                },
                renders_root=renders_root,
            )
            if prev_slide is not None:
                all_frames.extend(_crossfade_frames(prev_slide, slide, steps=4))
            all_frames.extend([slide] * hold_frames)
            prev_slide = slide

    return encode_frames_to_mp4_and_gif(all_frames, out_mp4=out_mp4, fps=fps, out_gif=out_gif, gif_width=640, gif_fps=8)


def _make_title_card(title: str, subtitle: str, bullets: List[str], w: int = 1280, h: int = 720) -> np.ndarray:
    canvas = Image.new("RGB", (w, h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([48, 48, w - 48, h - 48], outline=(56, 189, 248), width=3)
    draw.text((w // 2, 165), title, fill=(248, 250, 252), font=_font(36, bold=True), anchor="mm")
    draw.text((w // 2, 220), subtitle, fill=(56, 189, 248), font=_font(22, bold=False), anchor="mm")
    y = 300
    for b in bullets:
        draw.text((120, y), f"•  {b}", fill=(226, 232, 240), font=_font(21, bold=False))
        y += 54
    return np.asarray(canvas)


def _make_figure_slide(fig_path: Path, title: str, subtitle: str, w: int = 1280, h: int = 720) -> np.ndarray:
    canvas = Image.new("RGB", (w, h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text((w // 2, 28), title, fill=(248, 250, 252), font=_font(25, bold=True), anchor="mm")
    draw.text((w // 2, 58), subtitle, fill=(148, 163, 184), font=_font(17, bold=False), anchor="mm")
    img = _load_rgb(fig_path)
    fitted = _fit_panel(img, w - 48, h - 98, bg=(255, 255, 255))
    canvas.paste(Image.fromarray(fitted), (24, 80))
    return np.asarray(canvas)


def build_local_benchmark_reel(
    out_mp4: Path,
    out_gif: Optional[Path] = None,
    data_root: Path = REPO_ROOT / "data" / "colmap_input",
    bundle_dir: Path = IEEE_BUNDLE,
) -> Dict[str, Any]:
    """Build a polished ~25-second overview reel combining orbit video sweep + key visual results."""
    fps = 15
    frames: List[np.ndarray] = []

    intro = _make_title_card(
        "From Photos to 3D: Nerfacto vs. 3D Gaussian Splatting",
        "Empirical Benchmark Under Casual Smartphone Capture (iPhone 16 Pro Max)",
        [
            "36 baseline + 14 calibrated (no_app) runs at 10,000 iterations on NVIDIA L4",
            "Splatfacto wins 10/10 aligned dense runs (22.88 vs. 19.22 dB) at 345x-562x faster FPS",
            "Exposes Nerfacto's appearance-embedding trap (+5.14 dB) & rejection_sample_mask billboard cliff",
            "Static-desk SIFT homography proves physical shoe_1 rotation (~18 deg) vs. unmasked COLMAP",
        ],
    )
    frames.extend([intro] * (fps * 3))

    # Fast side-by-side smartphone capture orbit sweep (box_1 | book_stack_1)
    box_imgs = sorted((data_root / "box_1" / "images").glob("orbit_*.png"))[::2]
    book_imgs = sorted((data_root / "book_stack_1" / "images").glob("orbit_*.png"))[::2]
    n_sweep = min(len(box_imgs), len(book_imgs), 32)
    sweep_frames = []
    for idx in range(n_sweep):
        c = Image.new("RGB", (1280, 720), (15, 23, 42))
        d = ImageDraw.Draw(c)
        d.text(
            (640, 28),
            f"Handheld Smartphone 3-Ring Orbit Capture (25 fps ProRes -> 80 Curated Views) [{idx + 1}/{n_sweep}]",
            fill=(248, 250, 252),
            font=_font(23, bold=True),
            anchor="mm",
        )
        d.text((330, 62), "box_1 (Coarse Burlap, 2160x3840)", fill=(56, 189, 248), font=_font(18, bold=True), anchor="mm")
        d.text((950, 62), "book_stack_1 (Printed Spines, 2160x3840)", fill=(56, 189, 248), font=_font(18, bold=True), anchor="mm")
        im_l = _fit_panel(_load_rgb(box_imgs[idx]), 600, 610, bg=(2, 6, 23))
        im_r = _fit_panel(_load_rgb(book_imgs[idx]), 600, 610, bg=(2, 6, 23))
        c.paste(Image.fromarray(im_l), (30, 84))
        c.paste(Image.fromarray(im_r), (650, 84))
        sweep_frames.append(np.asarray(c))
    if sweep_frames:
        frames.extend(_crossfade_frames(frames[-1], sweep_frames[0], steps=6))
        for sf in sweep_frames:
            frames.extend([sf] * 2)

    # Key result visual slides
    slide_specs = [
        (
            bundle_dir / "fig_head_to_head_box_1_f00.png",
            "Head-to-Head Quality: box_1 (orbit_100, 10k Iters)",
            "Splatfacto (23.76 dB, 126.8 FPS) vs. Calibrated Nerfacto no_app (18.61 dB, 0.22 FPS)",
        ),
        (
            bundle_dir / "fig_head_to_head_book_stack_1_f10.png",
            "Head-to-Head Quality: book_stack_1 (orbit_100, 10k Iters)",
            "Splatfacto eliminates milky grazing floaters seen along Nerfacto's right page edges",
        ),
        (
            bundle_dir / "fig_nerfacto_rejection_mask_trap.png",
            "Sparse-View Failure Root Cause: rejection_sample_mask=True Billboard Trap",
            "Unmasked raw renders reveal near-camera billboards at <=40 views when mask==0 rays are never supervised",
        ),
        (
            bundle_dir / "fig_sparsity_strip_box_1_splatfacto.png",
            "Splatfacto Sparse-View Scalability (80 -> 40 -> 20 Views)",
            "40 views retains 21.63 dB (-2.13 dB); 20 views drops to 18.86 dB with +124% needle-floater Gaussians",
        ),
        (
            bundle_dir / "fig_shoe_1_physical_rotation_proof.png",
            "Forensic Diagnosis: shoe_1 Physical Desk Rotation (~18 deg)",
            "Static-desk SIFT homography locks wooden desk markings (0.67–1.54 px RMSE), proving early passes physically rotated",
        ),
        (
            bundle_dir / "fig_efficiency_pareto.png",
            "Quality vs. Real-Time Throughput Pareto Frontier (NVIDIA L4)",
            "Splatfacto achieves 123.6-244.6 FPS (345x-562x speedup) with 2.4x-5.4x lower VRAM",
        ),
    ]
    for fig_p, title, sub in slide_specs:
        if fig_p.is_file():
            sl = _make_figure_slide(fig_p, title, sub)
            frames.extend(_crossfade_frames(frames[-1], sl, steps=8))
            frames.extend([sl] * (fps * 3))

    return encode_frames_to_mp4_and_gif(frames, out_mp4=out_mp4, fps=fps, out_gif=out_gif, gif_width=720, gif_fps=8)


def synthesize_orbit_c2w_poses(
    center: np.ndarray,
    radius: float,
    elevation_deg: float = 28.0,
    num_frames: int = 120,
    up: np.ndarray | None = None,
) -> np.ndarray:
    """Synthesize (N, 4, 4) OpenGL/Nerfstudio camera-to-world matrices orbiting ``center``."""
    if num_frames < 1:
        raise ValueError("num_frames must be >= 1")
    up_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up is None else np.asarray(up, dtype=np.float64)
    up_vec = up_vec / max(1e-8, float(np.linalg.norm(up_vec)))
    center = np.asarray(center, dtype=np.float64)
    elev = math.radians(elevation_deg)

    poses = np.zeros((num_frames, 4, 4), dtype=np.float32)
    for i in range(num_frames):
        az = 2.0 * math.pi * (i / float(num_frames))
        pos = center + np.array(
            [
                radius * math.cos(elev) * math.cos(az),
                radius * math.cos(elev) * math.sin(az),
                radius * math.sin(elev),
            ],
            dtype=np.float64,
        )
        # Nerfstudio/OpenGL convention: camera looks along -Z, +Y is up, +X is right
        z_axis = pos - center
        z_axis = z_axis / max(1e-8, float(np.linalg.norm(z_axis)))
        x_axis = np.cross(up_vec, z_axis)
        if np.linalg.norm(x_axis) < 1e-6:
            x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            x_axis = x_axis / float(np.linalg.norm(x_axis))
        y_axis = np.cross(z_axis, x_axis)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, 0] = x_axis
        c2w[:3, 1] = y_axis
        c2w[:3, 2] = z_axis
        c2w[:3, 3] = pos
        poses[i] = c2w
    return poses


def run_checkpoint_turntable(
    nerf_config: Path,
    splat_config: Path,
    data_json: Path,
    out_mp4: Path,
    out_gif: Optional[Path] = None,
    num_frames: int = 60,
    elevation_deg: float = 28.0,
    fps: int = 20,
    label: str = "Turntable Comparison",
    max_width_per_panel: int = 540,
) -> Dict[str, Any]:
    """Render synchronized unmasked 360-degree side-by-side turntable video from paired Colab checkpoints."""
    import copy
    import sys
    import torch
    from nerfstudio.utils.eval_utils import eval_setup

    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    from profile_and_render import _build_config_patcher

    _orig_load = torch.load
    torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": kw.get("weights_only", False)})
    try:
        _, nerf_pipe, _, _ = eval_setup(
            nerf_config, test_mode="test", update_config_callback=_build_config_patcher(nerf_config, data_json, None)
        )
        _, splat_pipe, _, _ = eval_setup(
            splat_config, test_mode="test", update_config_callback=_build_config_patcher(splat_config, data_json, None)
        )
    finally:
        torch.load = _orig_load
    nerf_pipe.model.eval()
    splat_pipe.model.eval()

    # Use training cameras in transformed Nerfstudio space to fit orbit center and radius
    cams = splat_pipe.datamanager.eval_dataset.cameras
    c2ws = cams.camera_to_worlds.detach().cpu().numpy()
    positions = c2ws[:, :3, 3]
    # Regularized ray-intersection center (looks along -Z)
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    for k in range(len(c2ws)):
        v = -c2ws[k, :3, 2].astype(np.float64)
        v /= max(1e-8, float(np.linalg.norm(v)))
        p = positions[k].astype(np.float64)
        P = np.eye(3) - np.outer(v, v)
        A += P
        b += P @ p
    center = np.linalg.solve(A + 1e-6 * np.eye(3), b)
    radius = float(np.median(np.linalg.norm(positions - center[None, :], axis=1)))

    orbit_c2w = synthesize_orbit_c2w_poses(center, radius, elevation_deg=elevation_deg, num_frames=num_frames)
    template_cam = copy.deepcopy(cams[0:1])
    if hasattr(template_cam, "width") and hasattr(template_cam, "rescale_output_resolution"):
        orig_w = int(template_cam.width.item())
        if orig_w > max_width_per_panel:
            template_cam.rescale_output_resolution(max_width_per_panel / float(orig_w))
    cam_dtype = template_cam.camera_to_worlds.dtype
    cam_device = template_cam.camera_to_worlds.device

    frames: List[np.ndarray] = []
    f_hdr = _font(22, bold=True)
    f_sub = _font(16, bold=False)

    with torch.no_grad():
        for i in range(num_frames):
            cam = copy.deepcopy(template_cam)
            cam.camera_to_worlds = torch.from_numpy(orbit_c2w[i : i + 1, :3, :4]).to(
                device=cam_device, dtype=cam_dtype
            )

            n_out = nerf_pipe.model.get_outputs_for_camera(cam.to(nerf_pipe.device))["rgb"].clamp(0, 1)
            s_out = splat_pipe.model.get_outputs_for_camera(cam.to(splat_pipe.device))["rgb"].clamp(0, 1)

            n_np = (n_out.cpu().numpy() * 255).astype(np.uint8)
            s_np = (s_out.cpu().numpy() * 255).astype(np.uint8)

            h, w = n_np.shape[:2]
            scale = min(1.0, max_width_per_panel / float(w))
            pw = max(2, int(round(w * scale)) & ~1)
            ph = max(2, int(round(h * scale)) & ~1)
            n_rs = cv2.resize(n_np, (pw, ph), interpolation=cv2.INTER_AREA)
            s_rs = cv2.resize(s_np, (pw, ph), interpolation=cv2.INTER_AREA)

            hdr_h = 56
            pad = 12
            W = pw * 2 + pad * 3
            H = ph + hdr_h + pad
            canvas = Image.new("RGB", (W, H), (15, 23, 42))
            draw = ImageDraw.Draw(canvas)
            az_deg = int(round(360.0 * i / float(num_frames)))
            draw.text((W // 2, 16), f"{label}  —  360° Unmasked Turntable ({az_deg:3d}°)", fill=(248, 250, 252), font=f_hdr, anchor="mm")
            draw.text((pad + pw // 2, 42), "Nerfacto (cam_opt=off, no_app) — Unmasked", fill=(147, 197, 253), font=f_sub, anchor="mm")
            draw.text((pad * 2 + pw + pw // 2, 42), "Splatfacto (3DGS, gsplat) — Unmasked", fill=(74, 222, 128), font=f_sub, anchor="mm")
            canvas.paste(Image.fromarray(n_rs), (pad, hdr_h))
            canvas.paste(Image.fromarray(s_rs), (pad * 2 + pw, hdr_h))
            frames.append(np.asarray(canvas))

    return encode_frames_to_mp4_and_gif(frames, out_mp4=out_mp4, fps=fps, out_gif=out_gif, gif_width=640, gif_fps=12)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export side-by-side comparison MP4/GIF demos.")
    parser.add_argument("--mode", choices=["local-showcase", "checkpoint-turntable"], default="local-showcase")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "demo" / "videos")
    # Checkpoint-turntable arguments
    parser.add_argument("--nerf-config", type=Path, default=None)
    parser.add_argument("--splat-config", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--out-mp4", type=Path, default=None)
    parser.add_argument("--out-gif", type=Path, default=None)
    parser.add_argument("--num-frames", type=int, default=60)
    parser.add_argument("--elevation-deg", type=float, default=28.0)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--label", default="box_1 orbit_100")
    args = parser.parse_args()

    if args.mode == "local-showcase":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        results = {}
        results["benchmark_showcase"] = build_local_benchmark_reel(
            out_mp4=args.output_dir / "cv3d_benchmark_showcase.mp4",
            out_gif=args.output_dir / "cv3d_benchmark_showcase.gif",
        )
        for obj in ("box_1", "book_stack_1"):
            results[f"billboard_trap_{obj}"] = build_local_billboard_video(
                obj=obj,
                out_mp4=args.output_dir / f"nerfacto_billboard_trap_{obj}.mp4",
                out_gif=args.output_dir / f"nerfacto_billboard_trap_{obj}.gif",
            )
        print(json.dumps(results, indent=2))
        return

    if not (args.nerf_config and args.splat_config and args.data and args.out_mp4):
        raise SystemExit("--nerf-config, --splat-config, --data, and --out-mp4 are required for checkpoint-turntable.")
    res = run_checkpoint_turntable(
        nerf_config=args.nerf_config,
        splat_config=args.splat_config,
        data_json=args.data,
        out_mp4=args.out_mp4,
        out_gif=args.out_gif,
        num_frames=args.num_frames,
        elevation_deg=args.elevation_deg,
        fps=args.fps,
        label=args.label,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
