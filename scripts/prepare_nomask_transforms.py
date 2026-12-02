"""Prepare controlled no-training-mask Nerfstudio datasets to test the rejection_sample_mask trap.

When Nerfstudio's ``nerfacto`` trains with ``mask_path`` attached and default
``rejection_sample_mask=True``, zero rays are sampled where ``mask == 0``. Under
sparse views (<=40 views), empty space outside the silhouette receives no free-space
carving supervision, enabling near-camera "billboard" overfitting.

This utility builds strictly pose-matched training splits that remove ``mask_path``
during training while keeping the original masked ``transforms_*.json`` intact for
foreground-masked evaluation via ``profile_and_render.py --data <orig_transforms.json>``:

- ``full_scene_bg``: Strips ``mask_path`` so ``nerfacto`` trains on the full unmasked
  RGB frames (supervising 100% of background room rays for free-space carving).
- ``composited_black_bg``: Composites each training frame onto a solid background color
  (default pure black ``[0, 0, 0]``) using its binary foreground mask across existing
  ``images/``, ``images_2/``, and ``images_4/`` pyramids, and writes a no-mask JSON so
  ``mask == 0`` rays are explicitly supervised as empty background space.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


def _resolve_downscale_variants(dataset_root: Path, rel_path: str) -> List[Tuple[Path, str]]:
    """Return existing (full_path, scale_suffix) tuples for images/, images_2/, images_4/."""
    p = Path(rel_path)
    parts = p.parts
    if not parts:
        return []
    base_dir = parts[0]
    rest = Path(*parts[1:]) if len(parts) > 1 else Path(p.name)
    candidates = [("", base_dir), ("_2", f"{base_dir}_2"), ("_4", f"{base_dir}_4")]
    found: List[Tuple[Path, str]] = []
    for suffix, folder in candidates:
        full = dataset_root / folder / rest
        if full.is_file():
            found.append((full, suffix))
    if not found and (dataset_root / p).is_file():
        found.append((dataset_root / p, ""))
    return found


def _find_mask_for_scale(dataset_root: Path, mask_rel_path: str, scale_suffix: str) -> Path | None:
    """Locate the matching binary mask at the requested downscale pyramid level."""
    mp = Path(mask_rel_path)
    parts = mp.parts
    if scale_suffix and len(parts) >= 2:
        scaled_folder = f"{parts[0]}{scale_suffix}"
        cand = dataset_root / scaled_folder / Path(*parts[1:])
        if cand.is_file():
            return cand
    direct = dataset_root / mp
    return direct if direct.is_file() else None


def composite_image_with_mask(
    img_bgr: np.ndarray,
    mask_gray: np.ndarray,
    bg_rgb: Tuple[int, int, int] = (0, 0, 0),
    threshold: int = 127,
) -> np.ndarray:
    """Composite foreground pixels (mask > threshold) onto a solid RGB background (returns BGR)."""
    if mask_gray.shape[:2] != img_bgr.shape[:2]:
        mask_gray = cv2.resize(
            mask_gray,
            (img_bgr.shape[1], img_bgr.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    fg = mask_gray > threshold
    bg_bgr = np.array([bg_rgb[2], bg_rgb[1], bg_rgb[0]], dtype=np.uint8)
    out = np.empty_like(img_bgr)
    out[:] = bg_bgr
    out[fg] = img_bgr[fg]
    return out


def prepare_nomask_transforms(
    transforms_path: Path,
    mode: str = "full_scene_bg",
    output_json: Path | None = None,
    bg_rgb: Tuple[int, int, int] = (0, 0, 0),
    composited_dir_name: str = "images_fg_black",
) -> Dict[str, Any]:
    """Generate a no-training-mask transforms JSON for controlled rejection_sample_mask ablations."""
    if mode not in {"full_scene_bg", "composited_black_bg"}:
        raise ValueError(f"Unsupported mode: {mode!r}. Expected 'full_scene_bg' or 'composited_black_bg'.")
    if not transforms_path.is_file():
        raise FileNotFoundError(f"Transforms JSON not found: {transforms_path}")

    dataset_root = transforms_path.parent
    meta = json.loads(transforms_path.read_text(encoding="utf-8"))
    frames = meta.get("frames", [])
    if not frames:
        raise ValueError(f"Transforms JSON contains no frames: {transforms_path}")

    out_meta = copy.deepcopy(meta)
    suffix_tag = "nomask_fullbg" if mode == "full_scene_bg" else "nomask_blackbg"
    comp_root = dataset_root / composited_dir_name
    default_dir = comp_root if mode == "composited_black_bg" else dataset_root
    out_path = output_json or (default_dir / f"{transforms_path.stem}_{suffix_tag}.json")

    stripped_masks = 0
    composited_files = 0
    missing_masks = 0
    path_remap: Dict[str, str] = {}

    for frame in out_meta["frames"]:
        orig_fp = frame["file_path"]
        orig_mp = frame.pop("mask_path", None)
        if orig_mp is not None:
            stripped_masks += 1

        if mode == "composited_black_bg":
            rel_p = Path(orig_fp)
            rest = Path(*rel_p.parts[1:]) if len(rel_p.parts) > 1 else Path(rel_p.name)
            # Keep standard "images/..." inside an isolated dataset subfolder so
            # NerfstudioDataParser (--downscale-factor 2) resolves <comp_root>/images_2/
            # instead of falling back to parent dataset_root/images_2/.
            new_rel_fp = (Path("images") / rest).as_posix()
            path_remap[orig_fp] = new_rel_fp
            frame["file_path"] = new_rel_fp

            variants = _resolve_downscale_variants(dataset_root, orig_fp)
            if not variants:
                raise FileNotFoundError(f"Missing image referenced by transforms: {dataset_root / orig_fp}")

            for img_path, scale_suffix in variants:
                dst_folder = f"images{scale_suffix}"
                dst_path = comp_root / dst_folder / rest
                if dst_path.is_file():
                    continue
                img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if img_bgr is None:
                    raise RuntimeError(f"Failed to read image: {img_path}")
                mask_p = _find_mask_for_scale(dataset_root, orig_mp, scale_suffix) if orig_mp else None
                if mask_p is not None:
                    mask_gray = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
                    if mask_gray is None:
                        raise RuntimeError(f"Failed to read mask: {mask_p}")
                    comp = composite_image_with_mask(img_bgr, mask_gray, bg_rgb=bg_rgb)
                else:
                    missing_masks += 1
                    comp = img_bgr
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(dst_path), comp)
                composited_files += 1

    if mode == "composited_black_bg":
        for split_key in ("train_filenames", "val_filenames", "test_filenames"):
            if split_key in out_meta and isinstance(out_meta[split_key], list):
                out_meta[split_key] = [path_remap.get(fp, fp) for fp in out_meta[split_key]]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
    return {
        "mode": mode,
        "source_json": str(transforms_path),
        "output_json": str(out_path),
        "num_frames": len(out_meta["frames"]),
        "stripped_mask_paths": stripped_masks,
        "composited_files_written": composited_files,
        "missing_masks": missing_masks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build no-training-mask transforms JSON for nerfacto rejection_sample_mask ablation."
    )
    parser.add_argument("--transforms", type=Path, required=True, help="Source transforms_*.json with masks")
    parser.add_argument(
        "--mode",
        choices=["full_scene_bg", "composited_black_bg"],
        default="full_scene_bg",
        help="Training background supervision mode (evaluate using original masked transforms JSON).",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Output transforms JSON path")
    parser.add_argument(
        "--bg-rgb",
        default="0,0,0",
        help="Solid background RGB triplet for composited_black_bg mode (default: 0,0,0)",
    )
    parser.add_argument(
        "--composited-dir-name",
        default="images_fg_black",
        help="Output image directory stem inside dataset root for composited_black_bg mode",
    )
    args = parser.parse_args()

    parts = [int(x.strip()) for x in args.bg_rgb.split(",")]
    if len(parts) != 3 or any(not (0 <= v <= 255) for v in parts):
        raise SystemExit(f"Invalid --bg-rgb {args.bg_rgb!r}; expected three integers in [0, 255].")

    summary = prepare_nomask_transforms(
        transforms_path=args.transforms,
        mode=args.mode,
        output_json=args.output_json,
        bg_rgb=(parts[0], parts[1], parts[2]),
        composited_dir_name=args.composited_dir_name,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
