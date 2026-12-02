"""Comprehensive unit and integration test suite for the CV3D Roadmap 1 & 2 pipeline."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(REPO_ROOT / "demo") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "demo"))

import compute_cropped_lpips  # noqa: E402
import export_splat_assets  # noqa: E402
import export_turntable_demo  # noqa: E402
import ingest_roadmap2_results  # noqa: E402
import launch_demo  # noqa: E402
import measure_shoe_physical_rotation  # noqa: E402
import polish_report_docx  # noqa: E402
import prepare_nomask_transforms  # noqa: E402
import profile_and_render  # noqa: E402


class TestProfileAndRenderMetrics(unittest.TestCase):
    """Test foreground PSNR, cropped SSIM, foreground bbox, and bbox-cropped LPIPS helpers."""

    def test_fg_bbox_standard_and_min_size_and_empty(self) -> None:
        mask = np.zeros((200, 300), dtype=bool)
        mask[90:100, 140:150] = True
        y0, y1, x0, x1 = profile_and_render.compute_fg_bbox(mask, pad=10, min_size=0)
        self.assertEqual((y0, y1, x0, x1), (80, 110, 130, 160))

        # Enforce minimum 64x64 for AlexNet LPIPS on tiny foreground mask
        y0m, y1m, x0m, x1m = profile_and_render.compute_fg_bbox(mask, pad=10, min_size=64)
        self.assertGreaterEqual(y1m - y0m, 64)
        self.assertGreaterEqual(x1m - x0m, 64)

        # Empty mask falls back to full frame safely
        empty = np.zeros((100, 120), dtype=bool)
        self.assertEqual(profile_and_render.compute_fg_bbox(empty, pad=10, min_size=64), (0, 100, 0, 120))

    def test_compute_lpips_pair_dilation_ratio_and_small_padding(self) -> None:
        # Mock LPIPS module computing mean L1 over spatial extent (exact proxy for area-dilution test)
        class DummyLPIPS:
            def __call__(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                assert a.shape == b.shape
                assert a.shape[2] >= 64 and a.shape[3] >= 64
                return torch.mean(torch.abs(a - b))

        gt = torch.zeros((200, 200, 3), dtype=torch.float32)
        pred = torch.zeros((200, 200, 3), dtype=torch.float32)
        mask = np.zeros((200, 200), dtype=bool)
        mask[80:120, 80:120] = True  # 4% of full frame
        gt[80:120, 80:120] = 0.8
        pred[80:120, 80:120] = 0.4

        bbox = profile_and_render.compute_fg_bbox(mask, pad=10, min_size=64)
        full_lp, crop_lp = profile_and_render.compute_lpips_pair(DummyLPIPS(), pred, gt, bbox)
        # Cropped LPIPS must be strictly larger than background-diluted full-frame LPIPS
        self.assertGreater(crop_lp, full_lp * 5.0)

        # Edge case: very small 32x32 image still pads cleanly to >= 64x64 for AlexNet
        tiny_gt = torch.zeros((32, 32, 3), dtype=torch.float32)
        tiny_pr = torch.ones((32, 32, 3), dtype=torch.float32) * 0.5
        full_t, crop_t = profile_and_render.compute_lpips_pair(DummyLPIPS(), tiny_pr, tiny_gt, (4, 16, 4, 16))
        self.assertGreater(full_t, 0.0)
        self.assertGreater(crop_t, 0.0)

    def test_psnr_and_ssim_edge_cases(self) -> None:
        img = torch.full((40, 40, 3), 0.5)
        self.assertEqual(profile_and_render.calculate_psnr(img, img, None), 100.0)
        empty_mask = torch.zeros((40, 40, 3), dtype=torch.bool)
        self.assertEqual(profile_and_render.calculate_psnr(img, img * 0.0, empty_mask), 0.0)
        # Small 5x5 crop SSIM handles window size safely without crashing
        small = np.full((5, 5, 3), 128, dtype=np.uint8)
        self.assertAlmostEqual(profile_and_render.calculate_ssim(small, small), 1.0, places=4)


class TestPrepareNoMaskTransforms(unittest.TestCase):
    """Test controlled rejection_sample_mask ablation dataset preparation."""

    def _build_fake_dataset(self, root: Path) -> Path:
        for sub in ("images", "images_2", "masks", "masks_2"):
            (root / sub).mkdir(parents=True, exist_ok=True)

        frames = []
        for prefix in ("orbit_00001.png", "orbit_00002.png", "holdout_00001.png"):
            img = np.full((64, 64, 3), (40, 90, 200), dtype=np.uint8)
            msk = np.zeros((64, 64), dtype=np.uint8)
            msk[16:48, 16:48] = 255
            cv2.imwrite(str(root / "images" / prefix), img)
            cv2.imwrite(str(root / "images_2" / prefix), cv2.resize(img, (32, 32)))
            cv2.imwrite(str(root / "masks" / prefix), msk)
            cv2.imwrite(str(root / "masks_2" / prefix), cv2.resize(msk, (32, 32), interpolation=cv2.INTER_NEAREST))
            frames.append(
                {
                    "file_path": f"images/{prefix}",
                    "mask_path": f"masks/{prefix}",
                    "transform_matrix": np.eye(4).tolist(),
                }
            )
        meta = {
            "frames": frames,
            "train_filenames": ["images/orbit_00001.png", "images/orbit_00002.png"],
            "val_filenames": [],
            "test_filenames": ["images/holdout_00001.png"],
        }
        jpath = root / "transforms_orbit_views_050.json"
        jpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return jpath

    def test_full_scene_bg_and_composited_black_bg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_json = self._build_fake_dataset(root)

            # Mode 1: full_scene_bg strips mask_path while keeping original images and splits intact
            s1 = prepare_nomask_transforms.prepare_nomask_transforms(src_json, mode="full_scene_bg")
            out1 = json.loads(Path(s1["output_json"]).read_text(encoding="utf-8"))
            self.assertEqual(s1["stripped_mask_paths"], 3)
            self.assertTrue(all("mask_path" not in fr for fr in out1["frames"]))
            self.assertEqual(out1["train_filenames"], ["images/orbit_00001.png", "images/orbit_00002.png"])
            # Original JSON must remain untouched with masks intact
            orig = json.loads(src_json.read_text(encoding="utf-8"))
            self.assertTrue(all("mask_path" in fr for fr in orig["frames"]))

            # Mode 2: composited_black_bg writes isolated 1x and 2x composited pyramids under images_fg_black/images{,_2}
            s2 = prepare_nomask_transforms.prepare_nomask_transforms(src_json, mode="composited_black_bg")
            out2 = json.loads(Path(s2["output_json"]).read_text(encoding="utf-8"))
            self.assertEqual(Path(s2["output_json"]).parent, root / "images_fg_black")
            self.assertEqual(s2["composited_files_written"], 6)
            self.assertEqual(out2["train_filenames"][0], "images/orbit_00001.png")
            comp_1x = cv2.imread(str(root / "images_fg_black" / "images" / "orbit_00001.png"))
            comp_2x = cv2.imread(str(root / "images_fg_black" / "images_2" / "orbit_00001.png"))
            self.assertIsNotNone(comp_1x)
            self.assertIsNotNone(comp_2x)
            # Corner pixel outside mask must be pure black; center foreground pixel preserved
            self.assertTrue(np.all(comp_1x[0, 0] == 0))
            self.assertTrue(np.all(comp_1x[32, 32] == np.array([40, 90, 200])))
            self.assertTrue(np.all(comp_2x[0, 0] == 0))

    def test_invalid_mode_and_empty_frames_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "empty.json"
            p.write_text(json.dumps({"frames": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare_nomask_transforms.prepare_nomask_transforms(p, mode="bad_mode")
            with self.assertRaises(ValueError):
                prepare_nomask_transforms.prepare_nomask_transforms(p, mode="full_scene_bg")


class TestExportSplatAssets(unittest.TestCase):
    """Test binary 3DGS .ply -> 32-byte .splat encoding, importance sorting, and error paths."""

    def test_roundtrip_and_importance_sorting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ply_p = root / "test.ply"
            splat_p = root / "test.splat"

            pos = np.array([[0.1, 0.2, 0.3], [1.0, -2.0, 3.0], [-0.5, 0.0, 0.5]], dtype=np.float32)
            rgb = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            # Make Gaussian #1 largest volume*opacity so importance sorting places it first
            scales = np.array([[0.01, 0.01, 0.01], [0.5, 0.5, 0.5], [0.05, 0.05, 0.05]], dtype=np.float32)
            ops = np.array([0.2, 0.95, 0.8], dtype=np.float32)
            export_splat_assets.write_sample_3dgs_ply(ply_p, pos, rgb, scales, ops)

            meta = export_splat_assets.convert_ply_to_splat(ply_p, splat_p, max_splats=2, min_opacity=0.05)
            self.assertEqual(meta["input_gaussians"], 3)
            self.assertEqual(meta["exported_gaussians"], 2)
            raw = splat_p.read_bytes()
            self.assertEqual(len(raw), 64)  # 2 splats * 32 bytes

            # Verify first splat is Gaussian #1 (green, position [1, -2, 3])
            px, py, pz, sx, sy, sz = struct.unpack_from("<6f", raw, 0)
            r, g, b, a = struct.unpack_from("<4B", raw, 24)
            self.assertAlmostEqual(px, 1.0, places=4)
            self.assertAlmostEqual(py, -2.0, places=4)
            self.assertAlmostEqual(pz, 3.0, places=4)
            self.assertAlmostEqual(sx, 0.5, places=3)
            self.assertAlmostEqual(sy, 0.5, places=3)
            self.assertAlmostEqual(sz, 0.5, places=3)
            self.assertLessEqual(r, 2)
            self.assertGreaterEqual(g, 253)
            self.assertLessEqual(b, 2)
            self.assertGreaterEqual(a, 240)

    def test_malformed_ply_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.ply"
            bad.write_text("ply\nformat ascii 1.0\nelement vertex 1\nend_header\n0 0 0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                export_splat_assets.convert_ply_to_splat(bad, Path(tmp) / "out.splat")

    def test_crlf_and_lf_ply_header_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pos = np.array([[0.25, -0.5, 1.25], [-1.0, 2.0, -0.75]], dtype=np.float32)
            rgb = np.array([[0.9, 0.2, 0.1], [0.1, 0.4, 0.8]], dtype=np.float32)
            scales = np.array([[0.2, 0.2, 0.2], [0.05, 0.05, 0.05]], dtype=np.float32)
            ops = np.array([0.85, 0.65], dtype=np.float32)

            ply_lf = export_splat_assets.write_sample_3dgs_ply(root / "lf.ply", pos, rgb, scales, ops, line_ending="\n")
            ply_crlf = export_splat_assets.write_sample_3dgs_ply(
                root / "crlf.ply", pos, rgb, scales, ops, line_ending="\r\n"
            )
            self.assertIn(b"end_header\r\n", ply_crlf.read_bytes())

            splat_lf = root / "lf.splat"
            splat_crlf = root / "crlf.splat"
            export_splat_assets.convert_ply_to_splat(ply_lf, splat_lf, min_opacity=0.05)
            export_splat_assets.convert_ply_to_splat(ply_crlf, splat_crlf, min_opacity=0.05)
            self.assertEqual(splat_lf.read_bytes(), splat_crlf.read_bytes())

    def test_patched_ns_export_helper_fixes_flattened_drive_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_root = root / "drive_flat_ckpt"
            models_dir = ckpt_root / "nerfstudio_models"
            models_dir.mkdir(parents=True)
            (models_dir / "step-000009999.ckpt").write_bytes(b"ckpt")
            data_json = root / "staged_sfm" / "transforms_orbit_views_100.json"
            data_json.parent.mkdir(parents=True)
            data_json.write_text("{}", encoding="utf-8")

            stale_cfg = types.SimpleNamespace(
                load_dir=Path("/stale/colab/nerfstudio_models"),
                relative_model_dir=Path("nerfstudio_models"),
                data=Path("/stale/colab/transforms.json"),
                pipeline=types.SimpleNamespace(
                    datamanager=types.SimpleNamespace(
                        data=Path("/stale/colab/transforms.json"),
                        dataparser=types.SimpleNamespace(data=Path("/stale/colab/transforms.json")),
                    )
                ),
            )
            cfg_path = ckpt_root / "config.yml"
            cfg_path.write_text(yaml.dump(stale_cfg), encoding="utf-8")

            # Direct prepare_patched_export_config check
            patched_p = export_splat_assets.prepare_patched_export_config(
                config_path=cfg_path,
                data_override=data_json,
                load_dir_override=None,  # auto-detects flattened <config.parent>/nerfstudio_models
                output_config_path=root / "patched.yml",
            )
            loaded = yaml.unsafe_load(patched_p.read_text(encoding="utf-8"))
            self.assertEqual(loaded.load_dir, models_dir.resolve())
            self.assertEqual(loaded.relative_model_dir, models_dir.resolve())
            self.assertEqual(loaded.data, data_json.resolve())
            self.assertEqual(loaded.pipeline.datamanager.data, data_json.resolve())
            self.assertEqual(loaded.pipeline.datamanager.dataparser.data, data_json.resolve())

            # Full export_gaussian_splat_ply check with mocked ns-export CLI
            out_dir = root / "exported_ply"
            captured: dict = {}

            def fake_run(cmd, capture_output=True, text=True, env=None):
                captured["cmd"] = cmd
                captured["env"] = env
                cfg_arg = Path(cmd[cmd.index("--load-config") + 1])
                captured["loaded_cfg"] = yaml.unsafe_load(cfg_arg.read_text(encoding="utf-8"))
                captured["cfg_arg"] = cfg_arg
                out_arg = Path(cmd[cmd.index("--output-dir") + 1])
                (out_arg / "splat.ply").write_bytes(b"ply\nend_header\n")
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

            with mock.patch.object(export_splat_assets.subprocess, "run", side_effect=fake_run):
                ply_out = export_splat_assets.export_gaussian_splat_ply(
                    config_path=cfg_path,
                    output_dir=out_dir,
                    data_override=data_json,
                )
            self.assertEqual(ply_out, out_dir / "splat.ply")
            self.assertEqual(captured["cmd"][:2], ["ns-export", "gaussian-splat"])
            self.assertNotEqual(captured["cfg_arg"].resolve(), cfg_path.resolve())
            self.assertEqual(captured["loaded_cfg"].load_dir, models_dir.resolve())
            self.assertEqual(captured["loaded_cfg"].data, data_json.resolve())
            self.assertEqual(captured["env"].get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"), "1")


class TestShoeStaticDeskHomography(unittest.TestCase):
    """Test static-desk homography rotation recovery on synthetic ground truth and real shoe_1 artifacts."""

    def test_synthetic_known_18deg_rotation_recovery(self) -> None:
        rng = np.random.default_rng(42)
        h, w = 480, 640
        # Build richly textured static desk canvas (random shapes + circles + text-like strokes)
        desk = np.full((h, w, 3), 120, dtype=np.uint8)
        for _ in range(350):
            pt = (int(rng.integers(10, w - 10)), int(rng.integers(10, h - 10)))
            col = tuple(int(c) for c in rng.integers(20, 240, size=3))
            cv2.circle(desk, pt, int(rng.integers(3, 12)), col, -1)
        for _ in range(150):
            p1 = (int(rng.integers(10, w - 10)), int(rng.integers(10, h - 10)))
            p2 = (int(rng.integers(10, w - 10)), int(rng.integers(10, h - 10)))
            col = tuple(int(c) for c in rng.integers(10, 250, size=3))
            cv2.line(desk, p1, p2, col, 2)

        def draw_shoe(canvas: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
            out = canvas.copy()
            mask = np.zeros((h, w), dtype=np.uint8)
            center = (w // 2, h // 2)
            axes = (110, 38)
            cv2.ellipse(out, center, axes, angle_deg, 0, 360, (190, 80, 20), -1)
            cv2.ellipse(mask, center, axes, angle_deg, 0, 360, 255, -1)
            return out, mask

        ref_img, ref_msk = draw_shoe(desk, angle_deg=0.0)
        # Rotate shoe physically by -18.5 deg on the desk, AND apply slight camera perspective warp to src view!
        src_unwarped, src_msk_unwarped = draw_shoe(desk, angle_deg=-18.5)
        M_cam = cv2.getRotationMatrix2D((w / 2, h / 2), 6.0, 0.96)
        M_cam[0, 2] += 14.0
        M_cam[1, 2] -= 9.0
        src_img = cv2.warpAffine(src_unwarped, M_cam, (w, h))
        src_msk = cv2.warpAffine(src_msk_unwarped, M_cam, (w, h), flags=cv2.INTER_NEAREST)

        res = measure_shoe_physical_rotation.measure_pair_desk_homography(
            src_img, src_msk, ref_img, ref_msk, shoe_length_cm=26.0, dilate_px=25
        )
        self.assertIsNotNone(res)
        self.assertGreater(res["desk_inliers"], 80)
        self.assertLess(res["desk_rmse_px"], 1.5)
        self.assertAlmostEqual(res["mask_pca_yaw_deg"], -18.5, delta=1.0)
        self.assertLess(res["centroid_shift_cm"], 0.4)

    def test_real_shoe_forensics_outputs_exist_and_agree(self) -> None:
        jpath = REPO_ROOT / "professor_feedback" / "shoe_1_physical_rotation_forensics.json"
        self.assertTrue(jpath.is_file())
        data = json.loads(jpath.read_text(encoding="utf-8"))
        summ = data["summary_by_condition"]
        # Early passes (orbit, spiral) rotated; late passes (blur_moderate, blur_heavy) aligned
        self.assertGreater(abs(summ["orbit"]["best_mask_pca_yaw_deg"]), 10.0)
        self.assertGreater(abs(summ["spiral"]["best_mask_pca_yaw_deg"]), 10.0)
        self.assertLess(abs(summ["blur_moderate"]["best_mask_pca_yaw_deg"]), 3.0)
        self.assertLess(abs(summ["blur_heavy"]["best_mask_pca_yaw_deg"]), 3.0)
        self.assertGreater(summ["blur_heavy"]["best_mask_iou"], 0.85)
        self.assertLess(summ["spiral"]["best_mask_iou"], 0.65)


class TestTurntableAndIngest(unittest.TestCase):
    """Test camera orbit synthesis and Roadmap 2 bundle ingestion."""

    def test_orbit_c2w_orthonormality_and_radius(self) -> None:
        center = np.array([0.2, -0.3, 0.1])
        poses = export_turntable_demo.synthesize_orbit_c2w_poses(center, radius=1.5, elevation_deg=30.0, num_frames=36)
        self.assertEqual(poses.shape, (36, 4, 4))
        for i in range(36):
            R = poses[i, :3, :3]
            self.assertTrue(np.allclose(R.T @ R, np.eye(3), atol=1e-5))
            self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=4)
            dist = float(np.linalg.norm(poses[i, :3, 3] - center))
            self.assertAlmostEqual(dist, 1.5, places=4)

    def test_ingest_roadmap2_bundle_zip_preserves_gif_url_and_manifest_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "demo" / "viewer").mkdir(parents=True)
            (root / "professor_feedback" / "ieee_bundle").mkdir(parents=True)
            (root / "professor_feedback" / "ieee_bundle" / "table_1_master_benchmark.csv").write_text(
                "object_id,experiment,aligned_for_accuracy\nbox_1,orbit_100,True\n", encoding="utf-8"
            )
            zpath = root / "bundle.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("rejection_mask_ablation.csv", "a,b\n1,2\n")
                zf.writestr("assets/box_1.splat", b"\x00" * 64)
                zf.writestr("assets_3d/box_1_ply/splat.ply", b"dup_raw_ply")
                zf.writestr("assets_3d/box_1_orbit_100_splatfacto.ply", b"ply\n")
                zf.writestr("videos/turntable_box_1.mp4", b"fake_mp4")
                zf.writestr("videos/turntable_box_1.gif", b"GIF89a")

            copied = ingest_roadmap2_results.ingest_bundle(zpath, repo_root=root)
            self.assertIn("rejection_mask_ablation.csv", copied["csv_json"])
            self.assertIn("box_1.splat", copied["assets_3d"])
            self.assertIn("box_1_orbit_100_splatfacto.ply", copied["assets_3d"])
            self.assertNotIn("splat.ply", copied["assets_3d"])
            self.assertFalse((root / "demo" / "assets" / "splat.ply").exists())
            self.assertIn("turntable_box_1.mp4", copied["videos"])
            self.assertIn("turntable_box_1.gif", copied["videos"])
            manifest = json.loads((root / "demo" / "viewer" / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["assets_3d"]), 2)
            self.assertTrue(manifest["assets_3d"][0]["name"].endswith(".splat"))
            self.assertEqual(len(manifest["videos"]), 1)
            self.assertEqual(manifest["videos"][0]["gif_url"], "../videos/turntable_box_1.gif")
            for key in (
                "project",
                "comparisons",
                "videos",
                "assets_3d",
                "figures",
                "master_benchmark",
                "shoe_physical_rotation",
                "rejection_mask_forensics",
            ):
                self.assertIn(key, manifest)
            self.assertEqual(len(manifest["master_benchmark"]), 1)
            summary_md = root / "professor_feedback" / "roadmap2_summary.md"
            self.assertTrue(summary_md.is_file())
            summary_txt = summary_md.read_text(encoding="utf-8")
            self.assertIn("rejection_mask_ablation.csv", summary_txt)
            self.assertIn("turntable_box_1.mp4", summary_txt)

    def test_turntable_script_hygiene_and_subtitle_accuracy(self) -> None:
        src = (SCRIPTS_DIR / "export_turntable_demo.py").read_text(encoding="utf-8")
        self.assertNotIn("<1 px RMSE", src)
        self.assertIn("0.67–1.54 px RMSE", src)
        self.assertIn("if script_dir not in sys.path:", src)
        self.assertIn("template_cam.camera_to_worlds.dtype", src)
        self.assertIn("rescale_output_resolution", src)

    def test_cropped_lpips_audit_on_synthetic_render_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp)
            gt = np.zeros((64, 64, 3), dtype=np.uint8)
            gt[16:48, 16:48] = (200, 120, 80)
            pr = gt.copy()
            pr[16:48, 16:48] = (180, 110, 75)
            msk = np.zeros((64, 64), dtype=np.uint8)
            msk[16:48, 16:48] = 255
            cv2.imwrite(str(rdir / "frame_0000_gt_masked.png"), cv2.cvtColor(gt, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(rdir / "frame_0000_pred_masked.png"), cv2.cvtColor(pr, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(rdir / "frame_0000_mask.png"), msk)
            res = compute_cropped_lpips.evaluate_render_dir(rdir, lpips_fn=None)
            self.assertEqual(res["num_frames"], 1)
            self.assertAlmostEqual(res["fg_area_fraction_mean"], 0.25, places=3)
            self.assertGreater(res["fg_psnr_mean"], 20.0)


class TestProjectArtifactsAndDemoServer(unittest.TestCase):
    """Verify report DOCX integrity, YAML configs, Roadmap 2 notebook, videos, and live demo HTTP server."""

    def test_docx_xml_integrity_and_exact_csv_consistency(self) -> None:
        docx_p = REPO_ROOT / "CVD3_report.docx"
        readme_p = REPO_ROOT / "README.md"
        interp_p = REPO_ROOT / "PROFESSOR_FEEDBACK_RESULTS_INTERPRETATION.md"
        shoe_csv = REPO_ROOT / "professor_feedback" / "shoe_1_physical_rotation_forensics.csv"
        self.assertTrue(docx_p.is_file())
        self.assertTrue(shoe_csv.is_file())

        # Audit via polish_report_docx --audit-only CLI
        cli_res = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "polish_report_docx.py"), "--audit-only"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(cli_res.returncode, 0, f"--audit-only failed: {cli_res.stdout}\n{cli_res.stderr}")
        audit_payload = json.loads(cli_res.stdout)
        self.assertTrue(audit_payload["passed"])
        self.assertEqual(audit_payload["media_count"], 10)
        self.assertEqual(audit_payload["issues"], [])
        self.assertFalse(hasattr(polish_report_docx, "_apply_exact_replacements"))

        with zipfile.ZipFile(docx_p, "r") as z:
            root = ET.fromstring(z.read("word/document.xml"))
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        full_txt = "\n".join(
            "".join(t.text or "" for t in p.findall(".//w:t", ns))
            for p in root.findall(".//w:p", ns)
        )
        readme_txt = readme_p.read_text(encoding="utf-8")
        interp_txt = interp_p.read_text(encoding="utf-8")

        # Derive exact shoe_1 numbers directly from the CSV and verify report & README match
        with shoe_csv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        early = [r for r in rows if r["condition"] in {"orbit", "spiral"}]
        early_top = [r for r in early if int(r["rank"]) == 1]
        blur_top = [r for r in rows if r["condition"] in {"blur_moderate", "blur_heavy"} and int(r["rank"]) == 1]

        top_inl = f"{min(int(r['desk_inliers']) for r in early_top):,}–{max(int(r['desk_inliers']) for r in early_top):,}"
        all_inl = f"{min(int(r['desk_inliers']) for r in early):,}–{max(int(r['desk_inliers']) for r in early):,}"
        rmse_rng = f"{min(float(r['desk_rmse_px']) for r in early):.2f}–{max(float(r['desk_rmse_px']) for r in early):.2f}"
        early_iou = f"{min(float(r['mask_iou']) for r in early_top):.2f}–{max(float(r['mask_iou']) for r in early_top):.2f}"
        blur_iou = f"{min(float(r['mask_iou']) for r in blur_top):.2f}–{max(float(r['mask_iou']) for r in blur_top):.2f}"

        for expected_tok in (top_inl, all_inl, rmse_rng, early_iou, blur_iou):
            self.assertIn(expected_tok, full_txt, f"CSV token {expected_tok!r} missing from CVD3_report.docx")
            self.assertIn(expected_tok, readme_txt, f"CSV token {expected_tok!r} missing from README.md")
        for r2_tok in ("24.02 dB", "24.24 dB", "16.50 dB", "1.84×–3.32×", "scripts/compute_cropped_lpips.py"):
            self.assertIn(r2_tok, full_txt, f"Roadmap 2 metric/script {r2_tok!r} missing from CVD3_report.docx")
        for stale in ("452–1,422", "452-1,422", "19.26 dB", "audit_cropped_lpips.py"):
            self.assertNotIn(stale, full_txt)
        for stale in ("452–1,422", "452-1,422"):
            self.assertNotIn(stale, readme_txt)
            self.assertNotIn(stale, interp_txt)
        self.assertFalse((REPO_ROOT / "demo" / "assets" / "splat.ply").exists())

        # Verify README reconciles root colab_pipeline_runner.ipynb vs notebooks/cv3d_colab_pipeline.ipynb
        self.assertIn("colab_pipeline_runner.ipynb", readme_txt)
        self.assertIn("notebooks/cv3d_colab_pipeline.ipynb", readme_txt)
        self.assertEqual(
            hashlib.sha256((REPO_ROOT / "colab_pipeline_runner.ipynb").read_bytes()).hexdigest(),
            hashlib.sha256((REPO_ROOT / "notebooks" / "cv3d_colab_pipeline.ipynb").read_bytes()).hexdigest(),
        )
        self.assertTrue((REPO_ROOT / "demo" / "assets" / "README.md").is_file())

    def test_polish_report_docx_idempotent_and_audit_detects_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_docx = Path(tmp) / "copy.docx"
            shutil.copy2(REPO_ROOT / "CVD3_report.docx", tmp_docx)
            with zipfile.ZipFile(tmp_docx, "r") as z:
                before_xml = z.read("word/document.xml")

            r1 = polish_report_docx.polish_docx(tmp_docx)
            r2 = polish_report_docx.polish_docx(tmp_docx)
            self.assertEqual(r1["status"], "already_polished")
            self.assertEqual(r1["replacements_applied"], 0)
            self.assertEqual(r2["replacements_applied"], 0)
            with zipfile.ZipFile(tmp_docx, "r") as z:
                self.assertEqual(z.read("word/document.xml"), before_xml)

            # Corrupt temp DOCX by reintroducing stale 452-1,422 text and confirm --audit-only fails cleanly
            bad_docx = Path(tmp) / "bad.docx"
            with zipfile.ZipFile(tmp_docx, "r") as zin, zipfile.ZipFile(bad_docx, "w") as zout:
                for info in zin.infolist():
                    data = zin.read(info.filename)
                    if info.filename == "word/document.xml":
                        data = data.decode("utf-8").replace("636–1,422", "452–1,422").encode("utf-8")
                    zout.writestr(info, data, compress_type=info.compress_type)
            bad_res = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "polish_report_docx.py"), "--docx", str(bad_docx), "--audit-only"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad_res.returncode, 1)
            self.assertFalse(json.loads(bad_res.stdout)["passed"])

    def test_metadata_yamls_have_complete_iso_fields(self) -> None:
        for obj in ("box_1", "book_stack_1", "shoe_1", "book_stack_2"):
            yp = REPO_ROOT / "configs" / f"{obj}_metadata.yaml"
            self.assertTrue(yp.is_file())
            cfg = yaml.safe_load(yp.read_text(encoding="utf-8"))
            for cap_name, cap in cfg["captures"].items():
                self.assertIn("iso", cap, f"Missing iso in {yp.name} -> captures.{cap_name}")
                self.assertIn(cap["iso"], (64, 100))

    def test_notebooks_valid_json_python_syntax_and_defaults(self) -> None:
        # 1. Roadmap 2 notebook: valid syntax + Cell 6 uses patched export_gaussian_splat_ply helper
        nb_p = REPO_ROOT / "notebooks" / "cv3d_roadmap2_experiments_and_demo.ipynb"
        self.assertTrue(nb_p.is_file())
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        self.assertEqual(len(nb["cells"]), 8)
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                lines = [("" if l.lstrip().startswith("!") else l) for l in cell["source"]]
                compile("".join(lines), f"roadmap2_cell_{idx}", "exec")
        cell1_r2 = "".join(nb["cells"][1]["source"])
        self.assertIn("TURNTABLE_FRAMES = 60", cell1_r2)
        self.assertIn("TURNTABLE_FPS = 20", cell1_r2)
        self.assertIn("RUN_30K_NO_APP = False", cell1_r2)
        self.assertIn("RUN_REJECTION_MASK_ABLATION = True", cell1_r2)
        self.assertIn("RUN_TRAIN_ONLY_NO_APP = True", cell1_r2)
        self.assertIn("INCLUDE_ORBIT_100_BLACK_BG = False", cell1_r2)
        cell6_src = "".join(nb["cells"][6]["source"])
        self.assertIn("export_gaussian_splat_ply", cell6_src)
        self.assertIn("data_override=data_json", cell6_src)
        self.assertIn("--fps", cell6_src)
        self.assertNotIn('"ns-export", "gaussian-splat"', cell6_src)

        # 2. Verification notebook: default TRAIN_ONLY_OBJECT is "box_1" and all code cells compile
        vnb_p = REPO_ROOT / "notebooks" / "cv3d_professor_feedback_verification.ipynb"
        self.assertTrue(vnb_p.is_file())
        vnb = json.loads(vnb_p.read_text(encoding="utf-8"))
        cell1_src = "".join(vnb["cells"][1]["source"])
        self.assertIn('TRAIN_ONLY_OBJECT = "box_1"', cell1_src)
        self.assertNotIn('TRAIN_ONLY_OBJECT = "shoe_1"', cell1_src)
        for idx, cell in enumerate(vnb["cells"]):
            if cell["cell_type"] == "code":
                lines = [("" if l.lstrip().startswith("!") else l) for l in cell["source"]]
                compile("".join(lines), f"verification_cell_{idx}", "exec")

    def test_eval_masked_metrics_consistency_with_profile_and_render(self) -> None:
        src = (SCRIPTS_DIR / "eval_masked_metrics.py").read_text(encoding="utf-8")
        self.assertIn("_build_config_patcher", src)
        self.assertIn('"--data"', src)
        self.assertIn('"--load-dir"', src)
        self.assertIn("out_path.parent.mkdir(parents=True, exist_ok=True)", src)
        self.assertNotIn("_safe_torch_load", src)

    def test_viewer_html_crlf_ply_webgl_cleanup_and_signed_formatting(self) -> None:
        html_txt = (REPO_ROOT / "demo" / "viewer" / "index.html").read_text(encoding="utf-8")
        self.assertIn('new TextEncoder().encode("end_header\\r\\n")', html_txt)
        self.assertIn('new TextEncoder().encode("end_header\\n")', html_txt)
        self.assertIn("gl.deleteVertexArray(vao)", html_txt)
        self.assertIn("gl.deleteBuffer(posBuf)", html_txt)
        self.assertIn("gl.deleteBuffer(colBuf)", html_txt)
        self.assertIn("function formatSignedDb(", html_txt)
        self.assertIn("formatSignedDb(r.delta_splat_vs_noapp_db)", html_txt)
        self.assertNotIn('"+" + r.delta_splat_vs_noapp_db', html_txt)
        # Verify balanced script tags
        self.assertEqual(len(re.findall(r"<script>", html_txt)), len(re.findall(r"</script>", html_txt)))

    def test_demo_videos_manifest_and_http_server(self) -> None:
        manifest_p = REPO_ROOT / "demo" / "viewer" / "manifest.json"
        self.assertTrue(manifest_p.is_file())
        viewer_dir = manifest_p.parent
        m = json.loads(manifest_p.read_text(encoding="utf-8"))
        self.assertEqual(len(m["comparisons"]), 14)
        self.assertGreaterEqual(len(m["videos"]), 5)
        self.assertGreaterEqual(len(m["figures"]), 9)
        self.assertEqual(len(m["assets_3d"]), 4)
        formats = [a["format"] for a in m["assets_3d"]]
        self.assertEqual(formats, ["splat", "splat", "ply", "ply"])
        ablation_fig_rel = "../../professor_feedback/ieee_bundle/fig_rejection_mask_ablation_box_1.png"
        self.assertIn(ablation_fig_rel, [f["url"] for f in m["figures"]])
        self.assertTrue((viewer_dir / ablation_fig_rel).resolve().is_file())

        # Verify every relative URL inside manifest.json resolves to a real non-empty file
        for v in m["videos"]:
            vp = (viewer_dir / v["url"]).resolve()
            self.assertTrue(vp.is_file() and vp.stat().st_size > 100_000, f"Invalid video: {vp}")
        for fig in m["figures"]:
            fp = (viewer_dir / fig["url"]).resolve()
            self.assertTrue(fp.is_file() and fp.stat().st_size > 10_000, f"Invalid figure: {fp}")
        for comp in m["comparisons"]:
            for fr in comp["frames"]:
                for key in ("gt_raw", "gt_masked", "pred_masked", "pred_raw"):
                    rp = (viewer_dir / fr[key]).resolve()
                    self.assertTrue(rp.is_file(), f"Missing render referenced by manifest: {rp}")

        # Verify index.html exists and contains required UI modules
        html_txt = (viewer_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn("glCanvas", html_txt)
        self.assertIn("splitSlider", html_txt)
        self.assertIn("./manifest.json", html_txt)

        # Test live HTTP server whenever loopback sockets are permitted (skipped cleanly in restricted sandboxes)
        try:
            port = launch_demo.find_free_port(0)
            srv = launch_demo.create_server("127.0.0.1", port, REPO_ROOT)
        except OSError:
            return
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            for rel_url in (
                "/demo/viewer/index.html",
                "/demo/viewer/manifest.json",
                "/demo/videos/cv3d_benchmark_showcase.mp4",
            ):
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{rel_url}", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertGreater(len(resp.read(1024)), 0)
        except (PermissionError, urllib.error.URLError) as exc:
            # Windows sandbox blocks outbound loopback connect (WinError 10013)
            if "10013" not in str(exc):
                raise
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
