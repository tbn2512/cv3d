"""Generate notebooks/cv3d_controlled_ablations_and_demo.ipynb with all embedded ablation scripts.

Produces a turnkey Google Colab Pro (NVIDIA L4) notebook executing the controlled
GPU ablations and 3D demo exports on top of existing Drive checkpoints/data:
  - Cell 3 (Ablation 1): rejection_sample_mask=True trap ablation (box_1 orbit_050 & orbit_100,
    optional book_stack_1 orbit_050) comparing masked rejection vs. full-scene BG vs. composited
    black-BG training (foreground mask applied strictly at evaluation time).
  - Cell 4 (Ablation 2): Calibrated nerfacto (cam_opt=off, no_app) controls for Train-Only
    COLMAP (10k) and 30,000-iteration convergence sanity check on box_1 orbit_100.
  - Cell 5 (Metric Audit): Full-dataset tight-bbox cropped AlexNet LPIPS backfill across saved
    checkpoints/renders (quantifying 71-77% black-background LPIPS dilution).
  - Cell 6 (Demo Export): 360-degree side-by-side unmasked turntable MP4/GIF comparison videos
    (Nerfacto no_app | Splatfacto) and 3DGS .ply + compact .splat asset exports.
  - Cell 7: Package all outputs into ablation_results_bundle.zip on Google Drive for 1-command
    local ingestion via scripts/ingest_ablation_results.py.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
OUT_NB = REPO_ROOT / "notebooks" / "cv3d_controlled_ablations_and_demo.ipynb"

EMBED_NAMES = [
    "colmap_binary_utils.py",
    "attach_masks.py",
    "profile_and_render.py",
    "prepare_nomask_transforms.py",
    "compute_cropped_lpips.py",
    "export_turntable_demo.py",
    "export_splat_assets.py",
]


def _src_lines(text: str) -> list[str]:
    return [line + "\n" for line in text.splitlines()]


def build_notebook() -> dict:
    embedded = {name: (SCRIPTS_DIR / name).read_text(encoding="utf-8") for name in EMBED_NAMES}

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": _src_lines(
                """# CV3D Controlled GPU Ablations & 3D Visual Demo Suite
**Project:** From Photos to 3D: An Empirical Benchmark of Nerfacto and 3D Gaussian Splatting Under Casual Smartphone Capture  
**Target Hardware:** Google Colab Pro (NVIDIA L4, 24 GB VRAM) with Google Drive `CV3D_Final_Project`

### Execution Map (Balanced ~55–60 Min L4 Preset — Completes Strictly Under 1.5 Hours End-to-End)
- **Cell 2 — Environment & Cached `tinycudann` Wheel (~3 min):** Restores pre-built `sm_89` wheel from Drive and installs embedded scripts.
- **Cell 3 — Ablation 1 (`rejection_sample_mask=True` Trap Verification, ~29 min):** Trains `nerfacto (cam_opt=off, use_appearance_embedding=False)` on `box_1 orbit_050` (40v) under `full_scene_bg` & `composited_black_bg`, plus `box_1 orbit_100` (80v) under `full_scene_bg` (3 runs × ~9.5 min; toggle `INCLUDE_ORBIT_100_BLACK_BG = True` for +10 min). Foreground masks are applied **only** at evaluation time via `profile_and_render.py`.
- **Cell 4 — Ablation 2 (Calibrated `no_app` Controls, ~13 min default / +29 min optional 30k):** Runs `nerfacto (cam_opt=off, use_appearance_embedding=False)` on `box_1` Train-Only COLMAP (`10k`, ~13 min). `RUN_30K_NO_APP` defaults to `False` to stay safely under 1.5 hours including download/ingestion (toggle `True` for +29 min, ~85 min total).
- **Cell 5 — Metric Audit (Bbox-Cropped LPIPS Backfill, ~4–6 min):** Computes full-frame vs. `±10 px` foreground bbox-cropped AlexNet LPIPS and dilution ratios across all saved Drive render directories.
- **Cell 6 — Demo Export (Native-Res 60-Frame Turntables & `.ply`/`.splat` Exports, ~5 min):** Renders synchronized unmasked 360° side-by-side turntable `.mp4`/`.gif` comparisons (`box_1 orbit_100`, `box_1 orbit_050`, `book_stack_1 orbit_100`; 60 frames @ 20 fps, native `540 px` panel rescaling) and exports `.ply` + compact `.splat` assets via path-patched `config.yml`.
- **Cell 7 — Bundle Export (~2 min):** Packs all CSVs, videos, and `.ply`/`.splat` files into `ablation_results_bundle.zip` on Drive for 1-command local ingestion via `python scripts/ingest_ablation_results.py --bundle ablation_results_bundle.zip`."""
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _src_lines(
                """#@title 1. Controlled Ablation & Demo Run Configuration
DRIVE_PROJECT_FOLDER = "CV3D_Final_Project"  #@param {type:"string"}
DOWNSCALE_FACTOR = 2  #@param [1, 2, 4]
BASELINE_ITERS = 10000  #@param {type:"integer"}

RUN_REJECTION_MASK_ABLATION = True  #@param {type:"boolean"}
INCLUDE_ORBIT_100_BLACK_BG = False  #@param {type:"boolean"}
INCLUDE_BOOK_STACK_1_SPARSE_MASK_TEST = False  #@param {type:"boolean"}
RUN_TRAIN_ONLY_NO_APP = True  #@param {type:"boolean"}
RUN_30K_NO_APP = False  #@param {type:"boolean"}
RUN_CROPPED_LPIPS_BACKFILL = True  #@param {type:"boolean"}
RUN_DEMO_TURNTABLE_AND_SPLAT_EXPORT = True  #@param {type:"boolean"}
TURNTABLE_FRAMES = 60  #@param {type:"integer"}
TURNTABLE_FPS = 20  #@param {type:"integer"}
MAX_WEB_SPLATS = 150000  #@param {type:"integer"}

print("Controlled Ablations Config (Balanced ~55-60 min L4 preset):", {
    "drive": DRIVE_PROJECT_FOLDER,
    "rejection_mask_ablation": RUN_REJECTION_MASK_ABLATION,
    "orbit_100_black_bg": INCLUDE_ORBIT_100_BLACK_BG,
    "book_stack_1_extra": INCLUDE_BOOK_STACK_1_SPARSE_MASK_TEST,
    "train_only_no_app": RUN_TRAIN_ONLY_NO_APP,
    "30k_no_app": RUN_30K_NO_APP,
    "cropped_lpips_backfill": RUN_CROPPED_LPIPS_BACKFILL,
    "demo_export": RUN_DEMO_TURNTABLE_AND_SPLAT_EXPORT,
    "turntable_frames": TURNTABLE_FRAMES,
    "turntable_fps": TURNTABLE_FPS,
})"""
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _src_lines(
                """#@title 2. Environment, L4 GPU Preflight & Embedded Scripts
!nvidia-smi
import json, os, re, shutil, subprocess, sys, time
from pathlib import Path
import torch

assert torch.cuda.is_available(), "NVIDIA GPU required!"
gpu_name = torch.cuda.get_device_name(0)
cc_major, cc_minor = torch.cuda.get_device_capability(0)
arch_str = f"{cc_major}{cc_minor}"
py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
print(f"GPU: {gpu_name} (sm_{arch_str}, {py_tag})")

os.environ["TCNN_CUDA_ARCHITECTURES"] = arch_str
os.environ["TORCH_CUDA_ARCH_LIST"] = f"{cc_major}.{cc_minor}"
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["GLOG_logtostderr"] = "1"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["MAX_JOBS"] = "4"

!apt-get update -qq
!DEBIAN_FRONTEND=noninteractive apt-get install -y -qq colmap ffmpeg xvfb libgl1 libglx-mesa0 libglib2.0-0 build-essential ninja-build cmake
!pip install -q nerfstudio lpips scikit-image matplotlib pandas pyyaml "setuptools<81" packaging wheel ninja

from google.colab import drive
drive.mount("/content/drive")

DRIVE = Path(f"/content/drive/MyDrive/{DRIVE_PROJECT_FOLDER}")
WORK = Path("/content/project_ablations")
SCRIPTS_DIR = WORK / "scripts"
LOCAL_OUT = WORK / "ablation_outputs"
DRIVE_OUT = DRIVE / "07_final_results" / "ablation_outputs"
for d in (SCRIPTS_DIR, LOCAL_OUT, DRIVE_OUT):
    d.mkdir(parents=True, exist_ok=True)

# Restore cached sm_89 tinycudann wheel from Drive (fast <5s bootstrap)
TCNN_SMOKE = (
    "import torch, tinycudann as tcnn; "
    "enc = tcnn.Encoding(3, {'otype':'HashGrid','n_levels':4,'n_features_per_level':2,"
    "'log2_hashmap_size':10,'base_resolution':16,'per_level_scale':1.5}); "
    "out = enc(torch.rand(8, 3, device='cuda')); torch.cuda.synchronize(); "
    "print('tinycudann OK:', tuple(out.shape))"
)
wheels_base = DRIVE / "08_colmap_build" / "wheels"
arch_wheel_dir = wheels_base / f"sm_{arch_str}"
cached = sorted(arch_wheel_dir.glob(f"tinycudann*{py_tag}*.whl")) if arch_wheel_dir.exists() else []
if not cached and wheels_base.exists():
    cached = sorted(wheels_base.glob(f"tinycudann*{py_tag}*.whl"))

tcnn_ok = False
if cached:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", str(cached[-1])], check=True)
    if subprocess.run([sys.executable, "-c", TCNN_SMOKE], capture_output=True, text=True).returncode == 0:
        print("Loaded cached tinycudann wheel:", cached[-1].name)
        tcnn_ok = True

if not tcnn_ok:
    tcnn_dir = Path("/tmp/tiny-cuda-nn")
    shutil.rmtree(tcnn_dir, ignore_errors=True)
    !git clone --depth 1 --recursive https://github.com/NVlabs/tiny-cuda-nn.git /tmp/tiny-cuda-nn
    setup_py = tcnn_dir / "bindings" / "torch" / "setup.py"
    txt = setup_py.read_text(encoding="utf-8")
    txt = txt.replace("from pkg_resources import parse_version", "from packaging.version import parse as parse_version")
    txt = re.sub(r"cpp_standard\\s*=\\s*\\d+", "cpp_standard = 17", txt)
    txt = re.sub(r'cflags\\s*=\\s*\\[\\s*[\\x22\\x27]-std=c\\+\\+1[47][\\x22\\x27]\\s*\\]', 'cflags = ["-std=c++20", "-DFMT_CONSTEVAL="]', txt)
    setup_py.write_text(txt, encoding="utf-8")
    subprocess.run([sys.executable, "setup.py", "bdist_wheel"], cwd=str(tcnn_dir / "bindings" / "torch"), check=True)
    whl = sorted((tcnn_dir / "bindings" / "torch" / "dist").glob("tinycudann*.whl"))[-1]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", str(whl)], check=True)
    subprocess.run([sys.executable, "-c", TCNN_SMOKE], check=True)
    arch_wheel_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(whl, arch_wheel_dir / whl.name)

EMBEDDED_SCRIPTS = """
                + repr(embedded)
                + """
for fname, code in EMBEDDED_SCRIPTS.items():
    (SCRIPTS_DIR / fname).write_text(code, encoding="utf-8")
print(f"Restored {len(EMBEDDED_SCRIPTS)} scripts to {SCRIPTS_DIR}")

def run_cmd(cmd, **kwargs):
    res = subprocess.run(cmd, capture_output=True, text=True, **kwargs)
    if res.returncode != 0:
        print("FAILED:", " ".join(map(str, cmd)))
        print(res.stdout[-3000:])
        print(res.stderr[-3000:])
        raise subprocess.CalledProcessError(res.returncode, cmd, res.stdout, res.stderr)
    return res

def detect_cam_opt_flag() -> str:
    res = subprocess.run(["ns-train", "nerfacto", "--help"], capture_output=True, text=True)
    txt = (res.stdout or "") + "\\n" + (res.stderr or "")
    if "--pipeline.model.camera-optimizer.mode" in txt:
        return "--pipeline.model.camera-optimizer.mode"
    return "--pipeline.datamanager.camera-optimizer.mode"

def ensure_staged(obj: str, copy_models: bool = False, copy_no_app: bool = False):
    local_sfm = WORK / "data" / "processed" / obj / "joint_sfm"
    if not (local_sfm / "transforms.json").is_file():
        proc_tar = DRIVE / "99_archives" / f"processed_{obj}_joint_sfm_v001.tar"
        drive_sfm = DRIVE / "09_checkpoints" / f"{obj}_joint_sfm"
        if proc_tar.is_file():
            (WORK / "data" / "processed" / obj).mkdir(parents=True, exist_ok=True)
            lt = Path(f"/content/processed_{obj}.tar")
            if not lt.is_file():
                shutil.copy2(proc_tar, lt)
            subprocess.run(["tar", "-xf", str(lt), "-C", str(WORK / "data" / "processed" / obj)], check=True)
        elif drive_sfm.is_dir():
            local_sfm.mkdir(parents=True, exist_ok=True)
            shutil.copytree(drive_sfm, local_sfm, dirs_exist_ok=True)
    local_models = Path(f"/content/outputs/{obj}")
    if copy_models and not local_models.is_dir():
        dm = DRIVE / "09_checkpoints" / f"{obj}_trained_models"
        if dm.is_dir():
            shutil.copytree(dm, local_models, dirs_exist_ok=True)
    local_no_app = Path(f"/content/outputs_no_app/{obj}")
    if copy_no_app and not local_no_app.is_dir():
        dna = DRIVE / "09_checkpoints" / f"{obj}_trained_models_no_app"
        if dna.is_dir():
            shutil.copytree(dna, local_no_app, dirs_exist_ok=True)
    return local_sfm, local_models, local_no_app

CAM_OPT_FLAG = detect_cam_opt_flag()
print("Ready! CAM_OPT_FLAG =", CAM_OPT_FLAG)"""
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _src_lines(
                """#@title 3. [Priority #1] Verify rejection_sample_mask=True Trap on Nerfacto (no_app)
import json, shutil, subprocess, sys, time
from pathlib import Path
import pandas as pd

if not RUN_REJECTION_MASK_ABLATION:
    print("Skipped Priority #1 (RUN_REJECTION_MASK_ABLATION=False)")
else:
    plan = [("box_1", "orbit_050"), ("box_1", "orbit_100")]
    if INCLUDE_BOOK_STACK_1_SPARSE_MASK_TEST:
        plan.append(("book_stack_1", "orbit_050"))

    split_map = {
        "orbit_100": "transforms_orbit_views_100.json",
        "orbit_050": "transforms_orbit_views_050.json",
    }
    ab_out = Path("/content/outputs_rejection_mask_ablation")
    rows = []

    for obj, exp in plan:
        local_sfm, _, _ = ensure_staged(obj)
        orig_json = local_sfm / split_map[exp]
        assert orig_json.is_file(), f"Missing {orig_json}"

        mode_plan = [("full_scene_bg", [])]
        if exp == "orbit_050" or INCLUDE_ORBIT_100_BLACK_BG:
            mode_plan.append(("composited_black_bg", ["--pipeline.model.background-color", "black"]))

        for mode, extra_model_flags in mode_plan:
            tag = f"{obj}_{exp}_no_app_{mode}"
            train_json = (
                (local_sfm / "images_fg_black" / f"{orig_json.stem}_{mode}.json")
                if mode == "composited_black_bg"
                else (local_sfm / f"{orig_json.stem}_{mode}.json")
            )
            run_cmd([
                sys.executable, str(SCRIPTS_DIR / "prepare_nomask_transforms.py"),
                "--transforms", str(orig_json),
                "--mode", mode,
                "--output-json", str(train_json),
            ])
            t0 = time.perf_counter()
            subprocess.run([
                "ns-train", "nerfacto",
                "--experiment-name", tag,
                "--output-dir", str(ab_out),
                "--max-num-iterations", str(BASELINE_ITERS),
                "--vis", "tensorboard",
                "--pipeline.datamanager.images-on-gpu", "False",
                CAM_OPT_FLAG, "off",
                "--pipeline.model.use-appearance-embedding", "False",
                *extra_model_flags,
                "nerfstudio-data",
                "--data", str(train_json),
                "--downscale-factor", str(DOWNSCALE_FACTOR),
            ], check=True)
            wall_s = round(time.perf_counter() - t0, 2)

            cfg = sorted((ab_out / tag).glob("**/config.yml"), key=lambda p: p.stat().st_mtime)[-1]
            eval_json = LOCAL_OUT / f"eval_{tag}.json"
            rdir = LOCAL_OUT / "renders_rejection_mask" / tag
            # CRITICAL: evaluate against ORIGINAL MASKED transforms JSON so FG-PSNR/SSIM/LPIPS are apples-to-apples!
            run_cmd([
                sys.executable, str(SCRIPTS_DIR / "profile_and_render.py"),
                "--config", str(cfg),
                "--data", str(orig_json),
                "--load-dir", str(cfg.parent / "nerfstudio_models"),
                "--output-json", str(eval_json),
                "--render-dir", str(rdir),
                "--render-indices", "0,5,10,15,20,25",
            ])
            pdata = json.loads(eval_json.read_text(encoding="utf-8"))
            m = pdata["metrics"]
            rows.append({
                "object_id": obj,
                "experiment": exp,
                "mask_training_mode": mode,
                "wall_clock_sec": wall_s,
                "fg_psnr": m["foreground_only_psnr_mean"],
                "masked_psnr": m["masked_full_psnr_mean"],
                "ssim": m["ssim_mean"],
                "lpips_full": m["lpips_mean"],
                "lpips_cropped": m.get("cropped_lpips_mean"),
                "fg_area_fraction": m.get("fg_area_fraction_mean"),
                "render_fps": m["render_fps"],
            })
            shutil.copy2(eval_json, DRIVE_OUT / eval_json.name)

    df_rm = pd.DataFrame(rows)
    display(df_rm)
    csv_p = LOCAL_OUT / "rejection_mask_ablation.csv"
    df_rm.to_csv(csv_p, index=False)
    shutil.copy2(csv_p, DRIVE_OUT / csv_p.name)
    print("Saved Priority #1 ablation ->", DRIVE_OUT / csv_p.name)"""
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _src_lines(
                """#@title 4. [Priority #2A] Calibrated nerfacto (no_app) Controls for Train-Only SfM (10k) & 30k Check
import json, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from nerfstudio.process_data.colmap_utils import colmap_to_json

sys.path.insert(0, str(SCRIPTS_DIR))
from colmap_binary_utils import (
    ImageRecord, camera_center, pose_alignment_metrics, qvec2rotmat,
    read_images_bin, read_points3d_bin, rotmat2qvec, umeyama_sim3,
    write_images_bin, write_points3d_ply,
)

local_sfm, _, _ = ensure_staged("box_1")

if RUN_TRAIN_ONLY_NO_APP:
    to_root = WORK / "box_1_train_only_no_app"
    ns_ds = to_root / "ns_dataset"
    split_to = ns_ds / "transforms_train_only_orbit_100.json"

    if not split_to.is_file():
        shutil.rmtree(to_root, ignore_errors=True)
        for sub in ("train_images", "all_images", "masks_src", "holdout_images_only"):
            (to_root / sub).mkdir(parents=True, exist_ok=True)
        for p in sorted((local_sfm / "images").glob("orbit_*.png")):
            shutil.copy2(p, to_root / "train_images" / p.name)
            shutil.copy2(p, to_root / "all_images" / p.name)
        for p in sorted((local_sfm / "images").glob("holdout_*.png")):
            shutil.copy2(p, to_root / "all_images" / p.name)
            shutil.copy2(p, to_root / "holdout_images_only" / p.name)
        for p in sorted((local_sfm / "masks").glob("*.png")):
            if p.name.startswith("orbit_") or p.name.startswith("holdout_"):
                shutil.copy2(p, to_root / "masks_src" / p.name)

        train_db = to_root / "train_only.db"
        sparse_tr = to_root / "sparse_train_only"
        sparse_tr.mkdir(parents=True, exist_ok=True)
        run_cmd(["colmap", "feature_extractor", "--database_path", str(train_db), "--image_path", str(to_root / "train_images"),
                 "--ImageReader.camera_model", "OPENCV", "--ImageReader.single_camera", "1",
                 "--SiftExtraction.use_gpu", "0", "--SiftExtraction.num_threads", "-1",
                 "--SiftExtraction.max_num_features", "4096", "--SiftExtraction.max_image_size", "1600"])
        run_cmd(["colmap", "exhaustive_matcher", "--database_path", str(train_db), "--SiftMatching.use_gpu", "0", "--SiftMatching.num_threads", "-1"])
        run_cmd(["colmap", "mapper", "--database_path", str(train_db), "--image_path", str(to_root / "train_images"),
                 "--output_path", str(sparse_tr), "--Mapper.multiple_models", "0", "--Mapper.num_threads", "8"])

        train_m0 = sparse_tr / "0"
        pts_to = read_points3d_bin(train_m0 / "points3D.bin")
        imgs_to = read_images_bin(train_m0 / "images.bin")

        loc_db = to_root / "loc.db"
        shutil.copy2(train_db, loc_db)
        run_cmd(["colmap", "feature_extractor", "--database_path", str(loc_db), "--image_path", str(to_root / "holdout_images_only"),
                 "--ImageReader.camera_model", "OPENCV", "--ImageReader.existing_camera_id", "1",
                 "--SiftExtraction.use_gpu", "0", "--SiftExtraction.num_threads", "-1",
                 "--SiftExtraction.max_num_features", "4096", "--SiftExtraction.max_image_size", "1600"])
        run_cmd(["colmap", "exhaustive_matcher", "--database_path", str(loc_db), "--SiftMatching.use_gpu", "0", "--SiftMatching.num_threads", "-1"])
        sparse_loc = to_root / "sparse_loc" / "0"
        sparse_loc.mkdir(parents=True, exist_ok=True)
        run_cmd(["colmap", "image_registrator", "--database_path", str(loc_db), "--input_path", str(train_m0), "--output_path", str(sparse_loc)])

        imgs_loc = read_images_bin(sparse_loc / "images.bin")
        by_tr = {r.name: r for r in imgs_to.values()}
        by_loc = {r.name: r for r in imgs_loc.values()}
        shared = sorted(set(by_tr) & set(by_loc))
        s_al, R_al, t_al = umeyama_sim3(
            np.array([camera_center(by_loc[n]) for n in shared]),
            np.array([camera_center(by_tr[n]) for n in shared]),
        )
        comb = to_root / "sparse_combined" / "0"
        comb.mkdir(parents=True, exist_ok=True)
        shutil.copy2(train_m0 / "cameras.bin", comb / "cameras.bin")
        shutil.copy2(train_m0 / "points3D.bin", comb / "points3D.bin")
        comb_imgs = dict(imgs_to)
        nid = max(comb_imgs) + 1
        for r in imgs_loc.values():
            if r.name.startswith("holdout_"):
                C_new = s_al * (R_al @ camera_center(r)) + t_al
                R_new = qvec2rotmat(r.qvec) @ R_al.T
                comb_imgs[nid] = ImageRecord(nid, rotmat2qvec(R_new), -R_new @ C_new, 1, r.name, np.zeros((0, 2)), np.zeros((0,), dtype=np.int64))
                nid += 1
        write_images_bin(comb_imgs, comb / "images.bin")

        (ns_ds / "images").mkdir(parents=True, exist_ok=True)
        for p in sorted((to_root / "all_images").glob("*.png")):
            shutil.copy2(p, ns_ds / "images" / p.name)
        for sd in ("images_2", "images_4"):
            if (local_sfm / sd).is_dir():
                (ns_ds / sd).mkdir(parents=True, exist_ok=True)
                for p in sorted((local_sfm / sd).glob("*.png")):
                    if p.name.startswith("orbit_") or p.name.startswith("holdout_"):
                        shutil.copy2(p, ns_ds / sd / p.name)
        colmap_to_json(recon_dir=comb, output_dir=ns_ds)
        write_points3d_ply(pts_to, ns_ds / "sparse_pc.ply")
        run_cmd([sys.executable, str(SCRIPTS_DIR / "attach_masks.py"), "--dataset", str(ns_ds), "--source-masks", str(to_root / "masks_src")])

        joint_split = json.loads((local_sfm / "transforms_orbit_views_100.json").read_text(encoding="utf-8"))
        tm = json.loads((ns_ds / "transforms.json").read_text(encoding="utf-8"))
        avail = {Path(fr["file_path"]).name for fr in tm["frames"]}
        tm["ply_file_path"] = "sparse_pc.ply"
        tm["train_filenames"] = [fr["file_path"] for fr in tm["frames"] if Path(fr["file_path"]).name.startswith("orbit_")]
        tm["val_filenames"] = [f for f in joint_split["val_filenames"] if Path(f).name in avail]
        tm["test_filenames"] = [f for f in joint_split["test_filenames"] if Path(f).name in avail]
        split_to.write_text(json.dumps(tm, indent=2), encoding="utf-8")

    out_to = Path("/content/outputs_train_only_no_app")
    t0 = time.perf_counter()
    subprocess.run([
        "ns-train", "nerfacto",
        "--experiment-name", "box_1_train_only_nerfacto_no_app",
        "--output-dir", str(out_to),
        "--max-num-iterations", str(BASELINE_ITERS),
        "--vis", "tensorboard",
        "--pipeline.datamanager.images-on-gpu", "False",
        CAM_OPT_FLAG, "off",
        "--pipeline.model.use-appearance-embedding", "False",
        "nerfstudio-data",
        "--data", str(split_to),
        "--downscale-factor", str(DOWNSCALE_FACTOR),
    ], check=True)
    wall_s = round(time.perf_counter() - t0, 2)
    cfg = sorted((out_to / "box_1_train_only_nerfacto_no_app").glob("**/config.yml"), key=lambda p: p.stat().st_mtime)[-1]
    ev_j = LOCAL_OUT / "eval_box_1_train_only_nerfacto_no_app.json"
    run_cmd([
        sys.executable, str(SCRIPTS_DIR / "profile_and_render.py"),
        "--config", str(cfg), "--data", str(split_to),
        "--load-dir", str(cfg.parent / "nerfstudio_models"),
        "--output-json", str(ev_j), "--render-dir", str(LOCAL_OUT / "renders_train_only_no_app"),
    ])
    m = json.loads(ev_j.read_text(encoding="utf-8"))["metrics"]
    df_to = pd.DataFrame([{
        "object_id": "box_1", "protocol": "train_only_colmap", "method": "nerfacto_no_app",
        "wall_clock_sec": wall_s, "fg_psnr": m["foreground_only_psnr_mean"],
        "ssim": m["ssim_mean"], "lpips_full": m["lpips_mean"], "lpips_cropped": m.get("cropped_lpips_mean"),
        "render_fps": m["render_fps"],
    }])
    display(df_to)
    df_to.to_csv(LOCAL_OUT / "train_only_colmap_no_app.csv", index=False)
    shutil.copy2(LOCAL_OUT / "train_only_colmap_no_app.csv", DRIVE_OUT / "train_only_colmap_no_app.csv")

if RUN_30K_NO_APP:
    split_100 = local_sfm / "transforms_orbit_views_100.json"
    out_30k = Path("/content/outputs_30k_no_app")
    t0 = time.perf_counter()
    subprocess.run([
        "ns-train", "nerfacto",
        "--experiment-name", "box_1_orbit_100_30k_nerfacto_no_app",
        "--output-dir", str(out_30k),
        "--max-num-iterations", "30000",
        "--vis", "tensorboard",
        "--pipeline.datamanager.images-on-gpu", "False",
        CAM_OPT_FLAG, "off",
        "--pipeline.model.use-appearance-embedding", "False",
        "nerfstudio-data",
        "--data", str(split_100),
        "--downscale-factor", str(DOWNSCALE_FACTOR),
    ], check=True)
    wall_s = round(time.perf_counter() - t0, 2)
    cfg = sorted((out_30k / "box_1_orbit_100_30k_nerfacto_no_app").glob("**/config.yml"), key=lambda p: p.stat().st_mtime)[-1]
    ev_j = LOCAL_OUT / "eval_box_1_orbit_100_30k_nerfacto_no_app.json"
    run_cmd([
        sys.executable, str(SCRIPTS_DIR / "profile_and_render.py"),
        "--config", str(cfg), "--data", str(split_100),
        "--load-dir", str(cfg.parent / "nerfstudio_models"),
        "--output-json", str(ev_j), "--render-dir", str(LOCAL_OUT / "renders_30k_no_app"),
    ])
    m = json.loads(ev_j.read_text(encoding="utf-8"))["metrics"]
    df_30k = pd.DataFrame([{
        "object_id": "box_1", "iterations": 30000, "method": "nerfacto_no_app",
        "wall_clock_sec": wall_s, "fg_psnr": m["foreground_only_psnr_mean"],
        "ssim": m["ssim_mean"], "lpips_full": m["lpips_mean"], "lpips_cropped": m.get("cropped_lpips_mean"),
        "render_fps": m["render_fps"],
    }])
    display(df_30k)
    df_30k.to_csv(LOCAL_OUT / "convergence_30k_no_app.csv", index=False)
    shutil.copy2(LOCAL_OUT / "convergence_30k_no_app.csv", DRIVE_OUT / "convergence_30k_no_app.csv")"""
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _src_lines(
                """#@title 5. [Metric Audit] Full vs. Bbox-Cropped AlexNet LPIPS Backfill Across Saved Renders
import shutil, sys
from pathlib import Path
import pandas as pd

if not RUN_CROPPED_LPIPS_BACKFILL:
    print("Skipped Metric Audit (RUN_CROPPED_LPIPS_BACKFILL=False)")
else:
    results_drive = DRIVE / "07_final_results" / "verification_outputs"
    dfs = []
    for tag, rroot in (
        ("nerfacto_no_app", results_drive / "renders_no_app"),
        ("baseline_all", results_drive / "renders"),
    ):
        if rroot.is_dir():
            out_csv = LOCAL_OUT / f"cropped_lpips_{tag}.csv"
            run_cmd([
                sys.executable, str(SCRIPTS_DIR / "compute_cropped_lpips.py"),
                "--renders-root", str(rroot),
                "--output-csv", str(out_csv),
                "--device", "cuda",
            ])
            d = pd.read_csv(out_csv)
            d["source_suite"] = tag
            dfs.append(d)
    if dfs:
        df_all = pd.concat(dfs, ignore_index=True)
        display(df_all)
        out_all = LOCAL_OUT / "cropped_lpips_all.csv"
        df_all.to_csv(out_all, index=False)
        shutil.copy2(out_all, DRIVE_OUT / out_all.name)
        print("Saved cropped LPIPS backfill ->", DRIVE_OUT / out_all.name)
    else:
        print("No saved render directories found on Drive under", results_drive)"""
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _src_lines(
                """#@title 6. [Priority #3] Export 360° Unmasked Side-by-Side Turntables (.mp4/.gif) & 3DGS .ply/.splat Assets
import shutil, sys
from pathlib import Path

if not RUN_DEMO_TURNTABLE_AND_SPLAT_EXPORT:
    print("Skipped Priority #3 (RUN_DEMO_TURNTABLE_AND_SPLAT_EXPORT=False)")
else:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    from export_splat_assets import export_gaussian_splat_ply

    vid_out = LOCAL_OUT / "videos"
    asset_out = LOCAL_OUT / "assets"
    vid_out.mkdir(parents=True, exist_ok=True)
    asset_out.mkdir(parents=True, exist_ok=True)

    for obj, exp in (("box_1", "orbit_100"), ("box_1", "orbit_050"), ("book_stack_1", "orbit_100")):
        local_sfm, local_models, local_no_app = ensure_staged(obj, copy_models=True, copy_no_app=True)
        split_name = "transforms_orbit_views_100.json" if exp == "orbit_100" else "transforms_orbit_views_050.json"
        data_json = local_sfm / split_name

        sp_cfgs = sorted((local_models / f"{exp}_splatfacto").glob("**/config.yml"), key=lambda p: p.stat().st_mtime)
        na_cfgs = sorted((local_no_app / f"{exp}_nerfacto").glob("**/config.yml"), key=lambda p: p.stat().st_mtime)

        if sp_cfgs and na_cfgs:
            run_cmd([
                sys.executable, str(SCRIPTS_DIR / "export_turntable_demo.py"),
                "--mode", "checkpoint-turntable",
                "--nerf-config", str(na_cfgs[-1]),
                "--splat-config", str(sp_cfgs[-1]),
                "--data", str(data_json),
                "--out-mp4", str(vid_out / f"turntable_{obj}_{exp}_unmasked.mp4"),
                "--out-gif", str(vid_out / f"turntable_{obj}_{exp}_unmasked.gif"),
                "--num-frames", str(TURNTABLE_FRAMES),
                "--fps", str(TURNTABLE_FPS),
                "--label", f"{obj} {exp}",
            ])
            print(f"Exported turntable video for {obj} {exp}")

        # Export 3DGS .ply + compact .splat on dense orbit_100 splatfacto checkpoints via path-patched config.yml
        if exp == "orbit_100" and sp_cfgs:
            sp_cfg = sp_cfgs[-1]
            ply_dir = asset_out / f"{obj}_ply"
            ply_dir.mkdir(parents=True, exist_ok=True)
            local_ckpt_dir = sp_cfg.parent / "nerfstudio_models"
            ply_file = export_gaussian_splat_ply(
                config_path=sp_cfg,
                output_dir=ply_dir,
                data_override=data_json,
                load_dir_override=local_ckpt_dir if local_ckpt_dir.is_dir() else None,
            )
            if ply_file.is_file():
                dst_ply = asset_out / f"{obj}_orbit_100_splatfacto.ply"
                shutil.copy2(ply_file, dst_ply)
                run_cmd([
                    sys.executable, str(SCRIPTS_DIR / "export_splat_assets.py"),
                    "--ply", str(dst_ply),
                    "--output-splat", str(asset_out / f"{obj}_orbit_100_splatfacto.splat"),
                    "--max-splats", str(MAX_WEB_SPLATS),
                    "--meta-json", str(asset_out / f"{obj}_orbit_100_splat_meta.json"),
                ])
                print(f"Exported .ply & .splat for {obj}")"""
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _src_lines(
                """#@title 7. Package ablation_results_bundle.zip onto Google Drive
import shutil, zipfile
from pathlib import Path

bundle_zip = DRIVE_OUT / "ablation_results_bundle.zip"
count = 0
with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(LOCAL_OUT.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in {".csv", ".json", ".mp4", ".gif", ".splat", ".ply", ".png"}:
            continue
        if p.name.lower() == "splat.ply" and p.parent.name.endswith("_ply"):
            continue
        zf.write(p, p.relative_to(LOCAL_OUT))
        count += 1
print(f"Bundled {count} files -> {bundle_zip} ({bundle_zip.stat().st_size / (1024*1024):.1f} MB)")
print("Next (on Windows workstation): python scripts/ingest_ablation_results.py --bundle ablation_results_bundle.zip")"""
            ),
        },
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main() -> None:
    nb = build_notebook()
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated {OUT_NB} ({len(nb['cells'])} cells, {OUT_NB.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
