"""Generate turnkey Google Colab notebook for the CV3D pipeline with embedded scripts."""
from __future__ import annotations

import json
from pathlib import Path

scripts_dir = Path("scripts")
script_names = [
    "audit_registration.py",
    "attach_masks.py",
    "create_condition_splits.py",
    "validate_dataset.py",
    "write_checksums.py",
    "verify_checksums.py",
    "eval_masked_metrics.py",
]
script_files = {
    name: (scripts_dir / name).read_text(encoding="utf-8")
    for name in script_names
}


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def code_cell(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


CELL_0_MD = r"""
# CV3D Pipeline: Multi-Object Reconstruction, Masking & Nerfstudio Benchmark
**Project:** From Photos to 3D: NeRF and Gaussian Splatting in Practice  
**Authors:** TBN & Team  
**Runtime:** Google Colab (T4 / L4 GPU recommended)

This turnkey notebook executes the complete end-to-end photogrammetry and 3D reconstruction pipeline on local `/content/` NVMe storage using self-contained archives prepared on Windows (`dataset_<OBJECT_ID>.tar`).

### Curated Objects
- `book_stack_1`: Stack of Books (IS-Net high-fidelity foreground masks)
- `book_stack_2`: Stack of Books v2 (IS-Net high-fidelity foreground masks)
- `box_1`: Textured Burlap Jewelry Box (IS-Net high-fidelity foreground masks)
- `shoe_1`: Blue Suede Sneaker (IS-Net high-fidelity foreground masks)

### Pipeline Stages
1. **0. Interactive Configuration**: Select target object and execution parameters via Colab form.
2. **1. Environment & GPU Preflight**: Check GPU, install stock COLMAP + FFmpeg + Nerfstudio stack, and set PyTorch 2.6+/2.11 flags.
3. **2. Drive Mount, Dataset Extraction & Scripts**: Transfer `dataset_<OBJECT_ID>.tar` to `/content/`, validate 8-bit PNGs, and restore all 7 utility scripts.
4. **3. Build or Cache `tiny-cuda-nn`**: Reuse cached Drive wheel for the active GPU/Python ABI, or compile with `nvcc -std=c++17` + `g++ -std=c++20`.
5. **4. Joint COLMAP SfM**: Stage 1x/2x/4x images, run COLMAP feature extraction, low-VRAM PyTorch GPU FP16 matching (`batch_size=16`, `MAX_K_CAP=4096`), WAL-safe SQLite (`DELETE` journal mode), C++ RANSAC verification, and fast incremental mapper.
6. **5. Registration Auditing**: Audit registered vs. submitted image counts per capture condition.
7. **6. Mask Attachment**: Attach single-channel binary masks (`0`/`255`) to `transforms.json` across `masks/`, `masks_2/`, `masks_4/`.
8. **7. Condition Splits**: Deterministic farthest-point camera sampling for all condition groups and view-count subsets against shared `holdout_` cameras.
9. **8. Dataset Validation**: Rigorous schema, image, mask dimension, and split disjointness validation.
10. **9. 500-Iteration Smoke Tests**: Validate `nerfacto` and `splatfacto` startup on GPU.
11. **10. Experiment Matrix, Evaluation & Backup**: Train `nerfacto` and `splatfacto` across conditions/subsets, compute FG PSNR, Masked PSNR, SSIM, LPIPS, and FPS, and sync checkpoints + `results.csv` to Google Drive.
12. **11. Archive Processed Reconstruction**: Package `joint_sfm` with SHA-256 manifest and sync to Google Drive.
13. **12. Verify Drive Backups & Re-Evaluate (Optional)**: Verify Drive artifacts and evaluate/sync any unscored local checkpoints.
"""

CELL_1_CONFIG = r"""
# @title ⚙️ 0. Pipeline Configuration & Object Selection
# @markdown Select which captured object dataset to process and train in this Colab session.

OBJECT_ID = "box_1"  # @param ["book_stack_1", "book_stack_2", "box_1", "shoe_1"]
DRIVE_PROJECT_FOLDER = "CV3D_Final_Project"  # @param {type:"string"}
DOWNSCALE_FACTOR = 2  # @param [1, 2, 4]
SFM_MATCHING_METHOD = "exhaustive"  # @param ["exhaustive", "vocab_tree"]
SMOKE_TEST_ONLY = False  # @param {type:"boolean"}
RUN_VIEW_SUBSETS = True  # @param {type:"boolean"}
FULL_TRAIN_ITERS = 10000  # @param {type:"integer"}

print(f"🎯 Target Object: {OBJECT_ID}")
print(f"📁 Google Drive Base: MyDrive/{DRIVE_PROJECT_FOLDER}")
print(f"🔍 Matching Method: {SFM_MATCHING_METHOD}")
print(f"🖼️ Downscale Factor: {DOWNSCALE_FACTOR}")
print(
    "🚀 Mode:"
    f" {'Smoke Test (500 iters)' if SMOKE_TEST_ONLY else f'Full Training ({FULL_TRAIN_ITERS} iters)'}"
)
"""

CELL_2_PREFLIGHT = r"""
# @title 🛠️ 1. Environment & GPU Preflight (Ubuntu 24.04 / T4 & L4 Setup)
# @markdown Verifies GPU allocation and installs stock COLMAP, FFmpeg, Nerfstudio, gsplat, LPIPS, and build tools.
!nvidia-smi

import os
import torch

assert torch.cuda.is_available(), "❌ No GPU detected! Go to Runtime -> Change runtime type -> T4 or L4 GPU."
gpu_name = torch.cuda.get_device_name(0)
cc_major, cc_minor = torch.cuda.get_device_capability(0)
arch_str = f"{cc_major}{cc_minor}"
print(f"✅ Detected GPU: {gpu_name} (Compute Capability {cc_major}.{cc_minor}, sm_{arch_str})")

# 1. Install clean Ubuntu packages (stock COLMAP 3.9.1 + runtime deps, no conflicting -dev libraries)
!apt-get update -qq
!DEBIAN_FRONTEND=noninteractive apt-get install -y -qq colmap ffmpeg xvfb libgl1 libglx-mesa0 libglib2.0-0 build-essential ninja-build cmake

# 2. Configure CUDA arch, headless Qt, and PyTorch 2.6+/2.11 checkpoint loading
os.environ["TCNN_CUDA_ARCHITECTURES"] = arch_str
os.environ["TORCH_CUDA_ARCH_LIST"] = f"{cc_major}.{cc_minor}"
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["MAX_JOBS"] = "4"

# 3. Install Nerfstudio stack + evaluation deps and pin setuptools<81 for tiny-cuda-nn builds
!pip install -q nerfstudio rembg onnxruntime-gpu scikit-image lpips
!pip install -q "setuptools<81" packaging wheel ninja

# 4. Verify installations (tiny-cuda-nn is installed/cached cleanly in Step 3 after Drive mount)
!which colmap
!python -c "import torch, gsplat, nerfstudio; print('✅ PyTorch, gsplat & Nerfstudio loaded!')"
!ns-process-data --help | head -n 4
!ns-train --help | head -n 4
"""

CELL_3_MOUNT_HEAD = r"""
# @title 📦 2. Mount Drive, Unpack Dataset & Restore All Pipeline Scripts
# @markdown Mounts Google Drive, unpacks dataset_<OBJECT_ID>.tar if needed, ensures 8-bit PNGs, and writes all 7 utility scripts to /content/project/scripts/.
import os
import shutil
from pathlib import Path
import cv2
from google.colab import drive

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

# 1. Mount Google Drive
drive.mount("/content/drive")
DRIVE = Path(f"/content/drive/MyDrive/{DRIVE_PROJECT_FOLDER}")
WORK = Path("/content/project")
WORK.mkdir(parents=True, exist_ok=True)

# 2. Stage dataset archive on local NVMe disk (skips if already unpacked)
archive_filename = f"dataset_{OBJECT_ID}.tar"
drive_archive_path = DRIVE / "99_archives" / archive_filename
local_archive_path = Path(f"/content/{archive_filename}")
data_root = WORK / "data"
data_root.mkdir(parents=True, exist_ok=True)
obj_dir = data_root / OBJECT_ID

if not (obj_dir / "images").exists() or len(list((obj_dir / "images").glob("*.png"))) == 0:
    if not local_archive_path.exists():
        if drive_archive_path.exists():
            print(f"📥 Copying {archive_filename} from Google Drive...")
            shutil.copy2(drive_archive_path, local_archive_path)
            print(f"✅ Copied archive ({local_archive_path.stat().st_size / (1024**3):.2f} GB)")
        else:
            raise FileNotFoundError(
                f"Could not find {archive_filename} in {drive_archive_path} or /content/."
            )
    print(f"📦 Extracting {archive_filename} to {data_root}...")
    !tar -xf "{local_archive_path}" -C "{data_root}"

img_count = len(list((obj_dir / "images").glob("*.png")))
mask_count = len(list((obj_dir / "masks").glob("*.png")))
print(f"📁 Verified {obj_dir}: {img_count} images, {mask_count} masks")

# 3. Ensure images are standard 8-bit uint8 (COLMAP compatibility)
converted = 0
for p in (obj_dir / "images").glob("*.png"):
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if im is not None and im.dtype != "uint8":
        cv2.imwrite(str(p), (im >> 8).astype("uint8"))
        converted += 1
if converted > 0:
    print(f"🔄 Converted {converted} images to 8-bit uint8.")
else:
    print("✅ All images are verified 8-bit uint8.")

# 4. Restore all 7 utility scripts into /content/project/scripts/
scripts_dir = WORK / "scripts"
scripts_dir.mkdir(parents=True, exist_ok=True)
"""

CELL_3_MOUNT_TAIL = r"""
for fname, code in embedded_scripts.items():
    (scripts_dir / fname).write_text(code, encoding="utf-8")
print(f"✅ Restored {len(embedded_scripts)} pipeline scripts in {scripts_dir.resolve()}: {sorted(embedded_scripts.keys())}")
"""

CELL_3_MOUNT = (
    CELL_3_MOUNT_HEAD.strip("\n")
    + "\n\nembedded_scripts = "
    + repr(script_files)
    + "\n"
    + CELL_3_MOUNT_TAIL.strip("\n")
)

CELL_4_TCNN = r"""
# @title ⚡ 3. Install or Build & Cache tiny-cuda-nn (C++17 NVCC + C++20 PyTorch 2.11)
# @markdown Reuses a matching cached tinycudann wheel from Google Drive if present; otherwise patches setup.py and compiles for the active GPU.
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
import torch

assert torch.cuda.is_available(), "❌ CUDA GPU required to install/build tiny-cuda-nn."
cc_major, cc_minor = torch.cuda.get_device_capability(0)
arch_str = f"{cc_major}{cc_minor}"
py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"

os.environ["TCNN_CUDA_ARCHITECTURES"] = arch_str
os.environ["TORCH_CUDA_ARCH_LIST"] = f"{cc_major}.{cc_minor}"
os.environ["MAX_JOBS"] = "4"

!pip install -q "setuptools<81" packaging wheel ninja

drive_folder = globals().get("DRIVE_PROJECT_FOLDER", "CV3D_Final_Project")
wheels_base = Path(f"/content/drive/MyDrive/{drive_folder}/08_colmap_build/wheels")
arch_wheel_dir = wheels_base / f"sm_{arch_str}"

cached_wheels = sorted(arch_wheel_dir.glob(f"tinycudann*{py_tag}*.whl")) if arch_wheel_dir.exists() else []
if not cached_wheels and wheels_base.exists():
    cached_wheels = sorted(wheels_base.glob(f"tinycudann*{py_tag}*.whl"))

TCNN_SMOKE_TEST = (
    "import torch, tinycudann as tcnn; "
    "enc = tcnn.Encoding(3, {'otype': 'HashGrid', 'n_levels': 4, 'n_features_per_level': 2, "
    "'log2_hashmap_size': 10, 'base_resolution': 16, 'per_level_scale': 1.5}); "
    "out = enc(torch.rand(8, 3, device='cuda')); "
    "torch.cuda.synchronize(); "
    "print(f'✅ tinycudann CUDA kernel verified on {torch.cuda.get_device_name(0)}: {tuple(out.shape)}')"
)

tcnn_ready = False
if cached_wheels:
    cached_whl = cached_wheels[-1]
    print(f"⚡ Found cached tinycudann wheel on Drive: {cached_whl}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", str(cached_whl)], check=True)
    chk = subprocess.run([sys.executable, "-c", TCNN_SMOKE_TEST], capture_output=True, text=True)
    if chk.returncode == 0:
        print(chk.stdout.strip())
        tcnn_ready = True
    else:
        print(f"⚠️ Cached wheel CUDA kernel test failed ({chk.stderr.strip().splitlines()[-1] if chk.stderr else 'unknown'}), rebuilding for sm_{arch_str}...")

if not tcnn_ready:
    tcnn_dir = Path("/tmp/tiny-cuda-nn")
    shutil.rmtree(tcnn_dir, ignore_errors=True)
    !git clone --depth 1 --recursive https://github.com/NVlabs/tiny-cuda-nn.git /tmp/tiny-cuda-nn

    setup_py = tcnn_dir / "bindings" / "torch" / "setup.py"
    txt = setup_py.read_text(encoding="utf-8")

    # 1. Fix deprecated pkg_resources import
    txt = txt.replace(
        "from pkg_resources import parse_version",
        "from packaging.version import parse as parse_version",
    )

    # 2. Keep cpp_standard = 17 for nvcc (.cu files), but force -std=c++20 for g++ (PyTorch 2.11 bindings.cpp)
    txt = re.sub(r"cpp_standard\s*=\s*\d+", "cpp_standard = 17", txt)
    txt = txt.replace(
        'cflags = [f"-std=c++{cpp_standard}"]',
        'cflags = ["-std=c++20", "-DFMT_CONSTEVAL="]',
    )
    txt = re.sub(
        r'cflags\s*=\s*\[\s*["\']-std=c\+\+1[47]["\']\s*\]',
        'cflags = ["-std=c++20", "-DFMT_CONSTEVAL="]',
        txt,
    )

    setup_py.write_text(txt, encoding="utf-8")
    print("🔧 Configured setup.py: nvcc=-std=c++17 (for .cu kernels), g++=-std=c++20 (for PyTorch 2.11 bindings.cpp)")

    torch_bindings_dir = tcnn_dir / "bindings" / "torch"
    print(f"⏳ Compiling tiny-cuda-nn wheel for sm_{arch_str} / {py_tag} (takes ~3 mins)...")
    res = subprocess.run(
        [sys.executable, "setup.py", "bdist_wheel"],
        cwd=str(torch_bindings_dir),
        capture_output=True,
        text=True,
    )

    built_wheels = sorted((torch_bindings_dir / "dist").glob("tinycudann*.whl"))
    if res.returncode == 0 and built_wheels:
        whl_path = built_wheels[-1]
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", str(whl_path)], check=True)
        subprocess.run([sys.executable, "-c", TCNN_SMOKE_TEST], check=True)

        if Path("/content/drive/MyDrive").exists():
            arch_wheel_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(whl_path, arch_wheel_dir / whl_path.name)
            print(f"☁️ Cached pre-built wheel to Google Drive: {arch_wheel_dir / whl_path.name}")
    else:
        print("❌ Build failed. Real ninja/compiler output:")
        full_log = (res.stdout + "\n" + res.stderr).splitlines()
        err_lines = [l for l in full_log if any(k in l.lower() for k in ("error:", "fatal", "failed"))]
        for l in (err_lines[-25:] if err_lines else full_log[-30:]):
            print(" ", l)
        raise RuntimeError("tiny-cuda-nn build failed; see compiler output above.")
"""

CELL_5_SFM = r"""
# @title 🚀 4. Joint COLMAP Reconstruction (Low-VRAM GPU Matcher + WAL-Safe SQLite + Fast Mapper)
# @markdown Stages 1x/2x/4x images, runs COLMAP feature extraction + low-VRAM PyTorch FP16 GPU matching (batch_size=16, MAX_K_CAP=4096) in DELETE journal mode, verifies geometry, and exports transforms.json + sparse_pc.ply.
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc, os, shutil, sqlite3, subprocess, time
from pathlib import Path
import cv2
from nerfstudio.process_data.colmap_utils import colmap_to_json
import numpy as np
import torch
import torch.nn.functional as F

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['GLOG_logtostderr'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# 0. Release any lingering GPU memory from previous object runs
gc.collect()
if torch.cuda.is_available():
  torch.cuda.empty_cache()
  torch.cuda.ipc_collect()

output_sfm_dir = Path(f'/content/project/data/processed/{OBJECT_ID}/joint_sfm')
image_data_dir = Path(f'/content/project/data/{OBJECT_ID}/images')
drive_sfm_backup = DRIVE / '09_checkpoints' / f'{OBJECT_ID}_joint_sfm'

output_sfm_dir.mkdir(parents=True, exist_ok=True)
dst_img_dir = output_sfm_dir / 'images'
dst_img2_dir = output_sfm_dir / 'images_2'
dst_img4_dir = output_sfm_dir / 'images_4'

# 1. Stage images (1x, 2x, 4x) if not already staged
src_imgs = sorted(image_data_dir.glob('*.png'))
if not dst_img_dir.exists() or len(list(dst_img_dir.glob('*.png'))) != len(
    src_imgs
):
  print('🖼️ Staging original images and generating 2x and 4x downscales...')
  dst_img_dir.mkdir(parents=True, exist_ok=True)
  dst_img2_dir.mkdir(parents=True, exist_ok=True)
  dst_img4_dir.mkdir(parents=True, exist_ok=True)

  def _process_one(p: Path):
    shutil.copy2(p, dst_img_dir / p.name)
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    cv2.imwrite(
        str(dst_img2_dir / p.name),
        cv2.resize(im, (w // 2, h // 2), interpolation=cv2.INTER_AREA),
    )
    cv2.imwrite(
        str(dst_img4_dir / p.name),
        cv2.resize(im, (w // 4, h // 4), interpolation=cv2.INTER_AREA),
    )

  with ThreadPoolExecutor(max_workers=8) as ex:
    list(ex.map(_process_one, src_imgs))
  print(f'✅ Prepared {len(src_imgs)} images across 1x, 2x, and 4x scales.')

# 2. Restore from Google Drive if already completed previously
if (drive_sfm_backup / 'transforms.json').exists() and (
    drive_sfm_backup / 'sparse_pc.ply'
).exists():
  print(f'📦 Found pre-computed SfM in Google Drive: {drive_sfm_backup}')
  shutil.copytree(drive_sfm_backup, output_sfm_dir, dirs_exist_ok=True)
  print(
      '✅ Restored transforms.json, sparse_pc.ply, and colmap/ from Google'
      ' Drive!'
  )
else:
  colmap_dir = output_sfm_dir / 'colmap'
  colmap_dir.mkdir(parents=True, exist_ok=True)
  db_path = colmap_dir / 'database.db'
  sparse_dir = colmap_dir / 'sparse'
  sparse_dir.mkdir(parents=True, exist_ok=True)

  colmap_bin = '/usr/bin/colmap'
  MAX_IMAGE_ID = 2147483647

  def run_colmap_cmd(cmd: list[str], step_name: str):
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail_lines = []
    for line in proc.stdout:
      s = line.strip()
      if s:
        tail_lines.append(s)
        if len(tail_lines) > 35:
          tail_lines.pop(0)
        if any(
            k in s
            for k in (
                'SQLite error',
                'Check failed',
                'FATAL',
                'ERROR',
                'what()',
            )
        ):
          print(f'  ❌ [{step_name}] {s}')
    proc.wait()
    if proc.returncode != 0:
      print(f'\n--- Last 20 log lines from {step_name} ---')
      for l in tail_lines[-20:]:
        print(' ', l)
      raise RuntimeError(f'{step_name} failed with exit code {proc.returncode}')

  # --- STEP A: Attempt to salvage features/matches into RAM before wiping all WAL/SHM files ---
  salvaged_cams, salvaged_imgs, salvaged_kps, salvaged_descs, salvaged_matches = (
      [],
      [],
      [],
      [],
      [],
  )

  if db_path.exists():
    # If database_native_391.db-wal was left behind when clean_db was moved to db_path, reunite them first
    orphan_wal = colmap_dir / 'database_native_391.db-wal'
    orphan_db = colmap_dir / 'database_native_391.db'
    candidate_dbs = []
    if orphan_wal.exists():
      shutil.copy2(db_path, orphan_db)
      candidate_dbs.append(orphan_db)
    candidate_dbs.append(db_path)

    for cand_db in candidate_dbs:
      try:
        conn = sqlite3.connect(str(cand_db))
        cam_cols = {
            c[1] for c in conn.execute('PRAGMA table_info(cameras)').fetchall()
        }
        if 'prior_focal_length' in cam_cols:
          cams = conn.execute(
              'SELECT camera_id, model, width, height, params,'
              ' prior_focal_length FROM cameras'
          ).fetchall()
        else:
          cams = [
              (cid, mdl, w, h, prm, 0)
              for cid, mdl, w, h, prm in conn.execute(
                  'SELECT camera_id, model, width, height, params FROM cameras'
              ).fetchall()
          ]
        imgs = conn.execute(
            'SELECT image_id, name, camera_id FROM images'
        ).fetchall()
        kps = conn.execute(
            'SELECT image_id, rows, cols, data FROM keypoints WHERE rows > 0'
        ).fetchall()
        descs = conn.execute(
            'SELECT image_id, rows, cols, data FROM descriptors WHERE rows > 0'
        ).fetchall()
        try:
          mtchs = conn.execute(
              'SELECT pair_id, rows, cols, data FROM matches WHERE rows >= 15'
              ' AND cols = 2'
          ).fetchall()
        except Exception:
          mtchs = []
        conn.close()

        if len(imgs) == len(src_imgs) and len(descs) == len(src_imgs):
          salvaged_cams, salvaged_imgs, salvaged_kps, salvaged_descs, salvaged_matches = (
              cams,
              imgs,
              kps,
              descs,
              mtchs,
          )
          print(
              f'✅ Salvaged {len(descs)} SIFT feature sets and'
              f' {len(mtchs)} matched pairs from {cand_db.name}!'
          )
          break
      except Exception:
        try:
          conn.close()
        except Exception:
          pass

  # Wipe ALL old .db, .db-wal, .db-shm, .db-journal files so zero WAL corruption can exist
  for f_old in colmap_dir.glob('*database*'):
    if f_old.is_file():
      f_old.unlink()

  run_colmap_cmd(
      [colmap_bin, 'database_creator', '--database_path', str(db_path)],
      'database_creator',
  )

  if salvaged_descs:
    # Switch database to DELETE journal mode (no -wal/-shm sidecar files!) and insert salvaged data
    # Also cap keypoints/descriptors at 4096 per image so RANSAC & Bundle Adjustment run 5x faster
    capped_kps = []
    capped_descs = []
    did_cap = False
    for (iid_k, r_k, c_k, data_k), (iid_d, r_d, c_d, data_d) in zip(
        salvaged_kps, salvaged_descs
    ):
      if r_k > 4096 and r_k == r_d:
        did_cap = True
        idx = np.linspace(0, r_k - 1, 4096, dtype=np.int64)
        kp_arr = np.frombuffer(data_k, dtype=np.float32).reshape(r_k, c_k)[idx]
        desc_arr = np.frombuffer(data_d, dtype=np.uint8).reshape(r_d, c_d)[idx]
        capped_kps.append((iid_k, 4096, c_k, kp_arr.tobytes()))
        capped_descs.append((iid_d, 4096, c_d, desc_arr.tobytes()))
      else:
        capped_kps.append((iid_k, r_k, c_k, data_k))
        capped_descs.append((iid_d, r_d, c_d, data_d))

    if did_cap:
      salvaged_matches = []
      print(
          '⚡ Downsampled >4k keypoints -> 4,096 keypoints per frame for faster'
          ' RANSAC & bundle adjustment.'
      )

    conn = sqlite3.connect(str(db_path))
    conn.execute('PRAGMA journal_mode=DELETE;')
    conn.execute('PRAGMA synchronous=NORMAL;')
    conn.executemany(
        'INSERT INTO cameras (camera_id, model, width, height, params,'
        ' prior_focal_length) VALUES (?, ?, ?, ?, ?, ?)',
        salvaged_cams,
    )
    conn.executemany(
        'INSERT INTO images (image_id, name, camera_id) VALUES (?, ?, ?)',
        salvaged_imgs,
    )
    conn.executemany(
        'INSERT INTO keypoints (image_id, rows, cols, data) VALUES (?, ?, ?,'
        ' ?)',
        capped_kps,
    )
    conn.executemany(
        'INSERT INTO descriptors (image_id, rows, cols, data) VALUES (?, ?, ?,'
        ' ?)',
        capped_descs,
    )
    conn.commit()
    conn.close()
    del (
        salvaged_cams,
        salvaged_imgs,
        salvaged_kps,
        salvaged_descs,
        capped_kps,
        capped_descs,
    )
    gc.collect()
  else:
    print(
        f'🔍 Extracting SIFT features (max 4,096 keypoints @ 1600px) for'
        f' {len(src_imgs)} images...'
    )
    t_ext = time.time()
    run_colmap_cmd(
        [
            colmap_bin,
            'feature_extractor',
            '--database_path',
            str(db_path),
            '--image_path',
            str(dst_img_dir),
            '--ImageReader.single_camera',
            '1',
            '--ImageReader.camera_model',
            'OPENCV',
            '--SiftExtraction.use_gpu',
            '0',
            '--SiftExtraction.num_threads',
            '-1',
            '--SiftExtraction.max_image_size',
            '1600',
            '--SiftExtraction.max_num_features',
            '4096',
        ],
        'feature_extractor',
    )
    print(f'✅ Feature extraction complete in {time.time() - t_ext:.1f}s!')

  # --- STEP B: Low-VRAM Batched GPU Matching (<1.2 GB VRAM, ~5s) ---
  if not salvaged_matches:
    gc.collect()
    if torch.cuda.is_available():
      torch.cuda.empty_cache()

    t0 = time.time()
    print(
        '⚡ Computing SIFT matches on GPU via low-VRAM vectorized PyTorch...'
    )
    conn = sqlite3.connect(str(db_path))
    conn.execute('PRAGMA journal_mode=DELETE;')
    img_rows = conn.execute(
        'SELECT image_id, name FROM images ORDER BY image_id'
    ).fetchall()
    desc_rows = dict(
        conn.execute('SELECT image_id, data FROM descriptors').fetchall()
    )
    shape_rows = dict(
        conn.execute('SELECT image_id, rows FROM descriptors').fetchall()
    )
    conn.close()

    img_ids = [r[0] for r in img_rows]
    M = len(img_ids)
    # Strictly cap per-image descriptors loaded into GPU at 4096 (indices 0..4095 map 1:1 to keypoints 0..4095)
    MAX_K_CAP = 4096
    lengths = [min(int(shape_rows.get(iid, 0)), MAX_K_CAP) for iid in img_ids]
    max_k = min(max(lengths), MAX_K_CAP)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    all_desc = torch.zeros((M, max_k, 128), dtype=torch.float16, device=device)
    valid_mask = torch.zeros((M, max_k), dtype=torch.bool, device=device)

    for idx, iid in enumerate(img_ids):
      raw_k = int(shape_rows.get(iid, 0))
      k = lengths[idx]
      if k > 0 and desc_rows.get(iid) is not None:
        arr = np.frombuffer(desc_rows[iid], dtype=np.uint8).reshape(raw_k, 128)[
            :k
        ]
        t = torch.from_numpy(arr.copy()).to(device=device, dtype=torch.float32)
        all_desc[idx, :k] = F.normalize(t, p=2, dim=1).to(torch.float16)
        valid_mask[idx, :k] = True

    del desc_rows
    gc.collect()

    raw_pair_dict = {}
    batch_size = 16  # Uses only ~0.5 GB VRAM per batch while saturating GPU Tensor Cores
    with torch.no_grad():
      for i in range(M - 1):
        ni = lengths[i]
        if ni < 15:
          continue
        di = all_desc[i, :ni]
        arange_i = torch.arange(ni, device=device).unsqueeze(0)
        for j_start in range(i + 1, M, batch_size):
          j_end = min(M, j_start + batch_size)
          dbatch = all_desc[j_start:j_end]
          vbatch = valid_mask[j_start:j_end]

          sim = torch.matmul(di.unsqueeze(0), dbatch.transpose(1, 2))
          sim.masked_fill_(~vbatch.unsqueeze(1), -2.0)

          top2_vals, top2_idx = torch.topk(sim, k=2, dim=2)
          nn_j = top2_idx[:, :, 0]
          best_i_for_j = torch.argmax(sim, dim=1)
          mutual_i = torch.gather(best_i_for_j, dim=1, index=nn_j)
          del sim, best_i_for_j, top2_idx

          d1_sq = (2.0 - 2.0 * top2_vals[:, :, 0].float()).clamp_(min=0.0)
          d2_sq = (2.0 - 2.0 * top2_vals[:, :, 1].float()).clamp_(min=1e-6)
          del top2_vals

          valid = (
              (mutual_i == arange_i)
              & (d1_sq <= 0.64 * d2_sq)
              & (d1_sq <= 0.49)
          )
          del mutual_i, d1_sq, d2_sq

          counts = valid.sum(dim=1).cpu().numpy()
          passing_b = np.nonzero(counts >= 20)[0]
          if len(passing_b) > 0:
            valid_sub = valid[passing_b].cpu().numpy()
            nn_j_sub = nn_j[passing_b].cpu().numpy()
            for idx_sub, b_idx in enumerate(passing_b):
              j = j_start + int(b_idx)
              m_i = np.nonzero(valid_sub[idx_sub])[0].astype(np.uint32)
              m_j = nn_j_sub[idx_sub, m_i].astype(np.uint32)
              pairs_arr = np.stack([m_i, m_j], axis=1)
              id1, id2 = img_ids[i], img_ids[j]
              if id1 > id2:
                id1, id2 = id2, id1
                pairs_arr = pairs_arr[:, ::-1]
              raw_pair_dict[(id1, id2)] = pairs_arr
          del valid, nn_j

    del all_desc, valid_mask
    gc.collect()
    if torch.cuda.is_available():
      torch.cuda.empty_cache()
    print(
        f'✅ Vectorized GPU SIFT matching finished in {time.time() - t0:.1f}s!'
        f' ({len(raw_pair_dict)} candidate pairs with >=20 matches)'
    )
  else:
    raw_pair_dict = {}
    for pid, r_cnt, c_cnt, blob in salvaged_matches:
      if r_cnt >= 20:
        id1, id2 = int(pid // MAX_IMAGE_ID), int(pid % MAX_IMAGE_ID)
        raw_pair_dict[(id1, id2)] = np.frombuffer(
            blob, dtype=np.uint32
        ).reshape(r_cnt, 2)
    del salvaged_matches

  # Keep top-35 strongest partner views per image so RANSAC finishes in ~10s with full multi-trajectory coverage
  conn = sqlite3.connect(str(db_path))
  id_to_name = dict(
      conn.execute('SELECT image_id, name FROM images').fetchall()
  )
  conn.close()

  adj = defaultdict(list)
  for (id1, id2), arr in raw_pair_dict.items():
    cnt = len(arr)
    adj[id1].append((cnt, id1, id2))
    adj[id2].append((cnt, id1, id2))

  selected_keys = set()
  for iid, plist in adj.items():
    plist.sort(key=lambda x: x[0], reverse=True)
    for _, id1, id2 in plist[:35]:
      selected_keys.add((id1, id2))

  matches_to_write = []
  pair_lines = []
  for id1, id2 in sorted(selected_keys):
    arr = raw_pair_dict[(id1, id2)]
    pair_id = id1 * MAX_IMAGE_ID + id2
    matches_to_write.append((pair_id, arr.shape[0], 2, arr.tobytes()))
    pair_lines.append(f'{id_to_name[id1]} {id_to_name[id2]}')

  del raw_pair_dict
  gc.collect()

  pairs_txt = colmap_dir / 'candidate_pairs.txt'
  pairs_txt.write_text('\n'.join(pair_lines) + '\n', encoding='utf-8')

  # Write selected matches cleanly in DELETE journal mode and explicitly close connection
  conn = sqlite3.connect(str(db_path))
  conn.execute('PRAGMA journal_mode=DELETE;')
  conn.execute('PRAGMA synchronous=FULL;')
  conn.execute('DELETE FROM matches')
  conn.execute('DELETE FROM two_view_geometries')
  conn.executemany(
      'INSERT INTO matches (pair_id, rows, cols, data) VALUES (?, ?, ?, ?)',
      matches_to_write,
  )
  conn.commit()
  integrity = conn.execute('PRAGMA integrity_check;').fetchone()[0]
  conn.close()
  del matches_to_write
  gc.collect()

  # Ensure zero leftover -wal, -shm, or -journal files exist before calling C++ COLMAP
  for sidecar in [
      colmap_dir / 'database.db-wal',
      colmap_dir / 'database.db-shm',
      colmap_dir / 'database.db-journal',
  ]:
    if sidecar.exists():
      sidecar.unlink()

  print(
      f'🔒 SQLite integrity_check: {integrity} | Verifying'
      f' {len(pair_lines)} top pairs with C++ RANSAC...'
  )
  t_ver = time.time()
  run_colmap_cmd(
      [
          colmap_bin,
          'matches_importer',
          '--database_path',
          str(db_path),
          '--match_list_path',
          str(pairs_txt),
          '--match_type',
          'pairs',
          '--SiftMatching.use_gpu',
          '0',
          '--TwoViewGeometry.max_num_trials',
          '2000',
      ],
      'matches_importer',
  )

  conn = sqlite3.connect(str(db_path))
  n_verified = conn.execute(
      'SELECT COUNT(*) FROM two_view_geometries WHERE rows >= 15'
  ).fetchone()[0]
  conn.close()
  print(
      f'✅ Geometric verification complete in {time.time() - t_ver:.1f}s:'
      f' {n_verified} verified inlier pairs!'
  )

  # --- STEP C: Fast Incremental Mapper (Bundle Adjustment) ---
  print(
      '🗺️ Running COLMAP incremental mapper (single unified model, fast BA)...'
  )
  for old_sub in sparse_dir.glob('*'):
    if old_sub.is_dir():
      shutil.rmtree(old_sub)

  mapper_cmd = [
      colmap_bin,
      'mapper',
      '--database_path',
      str(db_path),
      '--image_path',
      str(dst_img_dir),
      '--output_path',
      str(sparse_dir),
      '--Mapper.multiple_models',
      '0',
      '--Mapper.num_threads',
      '-1',
      '--Mapper.ba_global_images_ratio',
      '1.4',
      '--Mapper.ba_global_points_ratio',
      '1.4',
      '--Mapper.ba_global_max_num_iterations',
      '25',
      '--Mapper.ba_global_max_refinements',
      '2',
      '--Mapper.ba_local_max_num_iterations',
      '15',
      '--Mapper.ba_local_max_refinements',
      '1',
  ]
  proc = subprocess.Popen(
      mapper_cmd,
      stdout=subprocess.PIPE,
      stderr=subprocess.STDOUT,
      text=True,
      bufsize=1,
  )
  reg_count = 0
  recent_lines = []
  for line in proc.stdout:
    s_line = line.strip()
    if s_line:
      recent_lines.append(s_line)
      if len(recent_lines) > 40:
        recent_lines.pop(0)
    if 'Registering image #' in s_line or 'num_reg_frames=' in s_line:
      reg_count += 1
      if reg_count % 15 == 0 or reg_count <= 5:
        print(f'  📸 {s_line.split("]")[-1].strip()}')
    elif any(
        k in s_line
        for k in ('Check failed', 'FATAL', 'SQLite error', 'Exception', 'Error')
    ):
      print(f'  ❌ {s_line}')
  proc.wait()

  if proc.returncode != 0:
    print('\n--- Last 20 lines of COLMAP mapper log ---')
    for l in recent_lines[-20:]:
      print(' ', l)
    raise RuntimeError(f'COLMAP mapper exited with code {proc.returncode}')

  # --- STEP D: Export to Nerfstudio transforms.json & sparse_pc.ply ---
  sub_models = [p for p in sparse_dir.glob('*') if (p / 'images.bin').exists()]
  assert (
      sub_models
  ), '❌ COLMAP mapper produced no sparse model in colmap/sparse!'
  best_model = max(sub_models, key=lambda p: (p / 'images.bin').stat().st_size)
  if best_model != sparse_dir / '0':
    shutil.copytree(best_model, sparse_dir / '0', dirs_exist_ok=True)

  print('📄 Converting COLMAP model to transforms.json and sparse_pc.ply...')
  num_frames = colmap_to_json(
      recon_dir=sparse_dir / '0', output_dir=output_sfm_dir
  )
  print(
      f'🎉 Reconstructed {num_frames} frames! transforms.json and sparse_pc.ply'
      ' created.'
  )

  # Backup to Google Drive
  if (output_sfm_dir / 'transforms.json').exists():
    print(f'☁️ Backing up SfM outputs to Google Drive: {drive_sfm_backup}...')
    drive_sfm_backup.mkdir(parents=True, exist_ok=True)
    for item in ['transforms.json', 'sparse_pc.ply', 'colmap/database.db']:
      s = output_sfm_dir / item
      d = drive_sfm_backup / item
      if s.exists():
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
    shutil.copytree(
        sparse_dir, drive_sfm_backup / 'colmap' / 'sparse', dirs_exist_ok=True
    )
    print('✅ Google Drive backup complete!')
"""

CELL_6_AUDIT = r"""
# @title 5. Audit Registration Rates by Capture Condition
# @markdown Analyzes COLMAP registration success across orbit, spiral, blur, and holdout passes.
import pandas as pd
from pathlib import Path

output_sfm_dir = Path(f"/content/project/data/processed/{OBJECT_ID}/joint_sfm")
audit_csv = Path(f"/content/project/data/processed/{OBJECT_ID}/registration_by_condition.csv")

!python /content/project/scripts/audit_registration.py \
  --input-images /content/project/data/{OBJECT_ID}/images \
  --transforms {output_sfm_dir}/transforms.json \
  --output-csv {audit_csv}

df_audit = pd.read_csv(audit_csv)
print("\n📊 Registration Audit Summary:")
display(df_audit)
"""

CELL_7_MASKS = r"""
# @title 6. Attach Pre-Computed High-Fidelity Masks to transforms.json
# @markdown Attaches foreground masks with multi-scale downscaling matching image scales.
from pathlib import Path

output_sfm_dir = Path(f"/content/project/data/processed/{OBJECT_ID}/joint_sfm")

!python /content/project/scripts/attach_masks.py \
  --dataset {output_sfm_dir} \
  --source-masks /content/project/data/{OBJECT_ID}/masks
"""

CELL_8_SPLITS = r"""
# @title 7. Generate View-Count & Trajectory Splits
# @markdown Creates condition splits (100%, 50%, 25%) anchored to the shared held-out evaluation set.
import json
from pathlib import Path

output_sfm_dir = Path(f"/content/project/data/processed/{OBJECT_ID}/joint_sfm")
with open(output_sfm_dir / "transforms.json", encoding="utf-8") as f:
    t_meta = json.load(f)
fnames = [frame["file_path"] for frame in t_meta.get("frames", [])]
candidate_prefixes = ["orbit_", "spiral_", "blur_moderate_", "blur_heavy_", "blur_1_50_", "blur_1_25_"]
conditions = [pfx for pfx in candidate_prefixes if any(Path(fn).name.startswith(pfx) for fn in fnames)]
print(f"Detected condition prefixes: {conditions}")

for cond in conditions:
    print(f"\n⚙️ Generating splits for condition: {cond}")
    !python /content/project/scripts/create_condition_splits.py \
      --dataset {output_sfm_dir} \
      --condition-prefix {cond} \
      --holdout-prefix holdout_ \
      --ratios 1.0,0.5,0.25
"""

CELL_9_VALIDATE = r"""
# @title 8. Validate Dataset Schema & Mask Pairings
# @markdown Validates that all image/mask dimensions, channel depths, and split disjointness are verified.
from pathlib import Path

output_sfm_dir = Path(f"/content/project/data/processed/{OBJECT_ID}/joint_sfm")

!python /content/project/scripts/validate_dataset.py \
  --dataset {output_sfm_dir} \
  --transforms transforms_orbit_views_100.json \
  --require-masks
"""

CELL_10_SMOKE = r"""
# @title 9. 500-Iteration Smoke Tests (nerfacto & splatfacto)
# @markdown Verifies model initialization, CUDA loss backwards pass, and tensorboard logging.
from pathlib import Path

output_sfm_dir = Path(f"/content/project/data/processed/{OBJECT_ID}/joint_sfm")
smoke_out = Path(f"/content/outputs/{OBJECT_ID}_smoke")

print("🚀 Starting nerfacto smoke test (500 iters)...")
!ns-train nerfacto \
  --output-dir {smoke_out} \
  --experiment-name smoke_nerfacto \
  --max-num-iterations 500 \
  --vis tensorboard \
  --pipeline.datamanager.images-on-gpu False \
  nerfstudio-data \
  --data {output_sfm_dir}/transforms_orbit_views_100.json \
  --downscale-factor {DOWNSCALE_FACTOR}

print("\n🚀 Starting splatfacto smoke test (500 iters)...")
!ns-train splatfacto \
  --output-dir {smoke_out} \
  --experiment-name smoke_splatfacto \
  --max-num-iterations 500 \
  --vis tensorboard \
  --pipeline.datamanager.images-on-gpu False \
  nerfstudio-data \
  --data {output_sfm_dir}/transforms_orbit_views_100.json \
  --downscale-factor {DOWNSCALE_FACTOR}
"""

CELL_11_MATRIX = r"""
# @title 🏆 10. Run Experiment Matrix, Evaluate & Backup Checkpoints
# @markdown Executes full training, automated held-out test evaluation (FG PSNR, Masked PSNR, SSIM, LPIPS, FPS), and immediate Google Drive backup.
import json
import os
import shutil
import time
from pathlib import Path
import pandas as pd

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
output_sfm_dir = Path(f"/content/project/data/processed/{OBJECT_ID}/joint_sfm")

if SMOKE_TEST_ONLY:
    print(f"ℹ️ SMOKE_TEST_ONLY is True. Skipping full {FULL_TRAIN_ITERS}-iteration matrix.")
    print("👉 Set SMOKE_TEST_ONLY = False in Cell 0 and re-run this cell for full benchmarks.")
else:
    experiments = []
    for cond_tag in ["orbit", "spiral", "blur_moderate", "blur_heavy", "blur_1_50", "blur_1_25"]:
        split_file = f"transforms_{cond_tag}_views_100.json"
        if (output_sfm_dir / split_file).exists():
            experiments.append(("nerfacto", split_file, f"{cond_tag}_100"))
            experiments.append(("splatfacto", split_file, f"{cond_tag}_100"))

    if RUN_VIEW_SUBSETS:
        for ratio_tag in ["050", "025"]:
            split_file = f"transforms_orbit_views_{ratio_tag}.json"
            if (output_sfm_dir / split_file).exists():
                experiments.append(("nerfacto", split_file, f"orbit_{ratio_tag}"))
                experiments.append(("splatfacto", split_file, f"orbit_{ratio_tag}"))

    results = []
    out_base = Path(f"/content/outputs/{OBJECT_ID}")
    out_base.mkdir(parents=True, exist_ok=True)
    res_csv = Path(f"/content/project/data/processed/{OBJECT_ID}/results.csv")
    drive_res_dir = DRIVE / "07_final_results" / OBJECT_ID
    drive_res_dir.mkdir(parents=True, exist_ok=True)
    drive_models_dir = DRIVE / "09_checkpoints" / f"{OBJECT_ID}_trained_models"
    drive_models_dir.mkdir(parents=True, exist_ok=True)

    for method, split_file, exp_name in experiments:
        split_path = output_sfm_dir / split_file
        run_name = f"{exp_name}_{method}"
        exp_dir = out_base / run_name
        print("\n==========================================")
        print(f"🔥 Training {method.upper()} on {exp_name}")
        print("==========================================")

        t0 = time.time()
        !ns-train {method} \
          --experiment-name {run_name} \
          --output-dir {out_base} \
          --max-num-iterations {FULL_TRAIN_ITERS} \
          --vis tensorboard \
          --pipeline.datamanager.images-on-gpu False \
          nerfstudio-data \
          --data {split_path} \
          --downscale-factor {DOWNSCALE_FACTOR}
        elapsed = time.time() - t0

        configs = sorted(exp_dir.glob("**/config.yml"), key=lambda p: p.stat().st_mtime)
        if configs:
            cfg_path = configs[-1]
            eval_out = cfg_path.parent / "test_metrics_masked.json"
            print(f"📊 Evaluating masked test metrics on held-out views: {cfg_path}...")
            !python /content/project/scripts/eval_masked_metrics.py \
              --config "{cfg_path}" \
              --output-json "{eval_out}" \
              --save-renders

            if eval_out.exists():
                data = json.loads(eval_out.read_text(encoding="utf-8"))
                m = data.get("metrics", {})
                res_row = {
                    "object_id": OBJECT_ID,
                    "experiment": exp_name,
                    "method": method,
                    "wall_clock_sec": round(elapsed, 1),
                    "fg_psnr": m.get("foreground_only_psnr_mean"),
                    "masked_psnr": m.get("masked_full_psnr_mean"),
                    "raw_psnr": m.get("unmasked_raw_psnr_mean"),
                    "ssim": m.get("ssim_mean"),
                    "lpips": m.get("lpips_mean"),
                    "render_fps": m.get("render_fps"),
                    "config_path": str(cfg_path),
                }
                results.append(res_row)
                print("✅ Result:", res_row)

                df_res = pd.DataFrame(results)
                res_csv.parent.mkdir(parents=True, exist_ok=True)
                df_res.to_csv(res_csv, index=False)
                shutil.copy2(res_csv, drive_res_dir / "results.csv")

            # Backup trained model config, metrics, renders, and latest checkpoint to Drive
            dst_model_backup = drive_models_dir / run_name
            dst_model_backup.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cfg_path, dst_model_backup / "config.yml")
            if eval_out.exists():
                shutil.copy2(eval_out, dst_model_backup / "test_metrics_masked.json")
            if (cfg_path.parent / "eval_masked_renders").exists():
                shutil.copytree(
                    cfg_path.parent / "eval_masked_renders",
                    dst_model_backup / "eval_masked_renders",
                    dirs_exist_ok=True,
                )
            ckpt_dir = cfg_path.parent / "nerfstudio_models"
            ckpts = sorted(ckpt_dir.glob("*.ckpt"), key=lambda p: p.stat().st_mtime) if ckpt_dir.exists() else []
            if ckpts:
                latest_ckpt = ckpts[-1]
                (dst_model_backup / "nerfstudio_models").mkdir(parents=True, exist_ok=True)
                shutil.copy2(latest_ckpt, dst_model_backup / "nerfstudio_models" / latest_ckpt.name)

    if results:
        display(pd.DataFrame(results))
"""

CELL_12_ARCHIVE = r"""
# @title 11. Archive Processed Reconstruction & Sync to Google Drive
# @markdown Bundles joint_sfm (COLMAP poses, images, masks, splits) and results into Google Drive.
import shutil
from pathlib import Path

output_sfm_dir = Path(f"/content/project/data/processed/{OBJECT_ID}/joint_sfm")

# 1. Write SHA-256 manifest of processed SfM
manifest_out = Path(f"/content/project/data/processed/{OBJECT_ID}/processed_sha256.csv")
!python /content/project/scripts/write_checksums.py \
  --root {output_sfm_dir} \
  --output {manifest_out}

# 2. Package joint_sfm into tar
processed_archive = Path(f"/content/processed_{OBJECT_ID}_joint_sfm.tar")
print(f"📦 Packaging processed SfM into {processed_archive}...")
!tar -cf {processed_archive} -C /content/project/data/processed/{OBJECT_ID} joint_sfm

# 3. Copy to Google Drive
dest_archive_dir = DRIVE / "99_archives"
dest_archive_dir.mkdir(parents=True, exist_ok=True)
dest_archive_path = dest_archive_dir / f"processed_{OBJECT_ID}_joint_sfm_v001.tar"

print(f"☁️ Syncing archive to Google Drive: {dest_archive_path}...")
shutil.copy2(processed_archive, dest_archive_path)

dest_doc_dir = DRIVE / "00_documentation" / "manifests"
dest_doc_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2(manifest_out, dest_doc_dir / f"processed_{OBJECT_ID}_sha256_v001.csv")

results_csv = Path(f"/content/project/data/processed/{OBJECT_ID}/results.csv")
if results_csv.exists():
    dest_res_dir = DRIVE / "07_final_results" / OBJECT_ID
    dest_res_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(results_csv, dest_res_dir / "results.csv")

print("🎉 Complete! All deliverables and checkpoints safely synced to Google Drive.")
"""

CELL_13_VERIFY_AND_RECOVERY = r"""
# @title 🔍 12. Verify Drive Backups & Re-Evaluate Any Unscored Local Models (Optional)
# @markdown Checks Google Drive backup status and evaluates/syncs any local checkpoints missing test_metrics_masked.json or Drive backups.
import json
import os
import shutil
from pathlib import Path
import pandas as pd

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
drive_root = Path(f"/content/drive/MyDrive/{DRIVE_PROJECT_FOLDER}")
print(f"🔍 Checking backup status in: {drive_root}\n")

# 1. Check COLMAP SfM backup status
sfm_backup = drive_root / "09_checkpoints" / f"{OBJECT_ID}_joint_sfm"
print("--- 1. COLMAP SfM Backup Status ---")
for f_name in ["transforms.json", "sparse_pc.ply", "colmap/database.db"]:
    p = sfm_backup / f_name
    size = f"{p.stat().st_size / (1024**2):.2f} MB" if p.exists() else "N/A"
    print(f"[{'✅' if p.exists() else '❌'}] {f_name} (Size: {size})")

processed_tar = drive_root / "99_archives" / f"processed_{OBJECT_ID}_joint_sfm_v001.tar"
if processed_tar.exists():
    print(f"[✅] Processed SfM Tar: {processed_tar.name} ({processed_tar.stat().st_size / (1024**3):.2f} GB)")
else:
    print("[❌] Processed SfM Tar Archive not found on Drive.")

# 2. Scan local trained models, evaluate any unscored runs, and sync missing backups
out_base = Path(f"/content/outputs/{OBJECT_ID}")
res_csv = Path(f"/content/project/data/processed/{OBJECT_ID}/results.csv")
drive_res_dir = drive_root / "07_final_results" / OBJECT_ID
drive_res_dir.mkdir(parents=True, exist_ok=True)
drive_models_dir = drive_root / "09_checkpoints" / f"{OBJECT_ID}_trained_models"
drive_models_dir.mkdir(parents=True, exist_ok=True)

results = []
run_dirs = sorted([d for d in out_base.iterdir() if d.is_dir()]) if out_base.exists() else []
print(f"\n--- 2. Local Trained Models ({len(run_dirs)} found) ---")

for exp_dir in run_dirs:
    configs = sorted(exp_dir.glob("**/config.yml"), key=lambda p: p.stat().st_mtime)
    if not configs:
        continue
    cfg_path = configs[-1]
    ckpt_dir = cfg_path.parent / "nerfstudio_models"
    ckpts = sorted(ckpt_dir.glob("*.ckpt"), key=lambda p: p.stat().st_mtime) if ckpt_dir.exists() else []
    if not ckpts:
        print(f"⚠️ No .ckpt found for {exp_dir.name}, skipping.")
        continue

    wall_sec = round(max(0.0, ckpts[-1].stat().st_mtime - cfg_path.stat().st_mtime), 1)
    folder_name = exp_dir.name
    if folder_name.endswith("_nerfacto"):
        exp_name, method = folder_name[:-len("_nerfacto")], "nerfacto"
    elif folder_name.endswith("_splatfacto"):
        exp_name, method = folder_name[:-len("_splatfacto")], "splatfacto"
    else:
        exp_name, method = folder_name, cfg_path.parent.parent.name

    eval_out = cfg_path.parent / "test_metrics_masked.json"
    if not eval_out.exists():
        print(f"📊 Evaluating unscored model {folder_name} ({cfg_path})...")
        !python /content/project/scripts/eval_masked_metrics.py \
          --config "{cfg_path}" \
          --output-json "{eval_out}" \
          --save-renders
    else:
        print(f"✅ Found existing metrics for {folder_name}")

    if eval_out.exists():
        data = json.loads(eval_out.read_text(encoding="utf-8"))
        m = data.get("metrics", {})
        results.append({
            "object_id": OBJECT_ID,
            "experiment": exp_name,
            "method": method,
            "wall_clock_sec": wall_sec,
            "fg_psnr": m.get("foreground_only_psnr_mean"),
            "masked_psnr": m.get("masked_full_psnr_mean"),
            "raw_psnr": m.get("unmasked_raw_psnr_mean"),
            "ssim": m.get("ssim_mean"),
            "lpips": m.get("lpips_mean"),
            "render_fps": m.get("render_fps"),
            "config_path": str(cfg_path),
        })

    dst_model_backup = drive_models_dir / folder_name
    dst_model_backup.mkdir(parents=True, exist_ok=True)
    if not (dst_model_backup / "config.yml").exists():
        shutil.copy2(cfg_path, dst_model_backup / "config.yml")
    if eval_out.exists() and not (dst_model_backup / "test_metrics_masked.json").exists():
        shutil.copy2(eval_out, dst_model_backup / "test_metrics_masked.json")
    if (cfg_path.parent / "eval_masked_renders").exists() and not (dst_model_backup / "eval_masked_renders").exists():
        shutil.copytree(cfg_path.parent / "eval_masked_renders", dst_model_backup / "eval_masked_renders", dirs_exist_ok=True)
    latest_ckpt = ckpts[-1]
    (dst_model_backup / "nerfstudio_models").mkdir(parents=True, exist_ok=True)
    dst_ckpt = dst_model_backup / "nerfstudio_models" / latest_ckpt.name
    if not dst_ckpt.exists():
        shutil.copy2(latest_ckpt, dst_ckpt)

if results:
    df_res = pd.DataFrame(results)
    res_csv.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(res_csv, index=False)
    shutil.copy2(res_csv, drive_res_dir / "results.csv")
    print(f"\n✅ Updated {drive_res_dir / 'results.csv'} ({len(results)} models).")
    display(df_res)
elif (drive_res_dir / "results.csv").exists():
    print("\n--- 3. Existing Google Drive Results ---")
    display(pd.read_csv(drive_res_dir / "results.csv"))
else:
    print("\n[ℹ️] No local checkpoints or Drive results.csv found yet for this object.")
"""

cells = [
    md_cell(CELL_0_MD),
    code_cell(CELL_1_CONFIG),
    code_cell(CELL_2_PREFLIGHT),
    code_cell(CELL_3_MOUNT),
    code_cell(CELL_4_TCNN),
    code_cell(CELL_5_SFM),
    code_cell(CELL_6_AUDIT),
    code_cell(CELL_7_MASKS),
    code_cell(CELL_8_SPLITS),
    code_cell(CELL_9_VALIDATE),
    code_cell(CELL_10_SMOKE),
    code_cell(CELL_11_MATRIX),
    code_cell(CELL_12_ARCHIVE),
    code_cell(CELL_13_VERIFY_AND_RECOVERY),
]

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": []},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

for out_name in ["notebooks/cv3d_colab_pipeline.ipynb", "colab_pipeline_runner.ipynb"]:
    output_path = Path(out_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated {output_path.resolve()}")
