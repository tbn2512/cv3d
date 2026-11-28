"""Shared COLMAP binary I/O, pose conversion, Sim(3) alignment, and camera geometry utilities."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Dict, Iterable, Tuple

import numpy as np

# Exact COLMAP camera model registry (model_id -> (name, num_params))
CAMERA_MODELS: Dict[int, Tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


@dataclass
class Camera:
    camera_id: int
    model_id: int
    model_name: str
    width: int
    height: int
    params: np.ndarray


@dataclass
class ImageRecord:
    image_id: int
    qvec: np.ndarray
    tvec: np.ndarray
    camera_id: int
    name: str
    xys: np.ndarray
    point3D_ids: np.ndarray


@dataclass
class Point3D:
    point3D_id: int
    xyz: np.ndarray
    rgb: np.ndarray
    error: float
    image_ids: np.ndarray
    point2D_idxs: np.ndarray


def _read_next_bytes(fid, num_bytes: int, fmt: str) -> tuple:
    data = fid.read(num_bytes)
    if len(data) != num_bytes:
        raise EOFError(f"Expected {num_bytes} bytes, got {len(data)}")
    return struct.unpack("<" + fmt, data)


def read_cameras_bin(path: Path) -> Dict[int, Camera]:
    """Read COLMAP cameras.bin into a dict keyed by camera_id."""
    cameras: Dict[int, Camera] = {}
    with Path(path).open("rb") as fid:
        (num_cameras,) = _read_next_bytes(fid, 8, "Q")
        for _ in range(num_cameras):
            camera_id, model_id, width, height = _read_next_bytes(fid, 24, "iiQQ")
            if model_id not in CAMERA_MODELS:
                raise ValueError(f"Unsupported COLMAP camera model_id={model_id}")
            model_name, num_params = CAMERA_MODELS[model_id]
            params = np.array(
                _read_next_bytes(fid, 8 * num_params, "d" * num_params),
                dtype=np.float64,
            )
            cameras[camera_id] = Camera(
                camera_id=camera_id,
                model_id=model_id,
                model_name=model_name,
                width=width,
                height=height,
                params=params,
            )
    return cameras


def read_images_bin(path: Path) -> Dict[int, ImageRecord]:
    """Read COLMAP images.bin into a dict keyed by image_id."""
    images: Dict[int, ImageRecord] = {}
    with Path(path).open("rb") as fid:
        (num_reg_images,) = _read_next_bytes(fid, 8, "Q")
        for _ in range(num_reg_images):
            props = _read_next_bytes(fid, 64, "idddddddi")
            image_id = int(props[0])
            qvec = np.array(props[1:5], dtype=np.float64)
            tvec = np.array(props[5:8], dtype=np.float64)
            camera_id = int(props[8])
            name_bytes = bytearray()
            while True:
                ch = fid.read(1)
                if not ch:
                    raise EOFError("Unexpected EOF while reading image name")
                if ch == b"\x00":
                    break
                name_bytes.extend(ch)
            image_name = name_bytes.decode("utf-8")
            (num_points2d,) = _read_next_bytes(fid, 8, "Q")
            if num_points2d > 0:
                raw = _read_next_bytes(fid, 24 * num_points2d, "ddq" * num_points2d)
                xys = np.column_stack([raw[0::3], raw[1::3]]).astype(np.float64)
                point3d_ids = np.array(raw[2::3], dtype=np.int64)
            else:
                xys = np.zeros((0, 2), dtype=np.float64)
                point3d_ids = np.zeros((0,), dtype=np.int64)
            images[image_id] = ImageRecord(
                image_id=image_id,
                qvec=qvec,
                tvec=tvec,
                camera_id=camera_id,
                name=image_name,
                xys=xys,
                point3D_ids=point3d_ids,
            )
    return images


def write_images_bin(images: Dict[int, ImageRecord], path: Path) -> None:
    """Write ImageRecord dictionary back to COLMAP images.bin format."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fid:
        fid.write(struct.pack("<Q", len(images)))
        for img_id in sorted(images.keys()):
            img = images[img_id]
            fid.write(
                struct.pack(
                    "<idddddddi",
                    int(img.image_id),
                    float(img.qvec[0]),
                    float(img.qvec[1]),
                    float(img.qvec[2]),
                    float(img.qvec[3]),
                    float(img.tvec[0]),
                    float(img.tvec[1]),
                    float(img.tvec[2]),
                    int(img.camera_id),
                )
            )
            fid.write(img.name.encode("utf-8") + b"\x00")
            num_pts = len(img.point3D_ids)
            fid.write(struct.pack("<Q", num_pts))
            for k in range(num_pts):
                fid.write(
                    struct.pack(
                        "<ddq",
                        float(img.xys[k, 0]),
                        float(img.xys[k, 1]),
                        int(img.point3D_ids[k]),
                    )
                )


def read_points3d_bin(path: Path) -> Dict[int, Point3D]:
    """Read COLMAP points3D.bin into a dict keyed by point3D_id."""
    points3d: Dict[int, Point3D] = {}
    with Path(path).open("rb") as fid:
        (num_points,) = _read_next_bytes(fid, 8, "Q")
        for _ in range(num_points):
            props = _read_next_bytes(fid, 43, "QdddBBBd")
            pt_id = int(props[0])
            xyz = np.array(props[1:4], dtype=np.float64)
            rgb = np.array(props[4:7], dtype=np.uint8)
            error = float(props[7])
            (track_len,) = _read_next_bytes(fid, 8, "Q")
            if track_len > 0:
                track = _read_next_bytes(fid, 8 * track_len, "ii" * track_len)
                image_ids = np.array(track[0::2], dtype=np.int32)
                point2d_idxs = np.array(track[1::2], dtype=np.int32)
            else:
                image_ids = np.zeros((0,), dtype=np.int32)
                point2d_idxs = np.zeros((0,), dtype=np.int32)
            points3d[pt_id] = Point3D(
                point3D_id=pt_id,
                xyz=xyz,
                rgb=rgb,
                error=error,
                image_ids=image_ids,
                point2D_idxs=point2d_idxs,
            )
    return points3d


def write_points3d_ply(points3d: Dict[int, Point3D] | Iterable[Point3D], path: Path) -> None:
    """Export COLMAP 3D points to standard ASCII PLY (compatible with Nerfstudio sparse_pc.ply)."""
    pts = list(points3d.values()) if isinstance(points3d, dict) else list(points3d)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "\n".join(
        [
            "ply",
            "format ascii 1.0",
            f"element vertex {len(pts)}",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "end_header",
            "",
        ]
    )
    with path.open("w", encoding="utf-8") as fid:
        fid.write(header)
        for pt in pts:
            fid.write(
                f"{pt.xyz[0]:.6f} {pt.xyz[1]:.6f} {pt.xyz[2]:.6f} "
                f"{int(pt.rgb[0])} {int(pt.rgb[1])} {int(pt.rgb[2])}\n"
            )


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    """Convert COLMAP Hamilton quaternion [qw, qx, qy, qz] to 3x3 world-to-camera rotation."""
    qw, qx, qy, qz = [float(x) for x in qvec]
    return np.array(
        [
            [
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy - qw * qz),
                2.0 * (qx * qz + qw * qy),
            ],
            [
                2.0 * (qx * qy + qw * qz),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz - qw * qx),
            ],
            [
                2.0 * (qx * qz - qw * qy),
                2.0 * (qy * qz + qw * qx),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ],
        ],
        dtype=np.float64,
    )


def rotmat2qvec(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to COLMAP Hamilton quaternion [qw, qx, qy, qz]."""
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = np.array(
        [
            [Rxx - Ryy - Rzz, 0, 0, 0],
            [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
            [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
            [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz],
        ],
        dtype=np.float64,
    ) / 3.0
    eigvals, eigvecs = np.linalg.eigh(K)
    q = eigvecs[[3, 0, 1, 2], int(np.argmax(eigvals))]
    if q[0] < 0:
        q = -q
    return q / np.linalg.norm(q)


def camera_center(img: ImageRecord) -> np.ndarray:
    """Compute world camera center C = -R^T t from COLMAP w2c extrinsics."""
    R = qvec2rotmat(img.qvec)
    return -R.T @ img.tvec


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute Sim(3) transform (scale, R, t) minimizing ||dst - (scale * R @ src + t)||_2."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or len(src) < 3:
        raise ValueError(f"Expected matching (N>=3, 3) arrays, got {src.shape} vs {dst.shape}")

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    var_src = float(np.mean(np.sum(src_c * src_c, axis=1)))
    if var_src <= 1e-12:
        raise ValueError("Degenerate source point cloud with zero variance")

    cov = (dst_c.T @ src_c) / float(len(src))
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    scale = float(np.trace(np.diag(D) @ S) / var_src)
    t = mu_dst - scale * (R @ mu_src)
    return scale, R, t


def pose_alignment_metrics(
    src_R_w2c: np.ndarray,
    src_C: np.ndarray,
    dst_R_w2c: np.ndarray,
    dst_C: np.ndarray,
) -> Dict[str, float]:
    """Align src camera centers onto dst via Umeyama Sim(3) and report pose error metrics."""
    scale, R_align, t_align = umeyama_sim3(src_C, dst_C)
    aligned_C = scale * (src_C @ R_align.T) + t_align
    trans_err = np.linalg.norm(aligned_C - dst_C, axis=1)
    dst_radius = float(np.median(np.linalg.norm(dst_C - dst_C.mean(axis=0), axis=1)))
    norm_factor = max(dst_radius, 1e-8)

    rot_errs_deg = []
    for R_s, R_d in zip(src_R_w2c, dst_R_w2c):
        # c2w_aligned = R_align @ c2w_s; w2c_aligned = R_s @ R_align.T
        R_rel = (R_s @ R_align.T) @ R_d.T
        cos_theta = np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0)
        rot_errs_deg.append(float(np.degrees(np.arccos(cos_theta))))

    return {
        "sim3_scale": scale,
        "trans_rmse": float(np.sqrt(np.mean(trans_err ** 2))),
        "trans_rmse_norm_radius": float(np.sqrt(np.mean(trans_err ** 2)) / norm_factor),
        "trans_median_norm_radius": float(np.median(trans_err) / norm_factor),
        "rot_err_mean_deg": float(np.mean(rot_errs_deg)),
        "rot_err_median_deg": float(np.median(rot_errs_deg)),
        "rot_err_max_deg": float(np.max(rot_errs_deg)),
    }


def infer_condition(filename: str) -> str:
    """Map an image path/filename to its canonical capture condition."""
    stem = Path(filename).name.lower()
    for pfx, cond in (
        ("blur_moderate_", "blur_moderate"),
        ("blur_heavy_", "blur_heavy"),
        ("blur_1_50_", "blur_moderate"),
        ("blur_1_25_", "blur_heavy"),
        ("orbit_", "orbit"),
        ("spiral_", "spiral"),
        ("holdout_", "holdout"),
    ):
        if stem.startswith(pfx):
            return cond
    return "other"


def estimate_object_center(centers: np.ndarray, view_dirs: np.ndarray) -> np.ndarray:
    """Estimate 3D object center as least-squares closest intersection of camera optical rays."""
    centers = np.asarray(centers, dtype=np.float64)
    view_dirs = np.asarray(view_dirs, dtype=np.float64)
    norms = np.linalg.norm(view_dirs, axis=1, keepdims=True)
    v = view_dirs / np.clip(norms, 1e-12, None)

    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros((3,), dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)
    for c, d in zip(centers, v):
        P = I3 - np.outer(d, d)
        A += P
        b += P @ c
    try:
        return np.linalg.solve(A + 1e-8 * I3, b)
    except np.linalg.LinAlgError:
        return centers.mean(axis=0)


def cameras_to_spherical(
    centers: np.ndarray,
    obj_center: np.ndarray,
    up_hint: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project camera centers into object-centric (azimuth_deg, elevation_deg, radius).

    Fits the capture plane normal via PCA of camera centers, oriented consistently with
    `up_hint` (or positive mean elevation above the centroid).
    """
    centers = np.asarray(centers, dtype=np.float64)
    rel = centers - np.asarray(obj_center, dtype=np.float64)
    centered_pts = centers - centers.mean(axis=0)
    _, _, vt = np.linalg.svd(centered_pts, full_matrices=False)
    z_axis = vt[-1]
    if up_hint is not None:
        if float(np.dot(z_axis, up_hint)) < 0:
            z_axis = -z_axis
    elif float(np.mean(rel @ z_axis)) < 0:
        z_axis = -z_axis
    z_axis /= np.linalg.norm(z_axis)

    x_axis = vt[0] - float(np.dot(vt[0], z_axis)) * z_axis
    if np.linalg.norm(x_axis) < 1e-8:
        cand = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x_axis = cand - float(np.dot(cand, z_axis)) * z_axis
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)

    px = rel @ x_axis
    py = rel @ y_axis
    pz = rel @ z_axis
    radius = np.linalg.norm(rel, axis=1)
    az_deg = np.degrees(np.arctan2(py, px)) % 360.0
    el_deg = np.degrees(np.arcsin(np.clip(pz / np.clip(radius, 1e-12, None), -1.0, 1.0)))
    return az_deg, el_deg, radius
