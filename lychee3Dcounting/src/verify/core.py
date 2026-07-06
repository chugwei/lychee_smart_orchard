import glob
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class CameraModel:
    fx: float
    fy: float
    cx: float
    cy: float
    T_ir_to_color: np.ndarray  # 4x4


def load_camera_model(scene_dir: str) -> CameraModel:
    cam_json = os.path.join(scene_dir, "camera_info.json")
    if os.path.exists(cam_json):
        with open(cam_json, encoding="utf-8") as f:
            cam = json.load(f)

        fx = float(cam["color"]["fx"])
        fy = float(cam["color"]["fy"])
        cx = float(cam["color"]["cx"])
        cy = float(cam["color"]["cy"])
        T_color_to_ir = np.array(cam.get("T_color_to_ir1", np.eye(4).tolist()), dtype=np.float64)
        T_ir_to_color = np.linalg.inv(T_color_to_ir)
        return CameraModel(fx=fx, fy=fy, cx=cx, cy=cy, T_ir_to_color=T_ir_to_color)

    # Fallback (matches existing scripts)
    return CameraModel(
        fx=960.0,
        fy=960.0,
        cx=640.0,
        cy=360.0,
        T_ir_to_color=np.eye(4, dtype=np.float64),
    )


def find_trajectory_file(scene_dir: str) -> Optional[str]:
    for cand in [
        os.path.join(scene_dir, "CameraTrajectory.txt"),
        *glob.glob(os.path.join(scene_dir, "f_litchi_*.txt")),
        *glob.glob(os.path.join(scene_dir, "f_*.txt")),
    ]:
        if os.path.exists(cand):
            return cand
    return None


def load_trajectory(path: str) -> Dict[int, Dict[str, np.ndarray]]:
    traj: Dict[int, Dict[str, np.ndarray]] = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 8:
                continue
            ts = int(float(parts[0]))
            t = np.array([float(x) for x in parts[1:4]], dtype=np.float64)
            q = np.array([float(x) for x in parts[4:8]], dtype=np.float64)
            traj[ts] = {"t": t, "q": q}
    return traj


def quat_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw],
            [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qx * qw],
            [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy],
        ],
        dtype=np.float64,
    )


def build_Twc(t: np.ndarray, q: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_to_rotmat(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    T[:3, 3] = t.astype(np.float64)
    return T


def load_image_map(folder: str) -> Tuple[Dict[int, str], np.ndarray]:
    mapping: Dict[int, str] = {}
    for fp in glob.glob(os.path.join(folder, "*.png")):
        try:
            mapping[int(Path(fp).stem)] = fp
        except Exception:
            pass
    arr = np.array(sorted(mapping.keys()), dtype=np.int64)
    return mapping, arr


def nearest_ts(query: int, ts_list: np.ndarray, max_diff: int = 50_000_000) -> Optional[int]:
    idx = int(np.searchsorted(ts_list, query))
    best: Optional[Tuple[int, int]] = None
    for i in (idx - 1, idx):
        if 0 <= i < len(ts_list):
            d = abs(int(ts_list[i]) - int(query))
            if d <= max_diff and (best is None or d < best[1]):
                best = (int(ts_list[i]), int(d))
    return best[0] if best else None


def load_votes_from_summary(summary_path: str, n_fruits: int) -> Optional[list]:
    if not os.path.exists(summary_path):
        return None
    votes = []
    with open(summary_path, encoding="utf-8") as f:
        for line in f:
            if "votes=" not in line:
                continue
            parts = line.strip().split("votes=")
            if len(parts) != 2:
                continue
            try:
                votes.append(int(parts[1].strip()))
            except Exception:
                pass
    return votes if len(votes) == n_fruits else None


DEFAULT_COLORS = [
    (0, 0, 255),
    (0, 200, 0),
    (255, 100, 0),
    (0, 200, 255),
    (200, 0, 200),
    (200, 200, 0),
    (0, 100, 255),
    (255, 0, 100),
    (100, 255, 0),
    (255, 200, 0),
    (0, 255, 200),
    (200, 100, 255),
    (255, 100, 100),
    (100, 255, 100),
    (100, 100, 255),
    (255, 255, 100),
]

