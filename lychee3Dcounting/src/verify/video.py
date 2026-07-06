from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from .core import DEFAULT_COLORS, build_Twc, nearest_ts
from .render import VideoStyle, draw_fruit_marker, draw_info_bar, draw_legend


@dataclass(frozen=True)
class VideoConfig:
    fps: int = 15
    codec: str = "mp4v"
    ext: str = ".mp4"
    max_diff_ts: int = 50_000_000
    margin_px: int = 5


def generate_verify_video(
    *,
    scene_dir: str,
    results_dir: str,
    out_dir: str,
    video_basename: str,
    fruit_centers: np.ndarray,
    traj: dict,
    traj_ts: np.ndarray,
    rgb_map: dict,
    rgb_ts: np.ndarray,
    T_ir_to_color: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    votes: Optional[Sequence[int]] = None,
    colors: Sequence[Tuple[int, int, int]] = DEFAULT_COLORS,
    style: VideoStyle = VideoStyle(),
    cfg: VideoConfig = VideoConfig(),
    info_suffix: Optional[str] = None,
) -> str:
    os.makedirs(out_dir, exist_ok=True)

    first_rgb_t = nearest_ts(int(traj_ts[0]), rgb_ts, cfg.max_diff_ts)
    if first_rgb_t is None:
        raise RuntimeError("Cannot find first RGB frame for video size.")
    first_img = cv2.imread(rgb_map[first_rgb_t])
    if first_img is None:
        raise RuntimeError("Cannot read first RGB image.")

    img_h, img_w = first_img.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*cfg.codec)
    video_path = os.path.join(out_dir, f"{video_basename}{cfg.ext}")
    writer = cv2.VideoWriter(video_path, fourcc, cfg.fps, (img_w, img_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create video: {video_path}")

    Twc_cache = {int(ts): build_Twc(traj[int(ts)]["t"], traj[int(ts)]["q"]) for ts in traj_ts}
    n_fruits = len(fruit_centers)

    written = 0
    skipped = 0
    total_visible = 0

    for fi, ts0 in enumerate(traj_ts):
        ts = int(ts0)
        rgb_t = nearest_ts(ts, rgb_ts, cfg.max_diff_ts)
        if rgb_t is None:
            skipped += 1
            continue

        rgb_path = rgb_map.get(rgb_t)
        if not rgb_path:
            skipped += 1
            continue

        img = cv2.imread(rgb_path)
        if img is None:
            skipped += 1
            continue

        Tcw_ir = np.linalg.inv(Twc_cache[ts])
        cam_pos = traj[ts]["t"]

        visible = 0
        for fruit_idx, Pw in enumerate(fruit_centers):
            Pw_h = np.array([Pw[0], Pw[1], Pw[2], 1.0], dtype=np.float64)
            Pc_ir = Tcw_ir @ Pw_h
            if Pc_ir[2] <= 0.1:
                continue

            Pc_rgb = T_ir_to_color @ Pc_ir
            if Pc_rgb[2] <= 0.1:
                continue

            u = int(fx * Pc_rgb[0] / Pc_rgb[2] + cx)
            v = int(fy * Pc_rgb[1] / Pc_rgb[2] + cy)

            m = cfg.margin_px
            if m <= u < img_w - m and m <= v < img_h - m:
                visible += 1
                color = colors[fruit_idx % len(colors)]
                draw_fruit_marker(img, u, v, fruit_idx, color, float(Pc_rgb[2]), fx, votes, style)

        draw_info_bar(img, fi, len(traj_ts), n_fruits, visible, cam_pos=cam_pos, suffix=info_suffix, style=style)
        draw_legend(img, n_fruits, votes, colors)

        writer.write(img)
        written += 1
        total_visible += visible

    writer.release()
    return video_path

