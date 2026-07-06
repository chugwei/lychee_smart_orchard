from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .core import DEFAULT_COLORS, build_Twc, nearest_ts


@dataclass(frozen=True)
class ProjectionConfig:
    project_every_n: int = 30
    circle_radius_px: int = 15
    font_scale: float = 0.6
    margin_px: int = 20
    max_diff_ts: int = 50_000_000
    crop_size_px: int = 200
    grid_cols: int = 6


def project_sample_frames(
    *,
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
    out_dir: str,
    colors: Sequence[Tuple[int, int, int]] = DEFAULT_COLORS,
    cfg: ProjectionConfig = ProjectionConfig(),
    votes: Optional[Sequence[int]] = None,
) -> int:
    os.makedirs(out_dir, exist_ok=True)
    frame_indices = list(range(0, len(traj_ts), cfg.project_every_n))
    projected_count = 0

    for fi in frame_indices:
        ts = int(traj_ts[fi])
        rgb_t = nearest_ts(ts, rgb_ts, cfg.max_diff_ts)
        if rgb_t is None:
            continue

        rgb_path = rgb_map.get(rgb_t)
        if not rgb_path:
            continue

        img = cv2.imread(rgb_path)
        if img is None:
            continue

        h, w = img.shape[:2]
        Twc_ir = build_Twc(traj[ts]["t"], traj[ts]["q"])
        Tcw_ir = np.linalg.inv(Twc_ir)

        visible_count = 0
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
            if m <= u < w - m and m <= v < h - m:
                visible_count += 1
                color = colors[fruit_idx % len(colors)]
                cv2.circle(img, (u, v), cfg.circle_radius_px, color, 2)

                label = f"F{fruit_idx + 1}"
                if votes is not None and fruit_idx < len(votes):
                    label += f" v={votes[fruit_idx]}"
                cv2.putText(
                    img,
                    label,
                    (u + cfg.circle_radius_px + 2, v - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    cfg.font_scale,
                    color,
                    2,
                )

        if visible_count > 0:
            out_path = os.path.join(out_dir, f"frame_{fi:04d}.png")
            cv2.imwrite(out_path, img)
            projected_count += 1

    return projected_count


def generate_best_projections_and_grid(
    *,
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
    out_dir: str,
    colors: Sequence[Tuple[int, int, int]] = DEFAULT_COLORS,
    cfg: ProjectionConfig = ProjectionConfig(),
    votes: Optional[Sequence[int]] = None,
) -> int:
    os.makedirs(out_dir, exist_ok=True)
    cam_pos_list = np.array([traj[int(ts)]["t"] for ts in traj_ts], dtype=np.float64)
    summary_images = []

    for fruit_idx, Pw in enumerate(fruit_centers):
        dists = np.linalg.norm(cam_pos_list - Pw, axis=1)
        best_idx = int(np.argmin(dists))
        best_ts = int(traj_ts[best_idx])
        best_dist = float(dists[best_idx])

        rgb_t = nearest_ts(best_ts, rgb_ts, cfg.max_diff_ts)
        if rgb_t is None:
            continue

        rgb_path = rgb_map.get(rgb_t)
        if not rgb_path:
            continue

        img = cv2.imread(rgb_path)
        if img is None:
            continue

        h, w = img.shape[:2]
        Twc_ir = build_Twc(traj[best_ts]["t"], traj[best_ts]["q"])
        Tcw_ir = np.linalg.inv(Twc_ir)

        Pw_h = np.array([Pw[0], Pw[1], Pw[2], 1.0], dtype=np.float64)
        Pc_ir = Tcw_ir @ Pw_h
        Pc_rgb = T_ir_to_color @ Pc_ir
        if Pc_rgb[2] <= 0.1:
            continue

        u = int(fx * Pc_rgb[0] / Pc_rgb[2] + cx)
        v = int(fy * Pc_rgb[1] / Pc_rgb[2] + cy)
        if not (0 <= u < w and 0 <= v < h):
            continue

        color = colors[fruit_idx % len(colors)]
        cv2.circle(img, (u, v), 25, color, 3)
        cv2.circle(img, (u, v), 3, color, -1)
        cv2.putText(img, f"F{fruit_idx + 1}", (u + 30, v - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        info_parts = []
        if votes is not None and fruit_idx < len(votes):
            info_parts.append(f"v={votes[fruit_idx]}")
        info_parts.append(f"d={best_dist:.2f}m")
        info_parts.append(f"({Pw[0]:.2f},{Pw[1]:.2f},{Pw[2]:.2f})")
        cv2.putText(img, " ".join(info_parts), (u + 30, v + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        x1 = max(0, u - cfg.crop_size_px)
        y1 = max(0, v - cfg.crop_size_px)
        x2 = min(w, u + cfg.crop_size_px)
        y2 = min(h, v + cfg.crop_size_px)
        crop = img[y1:y2, x1:x2].copy()

        local_u = u - x1
        local_v = v - y1
        cv2.circle(crop, (local_u, local_v), 15, color, 3)
        cv2.circle(crop, (local_u, local_v), 3, color, -1)

        crop_path = os.path.join(out_dir, f"fruit_{fruit_idx + 1:02d}_crop.png")
        full_path = os.path.join(out_dir, f"fruit_{fruit_idx + 1:02d}_full.png")
        cv2.imwrite(crop_path, crop)
        cv2.imwrite(full_path, img)

        summary_images.append((fruit_idx + 1, crop, best_dist, votes[fruit_idx] if votes is not None and fruit_idx < len(votes) else None))

    if summary_images:
        crop_display = 200
        cols = cfg.grid_cols
        rows = (len(summary_images) + cols - 1) // cols
        grid = np.zeros((rows * crop_display, cols * crop_display, 3), dtype=np.uint8)

        for i, (fruit_id, crop, dist, vote) in enumerate(summary_images):
            row = i // cols
            col = i % cols
            resized = cv2.resize(crop, (crop_display, crop_display))
            color = colors[(fruit_id - 1) % len(colors)]
            cv2.putText(resized, f"F{fruit_id}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            info = f"{dist:.1f}m"
            if vote is not None:
                info += f" v={vote}"
            cv2.putText(resized, info, (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

            y0 = row * crop_display
            x0 = col * crop_display
            grid[y0 : y0 + crop_display, x0 : x0 + crop_display] = resized

        grid_path = os.path.join(out_dir, "summary_grid.png")
        cv2.imwrite(grid_path, grid)

    return len(summary_images)

