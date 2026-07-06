from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoStyle:
    fruit_diameter_m: float = 0.035
    circle_radius_dynamic: bool = True
    circle_radius_fixed_px: int = 15
    line_thickness: int = 2
    font_scale: float = 0.55
    font_thickness: int = 2
    info_bar_height_px: int = 32


def _dynamic_radius_px(fx: float, fruit_diameter_m: float, depth_m: float) -> int:
    if depth_m <= 0:
        return 15
    radius = int(fx * fruit_diameter_m / (2.0 * depth_m))
    return max(6, min(radius, 35))


def draw_fruit_marker(
    img: np.ndarray,
    u: int,
    v: int,
    fruit_idx: int,
    color: Tuple[int, int, int],
    depth_m: float,
    fx: float,
    votes: Optional[Sequence[int]] = None,
    style: VideoStyle = VideoStyle(),
) -> None:
    h, w = img.shape[:2]

    if style.circle_radius_dynamic:
        radius = _dynamic_radius_px(fx, style.fruit_diameter_m, depth_m)
    else:
        radius = style.circle_radius_fixed_px

    cv2.circle(img, (u, v), radius, color, style.line_thickness)
    cv2.circle(img, (u, v), 2, color, -1)

    label = f"F{fruit_idx + 1}"
    if votes is not None and fruit_idx < len(votes):
        label += f"({votes[fruit_idx]})"

    text_x = u + radius + 4
    text_y = v - 4
    if text_x + 80 > w:
        text_x = u - radius - 80
    if text_y - 10 < 0:
        text_y = v + radius + 18
    if text_y > h - 5:
        text_y = v - radius - 8

    cv2.putText(
        img,
        label,
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        style.font_scale,
        color,
        style.font_thickness,
    )


def draw_info_bar(
    img: np.ndarray,
    frame_idx: int,
    total_frames: int,
    n_fruits: int,
    visible_count: int,
    cam_pos: Optional[np.ndarray] = None,
    suffix: Optional[str] = None,
    style: VideoStyle = VideoStyle(),
) -> None:
    h, w = img.shape[:2]
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, style.info_bar_height_px), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)

    text = f"Frame {frame_idx + 1}/{total_frames}  |  Fruits: {n_fruits}  Visible: {visible_count}"
    if suffix:
        text += f"  |  {suffix}"
    if cam_pos is not None:
        text += f"  |  Cam: ({cam_pos[0]:.2f},{cam_pos[1]:.2f},{cam_pos[2]:.2f})"

    cv2.putText(img, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def draw_legend(
    img: np.ndarray,
    n_fruits: int,
    votes: Optional[Sequence[int]],
    colors: Sequence[Tuple[int, int, int]],
) -> None:
    h, w = img.shape[:2]
    line_h = 18
    legend_w = 120
    max_lines = (h - 80) // line_h
    show_n = min(n_fruits, max_lines)
    legend_h = show_n * line_h + 30

    x0 = w - legend_w - 5
    y0 = 40

    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + legend_w, y0 + legend_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, img, 0.5, 0, img)

    cv2.putText(img, f"Total: {n_fruits}", (x0 + 5, y0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    for i in range(show_n):
        color = colors[i % len(colors)]
        y = y0 + 28 + i * line_h
        cv2.circle(img, (x0 + 10, y - 4), 5, color, -1)

        text = f"F{i + 1}"
        if votes and i < len(votes):
            text += f" v={votes[i]}"
        cv2.putText(img, text, (x0 + 20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

    if show_n < n_fruits:
        cv2.putText(
            img,
            f"... +{n_fruits - show_n} more",
            (x0 + 5, y0 + 28 + show_n * line_h + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (200, 200, 200),
            1,
        )

