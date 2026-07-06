"""
修复视频帧率 - 根据实际时间戳重新编码视频
"""

import cv2
import numpy as np
from pathlib import Path
import time


def fix_video_framerate(video_path, timestamps_path, output_path=None):
    with open(timestamps_path, 'r') as f:
        timestamps = [int(line.strip()) for line in f if line.strip()]

    if len(timestamps) < 2:
        print("  [WARN] Not enough frames")
        return

    total_duration = (timestamps[-1] - timestamps[0]) / 1e9
    actual_fps = (len(timestamps) - 1) / total_duration

    print(f"  Frames: {len(timestamps)}, Duration: {total_duration:.1f}s, Actual FPS: {actual_fps:.1f}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("  [WARN] Cannot open video")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if output_path is None:
        output_path = str(video_path).replace('.mp4', '_fixed.mp4')

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, actual_fps, (width, height))

    frame_idx = 0
    last_write_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx > 0 and frame_idx < len(timestamps):
            frame_ts_ns = timestamps[frame_idx]
            prev_ts_ns = timestamps[frame_idx - 1]
            expected_interval = (frame_ts_ns - prev_ts_ns) / 1e9

            elapsed = time.time() - last_write_time
            if elapsed < expected_interval:
                time.sleep(expected_interval - elapsed)
            last_write_time = time.time()

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()

    print(f"  [OK] Saved: {output_path}")


if __name__ == '__main__':
    base = Path('F:/Myprojects/Litchi/recordings')

    for folder in ['litchi_A_015', 'litchi_A_016']:
        video_path = base / folder / 'rgb' / 'rgb_video.mp4'
        ts_path = base / folder / 'timestamps.txt'

        if video_path.exists() and ts_path.exists():
            print(f"\n处理: {folder}")
            fix_video_framerate(video_path, ts_path)