"""
HDF5-based recording + extraction utilities for ZED2.

Record frames into a single `recording.h5`, then extract:
  - rgb/data/*.png
  - depth/data/*.png
  - mav0/cam0/data/*.png (left grayscale)
  - mav0/cam1/data/*.png (right grayscale)
  - timestamps.txt
  - rgb/data.csv, mav0/cam0/data.csv, mav0/cam1/data.csv

After successful extraction, the HDF5 file is deleted to free space.
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np

from .utils import P


@dataclass(frozen=True)
class StreamShapes:
    rgb_w: int
    rgb_h: int
    gray_w: int
    gray_h: int


class HDF5Writer:
    def __init__(self, output_dir: str, preset_config: dict, max_frames: int = 7200):
        import h5py

        self.output_dir = Path(output_dir)
        self.max_frames = int(max_frames)

        w = int(preset_config["width"])
        h = int(preset_config["height"])

        self.shapes = StreamShapes(
            rgb_w=w, rgb_h=h,
            gray_w=w, gray_h=h,
        )

        self.h5_path = self.output_dir / "recording.h5"
        self.h5file = h5py.File(self.h5_path, "w",
                                rdcc_nbytes=1024 * 1024 * 64,
                                rdcc_w0=1.0,
                                rdcc_nslots=997)

        init_size = 64
        self.datasets = {
            "rgb": self.h5file.create_dataset(
                "rgb",
                shape=(init_size, h, w, 3),
                maxshape=(None, h, w, 3),
                dtype="uint8",
                chunks=(1, h, w, 3),
            ),
            "depth": self.h5file.create_dataset(
                "depth",
                shape=(init_size, h, w),
                maxshape=(None, h, w),
                dtype="uint16",
                chunks=(1, h, w),
            ),
            "left_gray": self.h5file.create_dataset(
                "left_gray",
                shape=(init_size, h, w),
                maxshape=(None, h, w),
                dtype="uint8",
                chunks=(1, h, w),
            ),
            "right_gray": self.h5file.create_dataset(
                "right_gray",
                shape=(init_size, h, w),
                maxshape=(None, h, w),
                dtype="uint8",
                chunks=(1, h, w),
            ),
            "timestamps": self.h5file.create_dataset(
                "timestamps",
                shape=(init_size,),
                maxshape=(None,),
                dtype="int64",
                chunks=True,
            ),
        }

        self.h5file.attrs["width"] = w
        self.h5file.attrs["height"] = h
        self.h5file.attrs["fps"] = int(preset_config["fps"])
        self.h5file.attrs["depth_mode"] = preset_config.get("depth_mode", "ULTRA")
        self.h5file.attrs["creation_time"] = datetime.now().isoformat()

        self._frame_idx = 0
        self._submitted = 0
        self._queue = queue.Queue(maxsize=16)
        self._error = None
        self._closed = False
        self._thread = threading.Thread(target=self._writer_loop, daemon=True, name="hdf5-writer")
        self._thread.start()

    def _writer_loop(self):
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            try:
                rgb, depth, lg, rg, ts = item
                idx = self._frame_idx
                self._ensure_capacity(idx)
                self.datasets["rgb"][idx] = rgb
                self.datasets["depth"][idx] = depth
                self.datasets["left_gray"][idx] = lg
                self.datasets["right_gray"][idx] = rg
                self.datasets["timestamps"][idx] = ts
                self._frame_idx += 1
            except Exception as e:
                self._error = e
            finally:
                self._queue.task_done()

    def _ensure_capacity(self, idx: int):
        ds = self.datasets["rgb"]
        cap = ds.shape[0]
        if idx >= cap:
            new_cap = max(idx + 1, int(cap * 1.5))
            for name in self.datasets:
                d = self.datasets[name]
                d.resize((new_cap,) + d.shape[1:])

    def write_frame(self, rgb: np.ndarray, depth_mm: np.ndarray,
                    left_gray: np.ndarray, right_gray: np.ndarray,
                    timestamp_ns: int) -> bool:
        if self._submitted >= self.max_frames:
            return False
        if self._error:
            raise RuntimeError(f"HDF5 writer error: {self._error}")
        self._submitted += 1
        self._queue.put((
            rgb.copy(), depth_mm.copy(),
            left_gray.copy(), right_gray.copy(),
            int(timestamp_ns),
        ))
        return True

    def get_frame_count(self) -> int:
        return self._frame_idx

    def close(self) -> Optional[Path]:
        self._queue.join()
        self._queue.put(None)
        self._thread.join(timeout=10)
        self._closed = True

        actual_frames = int(self._frame_idx)
        if actual_frames == 0:
            self.h5file.close()
            if self.h5_path.exists():
                self.h5_path.unlink()
            return None

        for name in self.datasets:
            ds = self.datasets[name]
            ds.resize((actual_frames,) + ds.shape[1:])

        self.h5file.attrs["total_frames"] = actual_frames
        self.h5file.close()

        size_mb = self.h5_path.stat().st_size / 1024 / 1024
        P(f"\n  HDF5 saved: {actual_frames} frames, {size_mb:.1f} MB")
        P(f"     路径: {self.h5_path}")
        return self.h5_path


def _ensure_extract_dirs(output_base: Path) -> Dict[str, Path]:
    dirs = {
        "rgb": output_base / "rgb" / "data",
        "depth": output_base / "depth" / "data",
        "cam0": output_base / "mav0" / "cam0" / "data",
        "cam1": output_base / "mav0" / "cam1" / "data",
        "cam0_base": output_base / "mav0" / "cam0",
        "cam1_base": output_base / "mav0" / "cam1",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def _gen_csv(img_dir: Path, csv_path: Path) -> int:
    images = sorted(img_dir.glob("*.png"))
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("#timestamp [ns],filename\n")
        for img in images:
            f.write(f"{img.stem},{img.name}\n")
    return len(images)


def extract_frames_from_hdf5(
    h5_path: str | Path,
    output_base: str | Path,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Tuple[bool, int]:
    import h5py

    h5_path = Path(h5_path)
    output_base = Path(output_base)

    if not h5_path.exists():
        P(f"  [X] File not found: {h5_path}")
        return False, 0

    dirs = _ensure_extract_dirs(output_base)
    P(f"\n📂 开始提取全部帧: {h5_path.name}")

    try:
        with h5py.File(h5_path, "r") as f:
            timestamps = f["timestamps"][:]
            total_frames = int(len(timestamps))
            P(f"   总帧数: {total_frames}")

            ts_file = output_base / "timestamps.txt"
            with open(ts_file, "w", encoding="utf-8") as tf:
                for ts in timestamps:
                    tf.write(f"{int(ts)}\n")
            P("   OK timestamps.txt")

            P("\n[Extracting] RGB + Depth + LeftGray + RightGray...")
            for i in range(total_frames):
                ts = int(timestamps[i])
                ts_str = str(ts)

                cv2.imwrite(str(dirs["rgb"] / f"{ts_str}.png"), f["rgb"][i])
                cv2.imwrite(str(dirs["depth"] / f"{ts_str}.png"), f["depth"][i])
                cv2.imwrite(str(dirs["cam0"] / f"{ts_str}.png"), f["left_gray"][i])
                cv2.imwrite(str(dirs["cam1"] / f"{ts_str}.png"), f["right_gray"][i])

                if (i + 1) % 50 == 0 or i == total_frames - 1:
                    progress = (i + 1) / max(total_frames, 1) * 100.0
                    P(f"   进度: {i + 1}/{total_frames} ({progress:.1f}%)")
                    if progress_cb is not None:
                        try:
                            progress_cb(i + 1, total_frames)
                        except Exception:
                            pass

        P("\n[CSV] Generating index...")
        n_rgb = _gen_csv(dirs["rgb"], output_base / "rgb" / "data.csv")
        n_cam0 = _gen_csv(dirs["cam0"], dirs["cam0_base"] / "data.csv")
        n_cam1 = _gen_csv(dirs["cam1"], dirs["cam1_base"] / "data.csv")
        P(f"   OK rgb/data.csv   ({n_rgb} entries)")
        P(f"   OK cam0/data.csv  ({n_cam0} entries)")
        P(f"   OK cam1/data.csv  ({n_cam1} entries)")

        P(f"\n[Done] Extracted {total_frames} frames (RGB+Depth+LeftGray+RightGray)")
        return True, total_frames
    except Exception as e:
        P(f"  [X] Extract failed: {e}")
        import traceback
        traceback.print_exc()
        return False, 0


def extract_and_cleanup(
    h5_path: str | Path,
    output_base: str | Path,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> bool:
    h5_path = Path(h5_path)
    if not h5_path.exists():
        P(f"  [!] HDF5 not found, skip: {h5_path}")
        return False

    success, _ = extract_frames_from_hdf5(h5_path, output_base, progress_cb=progress_cb)
    if success:
        try:
            h5_size_mb = h5_path.stat().st_size / 1024 / 1024
            h5_path.unlink()
            P(f"  HDF5 deleted ({h5_size_mb:.1f} MB freed)")
            P(f"     帧数据已保存至: {output_base}")
        except Exception as e:
            P(f"  [!] HDF5 delete failed: {e}")
            P(f"     Please delete manually: {h5_path}")
    else:
        P(f"  [!] Extract failed, keep HDF5: {h5_path}")

    return success
