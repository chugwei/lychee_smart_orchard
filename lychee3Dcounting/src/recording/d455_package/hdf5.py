"""
HDF5-based recording + extraction utilities (v4.2).

Record frames into a single `recording.h5`, then optionally extract:
  - rgb/data/*.png
  - depth/data/*.png
  - mav0/cam0/data/*.png (ir1)
  - mav0/cam1/data/*.png (ir2)
  - timestamps.txt
  - rgb/data.csv, mav0/cam0/data.csv, mav0/cam1/data.csv

Use `python run.py extract <h5_path>` for standalone extraction.
The HDF5 file is kept by default (use `extract_and_cleanup` to delete).
"""

from __future__ import annotations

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
    ir_w: int
    ir_h: int


class HDF5Writer:
    def __init__(self, output_dir: str, preset_config: dict, max_frames: int = 7200):
        import h5py

        self.output_dir = Path(output_dir)
        self.max_frames = int(max_frames)

        rgb_cfg = preset_config["rgb"]
        ir_cfg = preset_config["ir"]

        self.shapes = StreamShapes(
            rgb_w=int(rgb_cfg["width"]),
            rgb_h=int(rgb_cfg["height"]),
            ir_w=int(ir_cfg["width"]),
            ir_h=int(ir_cfg["height"]),
        )

        self.h5_path = self.output_dir / "recording.h5"
        self.h5file = h5py.File(self.h5_path, "w")

        self.datasets = {
            "rgb": self.h5file.create_dataset(
                "rgb",
                shape=(self.max_frames, self.shapes.rgb_h, self.shapes.rgb_w, 3),
                dtype="uint8",
                chunks=(1, self.shapes.rgb_h, self.shapes.rgb_w, 3),
                compression="lzf",
            ),
            "depth": self.h5file.create_dataset(
                "depth",
                shape=(self.max_frames, self.shapes.rgb_h, self.shapes.rgb_w),
                dtype="uint16",
                chunks=(1, self.shapes.rgb_h, self.shapes.rgb_w),
                compression="lzf",
            ),
            "ir1": self.h5file.create_dataset(
                "ir1",
                shape=(self.max_frames, self.shapes.ir_h, self.shapes.ir_w),
                dtype="uint8",
                chunks=(1, self.shapes.ir_h, self.shapes.ir_w),
                compression="lzf",
            ),
            "ir2": self.h5file.create_dataset(
                "ir2",
                shape=(self.max_frames, self.shapes.ir_h, self.shapes.ir_w),
                dtype="uint8",
                chunks=(1, self.shapes.ir_h, self.shapes.ir_w),
                compression="lzf",
            ),
            "timestamps": self.h5file.create_dataset(
                "timestamps",
                shape=(self.max_frames,),
                dtype="int64",
                chunks=True,
                maxshape=(None,),
            ),
        }

        self.h5file.attrs["rgb_width"] = self.shapes.rgb_w
        self.h5file.attrs["rgb_height"] = self.shapes.rgb_h
        self.h5file.attrs["rgb_fps"] = int(rgb_cfg["fps"])
        self.h5file.attrs["ir_width"] = self.shapes.ir_w
        self.h5file.attrs["ir_height"] = self.shapes.ir_h
        self.h5file.attrs["ir_fps"] = int(ir_cfg["fps"])
        self.h5file.attrs["creation_time"] = datetime.now().isoformat()

        self.frame_idx = 0
        self.lock = threading.Lock()

    def write_frame(self, rgb: np.ndarray, depth: np.ndarray, ir1: np.ndarray, ir2: np.ndarray, timestamp_ns: int) -> bool:
        with self.lock:
            if self.frame_idx >= self.max_frames:
                return False
            idx = self.frame_idx
            self.datasets["rgb"][idx] = rgb
            self.datasets["depth"][idx] = depth
            self.datasets["ir1"][idx] = ir1
            self.datasets["ir2"][idx] = ir2
            self.datasets["timestamps"][idx] = int(timestamp_ns)
            self.frame_idx += 1
            return True

    def get_frame_count(self) -> int:
        with self.lock:
            return int(self.frame_idx)

    def close(self) -> Path | None:
        actual_frames = int(self.frame_idx)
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
        P(f"\n  ✅ HDF5 已保存: {actual_frames} 帧, {size_mb:.1f} MB")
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
        P(f"  ❌ 文件不存在: {h5_path}")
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
            P("   ✅ timestamps.txt")

            P("\n🔄 提取中 (RGB + Depth + IR1 + IR2)...")
            for i in range(total_frames):
                ts = int(timestamps[i])
                ts_str = str(ts)

                cv2.imwrite(str(dirs["rgb"] / f"{ts_str}.png"), f["rgb"][i])
                cv2.imwrite(str(dirs["depth"] / f"{ts_str}.png"), f["depth"][i])
                cv2.imwrite(str(dirs["cam0"] / f"{ts_str}.png"), f["ir1"][i])
                cv2.imwrite(str(dirs["cam1"] / f"{ts_str}.png"), f["ir2"][i])

                if (i + 1) % 50 == 0 or i == total_frames - 1:
                    progress = (i + 1) / max(total_frames, 1) * 100.0
                    P(f"   进度: {i + 1}/{total_frames} ({progress:.1f}%)")
                    if progress_cb is not None:
                        try:
                            progress_cb(i + 1, total_frames)
                        except Exception:
                            pass

        P("\n📝 生成 CSV 索引...")
        n_rgb = _gen_csv(dirs["rgb"], output_base / "rgb" / "data.csv")
        n_cam0 = _gen_csv(dirs["cam0"], dirs["cam0_base"] / "data.csv")
        n_cam1 = _gen_csv(dirs["cam1"], dirs["cam1_base"] / "data.csv")
        P(f"   ✅ rgb/data.csv   ({n_rgb} 条)")
        P(f"   ✅ cam0/data.csv  ({n_cam0} 条)")
        P(f"   ✅ cam1/data.csv  ({n_cam1} 条)")

        P(f"\n✅ 提取完成！共 {total_frames} 帧 (RGB+Depth+IR1+IR2)")
        return True, total_frames
    except Exception as e:
        P(f"  ❌ 提取失败: {e}")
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
        P(f"  ⚠️ HDF5 文件不存在，跳过提取: {h5_path}")
        return False

    success, _ = extract_frames_from_hdf5(h5_path, output_base, progress_cb=progress_cb)
    if success:
        try:
            h5_size_mb = h5_path.stat().st_size / 1024 / 1024
            h5_path.unlink()
            P(f"  🗑️ HDF5 已删除 ({h5_size_mb:.1f} MB 已释放)")
            P(f"     帧数据已保存至: {output_base}")
        except Exception as e:
            P(f"  ⚠️ HDF5 删除失败: {e}")
            P(f"     请手动删除: {h5_path}")
    else:
        P(f"  ⚠️ 提取失败，保留 HDF5 文件: {h5_path}")

    return success


def main():
    """CLI entry point for standalone extraction."""
    import argparse
    parser = argparse.ArgumentParser(description="从 HDF5 文件中提取帧")
    parser.add_argument("h5_path", help="recording.h5 文件路径")
    parser.add_argument("--output", "-o", default=None,
                        help="输出目录（默认与 HDF5 同目录）")
    args = parser.parse_args()

    h5_path = Path(args.h5_path)
    if not h5_path.exists():
        P(f"  ❌ 文件不存在: {h5_path}")
        return 1

    output_base = Path(args.output) if args.output else h5_path.parent

    success, total = extract_frames_from_hdf5(h5_path, output_base)
    if success:
        P(f"\n✅ 提取完成！共 {total} 帧")
        P(f"   输出: {output_base}")
        return 0
    else:
        P(f"\n❌ 提取失败")
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())

