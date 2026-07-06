"""
荔枝计数系统 - ZED2 提取脚本 v2.0
从录制输出目录中提取 HDF5 帧数据及 SVO IMU 数据

Usage:
    python -m recorder_zed.extract <output_dir> [--delete-hdf5]
    python -m recorder_zed.extract --all [--base <base_dir>] [--delete-hdf5]
"""

import sys
import os
import argparse
import threading
from pathlib import Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def P(msg, end='\n'):
    print(msg, end=end, flush=True)


def extract_imu_from_svo(svo_path: Path, imu0_dir: Path):
    """从 SVO 文件回放提取完整 IMU 数据"""
    if not svo_path.exists():
        P(f"  [!] SVO not found: {svo_path}")
        return

    P("  Extract IMU from SVO (playback)...")
    try:
        import pyzed.sl as sl
        playback_init = sl.InitParameters()
        playback_init.set_from_svo_file(str(svo_path))
        playback_init.sensors_required = True
        playback_zed = sl.Camera()
        if playback_zed.open(playback_init) != sl.ERROR_CODE.SUCCESS:
            P("  [!] SVO playback open failed")
            return

        runtime = sl.RuntimeParameters()
        playback_imu = []
        while playback_zed.grab(runtime) == sl.ERROR_CODE.SUCCESS:
            sd = sl.SensorsData()
            playback_zed.get_sensors_data(sd, sl.TIME_REFERENCE.CURRENT)
            imu = sd.get_imu_data()
            ts = imu.timestamp.get_nanoseconds()
            acc = imu.get_linear_acceleration()
            ang = imu.get_angular_velocity()
            playback_imu.append((ts, ang[0], ang[1], ang[2], acc[0], acc[1], acc[2]))

        playback_zed.close()

        if playback_imu:
            csv_path = imu0_dir / 'data_svo.csv'
            with open(csv_path, 'w') as f:
                f.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],"
                        "w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],"
                        "a_RS_S_z [m s^-2]\n")
                for row in playback_imu:
                    f.write(f"{row[0]},{row[1]:.10f},{row[2]:.10f},{row[3]:.10f},"
                            f"{row[4]:.10f},{row[5]:.10f},{row[6]:.10f}\n")
            P(f"  OK IMU from SVO: {len(playback_imu)} entries -> {csv_path.name}")
        else:
            P("  [!] No IMU data from SVO")
    except Exception as e:
        P(f"  [!] SVO IMU extract failed: {e}")


def extract_output_dir(output_dir: str, delete_hdf5: bool = False, extract_svo: bool = True):
    """提取指定录制输出目录中的 HDF5 数据"""
    out = Path(output_dir)
    if not out.is_dir():
        P(f"  [X] Not a directory: {output_dir}")
        return False

    h5_path = out / "recording.h5"
    if not h5_path.exists():
        P(f"  [!] No recording.h5 found in {output_dir}")
        return False

    P(f"\n{'=' * 70}")
    P(f"  Extracting: {output_dir}")
    P(f"{'=' * 70}")

    try:
        from .hdf5 import extract_frames_from_hdf5
    except ImportError:
        from recorder_zed.hdf5 import extract_frames_from_hdf5

    success, total = extract_frames_from_hdf5(h5_path, output_dir)

    if success:
        if delete_hdf5:
            try:
                size_mb = h5_path.stat().st_size / 1024 / 1024
                h5_path.unlink()
                P(f"  HDF5 deleted ({size_mb:.1f} MB freed)")
            except Exception as e:
                P(f"  [!] HDF5 delete failed: {e}")
        else:
            P(f"  HDF5 kept: {h5_path.name}")

    if extract_svo:
        imu0_dir = out / "mav0" / "imu0"
        imu0_dir.mkdir(parents=True, exist_ok=True)
        svo_path = out / "recording.svo"
        extract_imu_from_svo(svo_path, imu0_dir)

    P(f"{'=' * 70}\n")
    return success


def main():
    parser = argparse.ArgumentParser(
        description="ZED2 录制提取工具 - 从录制目录提取 HDF5/SVO 数据")
    parser.add_argument("output_dir", nargs="?", default=None,
                        help="录制输出目录路径")
    parser.add_argument("--all", action="store_true",
                        help="处理 OUTPUT_BASE 下所有录制目录")
    parser.add_argument("--base", default=None,
                        help="--all 模式的基础目录（默认使用 CONFIG 中的 OUTPUT_BASE）")
    parser.add_argument("--delete-hdf5", action="store_true",
                        help="提取后删除 HDF5 文件")
    parser.add_argument("--no-svo", action="store_true",
                        help="跳过 SVO IMU 提取")

    args = parser.parse_args()

    if args.all:
        base_dir = args.base
        if base_dir is None:
            try:
                from .config import CONFIG
            except ImportError:
                from recorder_zed.config import CONFIG
            base_dir = CONFIG['OUTPUT_BASE']
        base = Path(base_dir)
        if not base.is_dir():
            P(f"[X] Base dir not found: {base}")
            sys.exit(1)

        dirs = sorted([d for d in base.iterdir() if d.is_dir()])
        if not dirs:
            P(f"[!] No subdirectories found in {base}")
            return

        P(f"\nFound {len(dirs)} recording(s) in {base}")
        for d in dirs:
            h5 = d / "recording.h5"
            if h5.exists():
                extract_output_dir(str(d), delete_hdf5=args.delete_hdf5,
                                   extract_svo=not args.no_svo)
    else:
        if args.output_dir is None:
            parser.print_help()
            sys.exit(1)
        extract_output_dir(args.output_dir, delete_hdf5=args.delete_hdf5,
                           extract_svo=not args.no_svo)


if __name__ == '__main__':
    main()
