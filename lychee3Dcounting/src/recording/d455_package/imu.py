"""
荔枝计数系统 - IMU 采集与处理模块
"""

import pyrealsense2 as rs
import numpy as np
import threading


def P(msg, end='\n'):
    print(msg, end=end, flush=True)


class IMUCollector:
    def __init__(self):
        self.gyro_data      = []
        self.accel_data     = []
        self.lock           = threading.Lock()
        self.recording      = False
        self.first_gyro_ts  = None
        self.first_accel_ts = None
        self._gyro_count    = 0
        self._accel_count   = 0

    def _imu_callback(self, frame):
        try:
            profile = frame.get_profile()
            ts_ns   = int(frame.get_timestamp() * 1e6)
            motion  = frame.as_motion_frame()
            d       = motion.get_motion_data()

            if profile.stream_type() == rs.stream.gyro:
                if self.first_gyro_ts is None:
                    self.first_gyro_ts = ts_ns
                if self.recording:
                    with self.lock:
                        self.gyro_data.append((ts_ns, d.x, d.y, d.z))
                        self._gyro_count += 1

            elif profile.stream_type() == rs.stream.accel:
                if self.first_accel_ts is None:
                    self.first_accel_ts = ts_ns
                if self.recording:
                    with self.lock:
                        self.accel_data.append((ts_ns, d.x, d.y, d.z))
                        self._accel_count += 1
        except:
            pass

    def start_recording(self):
        with self.lock:
            self.gyro_data.clear()
            self.accel_data.clear()
            self._gyro_count  = 0
            self._accel_count = 0
            self.recording    = True

    def stop_recording(self):
        with self.lock:
            self.recording = False

    def get_counts(self):
        with self.lock:
            return self._gyro_count, self._accel_count

    def get_data_copy(self):
        with self.lock:
            return list(self.gyro_data), list(self.accel_data)


def align_and_save_imu(gyro_list, accel_list, output_path):
    P(f"  对齐 IMU: gyro={len(gyro_list)} accel={len(accel_list)}")
    if not gyro_list or not accel_list:
        P("  ⚠️ IMU 数据为空")
        return 0

    gyro_list.sort(key=lambda x: x[0])
    accel_list.sort(key=lambda x: x[0])
    gyro_ts = np.array([g[0] for g in gyro_list], dtype=np.int64)
    saved   = 0

    with open(output_path, 'w') as f:
        f.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],"
                "w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],"
                "a_RS_S_z [m s^-2]\n")
        for a_ts, ax, ay, az in accel_list:
            idx = np.searchsorted(gyro_ts, a_ts)
            best_idx, best_diff = None, float('inf')
            for c in [idx - 1, idx]:
                if 0 <= c < len(gyro_ts):
                    diff = abs(int(gyro_ts[c]) - int(a_ts))
                    if diff < best_diff:
                        best_diff, best_idx = diff, c
            if best_idx is not None and best_diff < 10_000_000:
                _, gx, gy, gz = gyro_list[best_idx]
                f.write(f"{a_ts},{gx:.10f},{gy:.10f},{gz:.10f},"
                        f"{ax:.10f},{ay:.10f},{az:.10f}\n")
                saved += 1

    P(f"  ✅ 已保存 {saved} 条 IMU")
    return saved


def finish_recording(dirs, imu_collector):
    gyro_list, accel_list = imu_collector.get_data_copy()
    saved = align_and_save_imu(
        gyro_list, accel_list, dirs['imu0'] / 'data.csv')
    return saved


from pathlib import Path