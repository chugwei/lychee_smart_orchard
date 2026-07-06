"""
荔枝计数系统 - D455 录制器 v4.1 (HDF5录制后自动提取并清理)
变更：
  - 录制结束后自动提取全部帧（含RGB）并删除 recording.h5
  - 移除 AUTO_EXTRACT 配置（不再需要）
  - 移除 extract_frames.py 脚本生成

按键说明：
  [r]       开始/停止录制
  [q/ESC]   退出
  [+/=]     增加曝光
  [-]       减少曝光
  [z]       增加增益
  [x]       减少增益
  [a]       切换自动/手动曝光
  [e]       手动提取（仅在异常恢复场景使用）
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import sys
import time
import json
import threading
import shutil
import h5py
from datetime import datetime
from pathlib import Path


# ============================================================================
# 配置区
# ============================================================================

CONFIG = {
    'PRESET': 'A',
    'OUTPUT_BASE': './recordings',
    'DURATION': 120,
    'SHOW_PREVIEW': True,
    'IMU_LEAD_TIME': 1.0,

    # RGB 曝光配置-++++++++++
    'RGB': {
        'auto_exposure': True,
        'auto_exposure_priority': 1,
        'exposure': 200,
        'gain': 64,
        'brightness': 0,
        'contrast': 50,
        'auto_white_balance': True,
    },
}

PRESETS = {
    'A': {
        'name': 'model A',
        'rgb':   {'width': 1280, 'height': 720,  'fps': 30},
        'depth': {'width': 848,  'height': 480,  'fps': 30},
        'ir':    {'width': 848,  'height': 480,  'fps': 30},
        'imu':   {'accel_fps': 200, 'gyro_fps': 400},
    },
    'B': {
        'name': 'model B',
        'rgb':   {'width': 640, 'height': 480, 'fps': 30},
        'depth': {'width': 640, 'height': 480, 'fps': 30},
        'ir':    {'width': 640, 'height': 480, 'fps': 30},
        'imu':   {'accel_fps': 200, 'gyro_fps': 200},
    },
}


# ============================================================================
# 工具函数
# ============================================================================

def P(msg, end='\n'):
    print(msg, end=end, flush=True)


def get_next_output_dir(base_dir, preset_key):
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    prefix = f"litchi_{preset_key}_"
    max_num = 0
    for d in base.iterdir():
        if d.is_dir() and d.name.startswith(prefix):
            try:
                max_num = max(max_num, int(d.name[len(prefix):]))
            except ValueError:
                pass
    output_dir = base / f"{prefix}{max_num + 1:03d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return str(output_dir)


def create_output_dirs(base_dir):
    dirs = {
        'rgb':       Path(base_dir) / 'rgb'   / 'data',
        'depth':     Path(base_dir) / 'depth' / 'data',
        'cam0':      Path(base_dir) / 'mav0'  / 'cam0' / 'data',
        'cam1':      Path(base_dir) / 'mav0'  / 'cam1' / 'data',
        'cam0_base': Path(base_dir) / 'mav0'  / 'cam0',
        'cam1_base': Path(base_dir) / 'mav0'  / 'cam1',
        'imu0':      Path(base_dir) / 'mav0'  / 'imu0',
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


# ============================================================================
# HDF5 高性能写入器
# ============================================================================

class HDF5Writer:
    def __init__(self, output_dir, preset_config, max_frames=7200):
        self.output_dir = Path(output_dir)
        self.max_frames = max_frames

        rgb_cfg = preset_config['rgb']
        ir_cfg = preset_config['ir']

        self.h5_path = self.output_dir / 'recording.h5'
        self.h5file = h5py.File(self.h5_path, 'w')

        self.datasets = {
            'rgb': self.h5file.create_dataset(
                'rgb',
                shape=(max_frames, rgb_cfg['height'], rgb_cfg['width'], 3),
                dtype='uint8',
                chunks=(1, rgb_cfg['height'], rgb_cfg['width'], 3),
                compression='lzf'
            ),
            'depth': self.h5file.create_dataset(
                'depth',
                shape=(max_frames, rgb_cfg['height'], rgb_cfg['width']),
                dtype='uint16',
                chunks=(1, rgb_cfg['height'], rgb_cfg['width']),
                compression='lzf'
            ),
            'ir1': self.h5file.create_dataset(
                'ir1',
                shape=(max_frames, ir_cfg['height'], ir_cfg['width']),
                dtype='uint8',
                chunks=(1, ir_cfg['height'], ir_cfg['width']),
                compression='lzf'
            ),
            'ir2': self.h5file.create_dataset(
                'ir2',
                shape=(max_frames, ir_cfg['height'], ir_cfg['width']),
                dtype='uint8',
                chunks=(1, ir_cfg['height'], ir_cfg['width']),
                compression='lzf'
            ),
            'timestamps': self.h5file.create_dataset(
                'timestamps',
                shape=(max_frames,),
                dtype='int64',
                chunks=True,
                maxshape=(None,)
            ),
        }

        self.h5file.attrs['rgb_width'] = rgb_cfg['width']
        self.h5file.attrs['rgb_height'] = rgb_cfg['height']
        self.h5file.attrs['rgb_fps'] = rgb_cfg['fps']
        self.h5file.attrs['ir_width'] = ir_cfg['width']
        self.h5file.attrs['ir_height'] = ir_cfg['height']
        self.h5file.attrs['ir_fps'] = ir_cfg['fps']
        self.h5file.attrs['creation_time'] = datetime.now().isoformat()

        self.frame_idx = 0
        self.lock = threading.Lock()

    def write_frame(self, rgb, depth, ir1, ir2, timestamp):
        with self.lock:
            if self.frame_idx >= self.max_frames:
                return False
            idx = self.frame_idx
            self.datasets['rgb'][idx] = rgb
            self.datasets['depth'][idx] = depth
            self.datasets['ir1'][idx] = ir1
            self.datasets['ir2'][idx] = ir2
            self.datasets['timestamps'][idx] = timestamp
            self.frame_idx += 1
            return True

    def get_frame_count(self):
        with self.lock:
            return self.frame_idx

    def close(self):
        actual_frames = self.frame_idx
        if actual_frames == 0:
            self.h5file.close()
            if self.h5_path.exists():
                self.h5_path.unlink()
            return

        for name in self.datasets:
            self.datasets[name].resize((actual_frames,) + self.datasets[name].shape[1:])

        self.h5file.attrs['total_frames'] = actual_frames
        self.h5file.close()

        size_mb = self.h5_path.stat().st_size / 1024 / 1024
        P(f"\n  ✅ HDF5 已保存: {actual_frames} 帧, {size_mb:.1f} MB")
        P(f"     路径: {self.h5_path}")


# ============================================================================
# RGB 传感器曝光控制器
# ============================================================================

class RGBController:
    RANGES = {
        'exposure':   (1,    10000, 30),
        'gain':       (0,    128,   8),
        'brightness': (-64,  64,    4),
        'contrast':   (0,    100,   5),
    }

    def __init__(self, color_sensor, cfg):
        self.sensor = color_sensor
        self.cfg    = cfg.copy()
        self._auto  = cfg['auto_exposure']
        self._exp_target = cfg['exposure']

    def apply_all(self):
        s   = self.sensor
        cfg = self.cfg

        def _set(opt, val):
            try:
                if s.supports(opt):
                    s.set_option(opt, val)
            except Exception as e:
                P(f"  ⚠️ 设置失败: {e}")

        _set(rs.option.enable_auto_white_balance,
             1 if cfg['auto_white_balance'] else 0)

        if cfg['auto_exposure']:
            _set(rs.option.enable_auto_exposure, 1)
            _set(rs.option.auto_exposure_priority,
                 cfg['auto_exposure_priority'])
        else:
            _set(rs.option.enable_auto_exposure, 0)
            _set(rs.option.exposure, cfg['exposure'])

        _set(rs.option.gain,       cfg['gain'])
        _set(rs.option.brightness, cfg['brightness'])
        _set(rs.option.contrast,   cfg['contrast'])

        exp_str = '自动' if cfg['auto_exposure'] else f"{cfg['exposure']}us"
        P(f"  ✅ RGB 传感器配置完成")
        P(f"     曝光: {exp_str}")
        P(f"     增益: {cfg['gain']}  亮度: {cfg['brightness']}  对比度: {cfg['contrast']}")

    def _get(self, opt):
        try:
            if self.sensor.supports(opt):
                return self.sensor.get_option(opt)
        except:
            pass
        return None

    def _set_opt(self, opt, val, name=''):
        try:
            if self.sensor.supports(opt):
                self.sensor.set_option(opt, val)
                P(f"  {name}: {val:.0f}")
                return True
        except Exception as e:
            P(f"  ⚠️ {name} 设置失败: {e}")
        return False

    def _clamp(self, val, key):
        mn, mx, _ = self.RANGES[key]
        return max(mn, min(mx, val))

    def exposure_up(self):
        actual_auto = bool(self._get(rs.option.enable_auto_exposure))
        if actual_auto:
            P("  当前自动曝光，按 [a] 切换为手动")
            return
        step = self.RANGES['exposure'][2]
        self._exp_target = self._clamp(self._exp_target + step, 'exposure')
        if self._set_opt(rs.option.exposure, self._exp_target, '曝光(us)'):
            self.cfg['exposure'] = self._exp_target

    def exposure_down(self):
        actual_auto = bool(self._get(rs.option.enable_auto_exposure))
        if actual_auto:
            P("  当前自动曝光，按 [a] 切换为手动")
            return
        step = self.RANGES['exposure'][2]
        self._exp_target = self._clamp(self._exp_target - step, 'exposure')
        if self._set_opt(rs.option.exposure, self._exp_target, '曝光(us)'):
            self.cfg['exposure'] = self._exp_target

    def gain_up(self):
        cur  = self._get(rs.option.gain) or self.cfg['gain']
        step = self.RANGES['gain'][2]
        new  = self._clamp(cur + step, 'gain')
        if self._set_opt(rs.option.gain, new, '增益'):
            self.cfg['gain'] = new

    def gain_down(self):
        cur  = self._get(rs.option.gain) or self.cfg['gain']
        step = self.RANGES['gain'][2]
        new  = self._clamp(cur - step, 'gain')
        if self._set_opt(rs.option.gain, new, '增益'):
            self.cfg['gain'] = new

    def toggle_auto_exposure(self):
        self._auto = not self._auto
        try:
            if self.sensor.supports(rs.option.enable_auto_exposure):
                self.sensor.set_option(
                    rs.option.enable_auto_exposure,
                    1 if self._auto else 0)
                if not self._auto:
                    cur = self._get(rs.option.exposure)
                    if cur:
                        self.cfg['exposure'] = cur

            mode_str   = '自动' if self._auto else '手动'
            exp_detail = ''
            if not self._auto:
                exp_detail = f"(当前曝光={int(self.cfg['exposure'])}us)"
            P(f"  曝光模式: {mode_str} {exp_detail}")

        except Exception as e:
            P(f"  ⚠️ 切换失败: {e}")

    def get_status(self):
        return {
            'auto':     bool(self._get(rs.option.enable_auto_exposure)),
            'exposure': self._get(rs.option.exposure),
            'gain':     self._get(rs.option.gain),
            'contrast': self._get(rs.option.contrast),
        }

    def contrast_up(self):
        cur  = self._get(rs.option.contrast) or self.cfg['contrast']
        step = self.RANGES['contrast'][2]
        new  = self._clamp(cur + step, 'contrast')
        if self._set_opt(rs.option.contrast, new, '对比度'):
            self.cfg['contrast'] = new

    def contrast_down(self):
        cur  = self._get(rs.option.contrast) or self.cfg['contrast']
        step = self.RANGES['contrast'][2]
        new  = self._clamp(cur - step, 'contrast')
        if self._set_opt(rs.option.contrast, new, '对比度'):
            self.cfg['contrast'] = new


# ============================================================================
# IMU 独立 Sensor Callback
# ============================================================================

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


# ============================================================================
# IMU 对齐保存
# ============================================================================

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


def generate_cam_csv(image_dir, csv_path):
    images = sorted(Path(image_dir).glob('*.png'))
    with open(csv_path, 'w') as f:
        f.write("#timestamp [ns],filename\n")
        for img in images:
            f.write(f"{img.stem},{img.name}\n")
    P(f"  ✅ {csv_path.name} ({len(images)} 条)")
    return len(images)


def finish_recording(dirs, imu_collector):
    gyro_list, accel_list = imu_collector.get_data_copy()
    saved = align_and_save_imu(
        gyro_list, accel_list, dirs['imu0'] / 'data.csv')
    return saved


# ============================================================================
# 设备信息
# ============================================================================

def get_device_info(profile):
    info   = {}
    device = profile.get_device()
    info['device_name'] = device.get_info(rs.camera_info.name)
    info['serial']      = device.get_info(rs.camera_info.serial_number)
    info['firmware']    = device.get_info(rs.camera_info.firmware_version)

    ir1_stream = profile.get_stream(rs.stream.infrared, 1)
    ir1_intr   = ir1_stream.as_video_stream_profile().get_intrinsics()
    info['ir1'] = {
        'fx': ir1_intr.fx, 'fy': ir1_intr.fy,
        'cx': ir1_intr.ppx, 'cy': ir1_intr.ppy,
        'width': ir1_intr.width, 'height': ir1_intr.height,
        'coeffs': list(ir1_intr.coeffs),
    }

    color_stream = profile.get_stream(rs.stream.color)
    color_intr   = color_stream.as_video_stream_profile().get_intrinsics()
    info['color'] = {
        'fx': color_intr.fx, 'fy': color_intr.fy,
        'cx': color_intr.ppx, 'cy': color_intr.ppy,
        'width': color_intr.width, 'height': color_intr.height,
        'coeffs': list(color_intr.coeffs),
    }

    ir2_stream = profile.get_stream(rs.stream.infrared, 2)
    ir1_to_ir2 = ir1_stream.as_video_stream_profile().get_extrinsics_to(
        ir2_stream.as_video_stream_profile())
    info['baseline'] = abs(ir1_to_ir2.translation[0])

    try:
        color_to_ir1 = color_stream.as_video_stream_profile().get_extrinsics_to(
            ir1_stream.as_video_stream_profile())
        R = np.array(color_to_ir1.rotation).reshape(3, 3)
        t = np.array(color_to_ir1.translation)
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3]  = t
        info['T_color_to_ir1'] = T.tolist()
    except Exception as e:
        P(f"  ⚠️ RGB-IR 外参获取失败: {e}")
        info['T_color_to_ir1'] = np.eye(4).tolist()

    try:
        motion_sensor = None
        for s in device.sensors:
            if s.get_info(rs.camera_info.name) == 'Motion Module':
                motion_sensor = s
                break
        if motion_sensor:
            accel_profile = None
            for sp in motion_sensor.get_stream_profiles():
                if sp.stream_type() == rs.stream.accel:
                    accel_profile = sp
                    break
            if accel_profile:
                imu_to_ir1 = accel_profile.get_extrinsics_to(
                    ir1_stream.as_video_stream_profile())
                R = np.array(imu_to_ir1.rotation).reshape(3, 3)
                t = np.array(imu_to_ir1.translation)
                Tbc = np.eye(4)
                Tbc[:3, :3] = R
                Tbc[:3, 3]  = t
                info['Tbc'] = Tbc.tolist()
            else:
                info['Tbc'] = np.eye(4).tolist()
        else:
            info['Tbc'] = np.eye(4).tolist()
    except Exception as e:
        P(f"  ⚠️ IMU 外参获取失败: {e}")
        info['Tbc'] = np.eye(4).tolist()

    return info


# ============================================================================
# YAML 生成
# ============================================================================

def generate_yaml(output_dir, device_info, preset_config, preset_key):
    ir       = device_info['ir1']
    baseline = device_info['baseline']
    Tbc      = np.array(device_info['Tbc'])
    imu      = preset_config['imu']
    ir_cfg   = preset_config['ir']

    rows = []
    for i in range(4):
        row    = ', '.join([f'{Tbc[i, j]:.6f}' for j in range(4)])
        prefix = '          ' if i > 0 else ''
        suffix = ',' if i < 3 else ''
        rows.append(f'{prefix}{row}{suffix}')
    tbc_data = '\n'.join(rows)

    content = f"""%YAML:1.0

File.version: "1.0"

Camera.type: "Rectified"

Camera1.fx: {ir['fx']:.6f}
Camera1.fy: {ir['fy']:.6f}
Camera1.cx: {ir['cx']:.6f}
Camera1.cy: {ir['cy']:.6f}

Stereo.b: {baseline:.6f}

Camera.width: {ir['width']}
Camera.height: {ir['height']}

Camera.fps: {ir_cfg['fps']}

Camera.RGB: 0

Stereo.ThDepth: 40.0

IMU.T_b_c1: !!opencv-matrix
   rows: 4
   cols: 4
   dt: f
   data: [{tbc_data}]

IMU.InsertKFsWhenLost: 0

IMU.NoiseGyro: 1.7e-4
IMU.NoiseAcc: 2.0e-3
IMU.GyroWalk: 1.9e-5
IMU.AccWalk: 3.0e-3
IMU.Frequency: {imu['accel_fps']}.0

ORBextractor.nFeatures: 1200
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7

Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -3.5
Viewer.ViewpointF: 500.0
Viewer.imageViewScale: 1.0
"""
    yaml_path = Path(output_dir) / f'D455_{preset_key}_StereoInertial.yaml'
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(content)
    P(f"  ✅ YAML: {yaml_path.name}")
    return yaml_path


# ============================================================================
# 帧同步管理器
# ============================================================================

class FrameSyncManager:
    def __init__(self):
        self.last_ir_ts     = -1
        self.dup_count      = 0
        self.total_received = 0

    def should_save(self, ir1_frame, color_frame):
        self.total_received += 1
        ir_ts_ns = int(ir1_frame.get_timestamp() * 1e6)
        if ir_ts_ns <= self.last_ir_ts:
            self.dup_count += 1
            return False, 0
        self.last_ir_ts = ir_ts_ns
        return True, ir_ts_ns


# ============================================================================
# UI 绘制（含 IR + Depth 缩略图）
# ============================================================================

def draw_thumbnails(canvas, ir1_image, depth_image,
                    thumb_w=200, thumb_h=120):
    h, w = canvas.shape[:2]

    try:
        ir_small = cv2.resize(ir1_image, (thumb_w, thumb_h))
        ir_bgr   = cv2.cvtColor(ir_small, cv2.COLOR_GRAY2BGR)

        x0 = w - thumb_w - 10
        y0 = h - thumb_h - 10
        canvas[y0:y0 + thumb_h, x0:x0 + thumb_w] = ir_bgr
        cv2.rectangle(canvas,
                      (x0, y0), (x0 + thumb_w, y0 + thumb_h),
                      (0, 255, 0), 1)
        cv2.putText(canvas, "IR-L",
                    (x0 + 4, y0 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    except:
        pass

    try:
        dep_norm  = cv2.convertScaleAbs(depth_image, alpha=0.04)
        dep_color = cv2.applyColorMap(dep_norm, cv2.COLORMAP_JET)
        dep_small = cv2.resize(dep_color, (thumb_w, thumb_h))

        x0 = w - thumb_w * 2 - 20
        y0 = h - thumb_h - 10
        canvas[y0:y0 + thumb_h, x0:x0 + thumb_w] = dep_small
        cv2.rectangle(canvas,
                      (x0, y0), (x0 + thumb_w, y0 + thumb_h),
                      (0, 200, 255), 1)
        cv2.putText(canvas, "Depth",
                    (x0 + 4, y0 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
    except:
        pass


def draw_ui(display, state, frame_count, gyro_count, accel_count,
            elapsed, preset_name, dup_count, lead_remain,
            rgb_status, ir1_image, depth_image):
    h, w = display.shape[:2]

    if state == 'lead':
        cv2.rectangle(display, (0, 0), (w, 55), (0, 100, 200), -1)
        cv2.putText(display,
                    f"IMU pre-recording... {lead_remain:.1f}s",
                    (20, 38), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)

    elif state == 'recording':
        cv2.rectangle(display, (0, 0), (w, 110), (40, 40, 40), -1)
        cv2.circle(display, (30, 35), 12, (0, 0, 255), -1)
        cv2.putText(display, f"REC {elapsed:.1f}s",
                    (55, 45), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2)
        cv2.putText(display,
                    f"Saved:{frame_count}  "
                    f"Gyro:{gyro_count}  Accel:{accel_count}  "
                    f"dup_skip:{dup_count}",
                    (250, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 255, 255), 1)
        if elapsed > 0:
            cv2.putText(display,
                        f"img={frame_count / elapsed:.1f}Hz  "
                        f"gyro={gyro_count / elapsed:.0f}Hz  "
                        f"accel={accel_count / elapsed:.0f}Hz",
                        (250, 58), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (0, 255, 0), 1)
        cv2.putText(display, f"Preset: {preset_name}",
                    (w - 280, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (180, 180, 180), 1)

    else:
        cv2.rectangle(display, (0, 0), (w, 55), (40, 40, 40), -1)
        cv2.putText(display, "[r]Record  [q]Quit",
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)
        cv2.putText(display, f"Preset: {preset_name}",
                    (w - 280, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (180, 180, 180), 1)

    if rgb_status:
        auto_str  = "AUTO" if rgb_status.get('auto') else "MANUAL"
        exp_val   = rgb_status.get('exposure')
        gain_val  = rgb_status.get('gain')
        exp_str   = f"Exp:{exp_val:.0f}us" if exp_val is not None else "Exp:--"
        gain_str  = f"Gain:{gain_val:.0f}" if gain_val is not None else "Gain:--"
        info_str  = f"{auto_str}  {exp_str}  {gain_str}"

        cv2.rectangle(display, (0, h - 28), (w, h), (30, 30, 30), -1)
        cv2.putText(display, info_str,
                    (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (0, 220, 220), 1)
        hint = "[+/-]曝光  [z/x]增益  [[]/]]对比度  [a]自动/手动"
        cv2.putText(display, hint,
                    (w - 380, h - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (150, 150, 150), 1)

    draw_thumbnails(display, ir1_image, depth_image)


# ============================================================================
# 帧提取函数（全部数据含 RGB，提取后删除 HDF5）
# ============================================================================

def extract_frames_from_hdf5(h5_path, output_base):
    """
    从 HDF5 提取全部帧（RGB + Depth + IR1 + IR2）到标准目录结构

    Args:
        h5_path: HDF5 文件路径
        output_base: 输出根目录

    Returns:
        (success: bool, total_frames: int)
    """
    h5_path = Path(h5_path)

    if not h5_path.exists():
        P(f"  ❌ 文件不存在: {h5_path}")
        return False, 0

    output_base = Path(output_base)

    # 创建目录结构（含 rgb）
    dirs = {
        'rgb':       output_base / 'rgb' / 'data',
        'depth':     output_base / 'depth' / 'data',
        'cam0':      output_base / 'mav0' / 'cam0' / 'data',
        'cam1':      output_base / 'mav0' / 'cam1' / 'data',
        'cam0_base': output_base / 'mav0' / 'cam0',
        'cam1_base': output_base / 'mav0' / 'cam1',
    }

    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    P(f"\n📂 开始提取全部帧: {h5_path.name}")

    try:
        with h5py.File(h5_path, 'r') as f:
            total_frames = len(f['timestamps'])

            P(f"   总帧数: {total_frames}")
            if 'rgb_width' in f.attrs:
                P(f"   分辨率: RGB {f.attrs['rgb_width']}x{f.attrs['rgb_height']}, "
                  f"IR {f.attrs['ir_width']}x{f.attrs['ir_height']}")

            P(f"\n🔄 提取中 (RGB + Depth + IR1 + IR2)...")

            timestamps = f['timestamps'][:]

            # 生成 timestamps.txt
            ts_file = output_base / 'timestamps.txt'
            with open(ts_file, 'w') as tf:
                for ts in timestamps:
                    tf.write(f"{ts}\n")
            P(f"   ✅ timestamps.txt")

            # 逐帧提取全部数据
            for i in range(total_frames):
                ts = timestamps[i]
                ts_str = str(ts)

                # RGB
                cv2.imwrite(
                    str(dirs['rgb'] / f'{ts_str}.png'),
                    f['rgb'][i]
                )

                # Depth (16-bit)
                cv2.imwrite(
                    str(dirs['depth'] / f'{ts_str}.png'),
                    f['depth'][i]
                )

                # IR1 (cam0)
                cv2.imwrite(
                    str(dirs['cam0'] / f'{ts_str}.png'),
                    f['ir1'][i]
                )

                # IR2 (cam1)
                cv2.imwrite(
                    str(dirs['cam1'] / f'{ts_str}.png'),
                    f['ir2'][i]
                )

                # 进度
                if (i + 1) % 50 == 0 or i == total_frames - 1:
                    progress = (i + 1) / total_frames * 100
                    P(f"   进度: {i+1}/{total_frames} ({progress:.1f}%)")

        # 生成 CSV 索引
        P(f"\n📝 生成 CSV 索引...")

        def gen_csv(img_dir, csv_path):
            images = sorted(Path(img_dir).glob('*.png'))
            with open(csv_path, 'w') as f:
                f.write("#timestamp [ns],filename\n")
                for img in images:
                    f.write(f"{img.stem},{img.name}\n")
            return len(images)

        n_rgb  = gen_csv(dirs['rgb'],  output_base / 'rgb' / 'data.csv')
        n_cam0 = gen_csv(dirs['cam0'], dirs['cam0_base'] / 'data.csv')
        n_cam1 = gen_csv(dirs['cam1'], dirs['cam1_base'] / 'data.csv')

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


def extract_and_cleanup(h5_path, output_base):
    """
    提取全部帧 → 删除 HDF5 文件

    Args:
        h5_path: HDF5 文件路径
        output_base: 输出根目录

    Returns:
        success: bool
    """
    h5_path = Path(h5_path)

    if not h5_path.exists():
        P(f"  ⚠️ HDF5 文件不存在，跳过提取: {h5_path}")
        return False

    # 提取全部帧
    success, total_frames = extract_frames_from_hdf5(h5_path, output_base)

    if success:
        # 提取成功 → 删除 HDF5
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


# ============================================================================
# 主程序
# ============================================================================

def main():
    preset_key    = CONFIG['PRESET']
    preset_config = PRESETS[preset_key]
    output_dir    = get_next_output_dir(CONFIG['OUTPUT_BASE'], preset_key)

    P("=" * 70)
    P("  荔枝计数系统 - D455 录制器 v4.1 (HDF5录制后自动提取并清理)")
    P("=" * 70)
    P(f"  预设: {preset_key} - {preset_config['name']}")
    P(f"  输出: {output_dir}")
    rgb_cfg  = CONFIG['RGB']
    exp_info = '自动' if rgb_cfg['auto_exposure'] else f"手动 {rgb_cfg['exposure']}us"
    P(f"  曝光: {exp_info}  增益: {rgb_cfg['gain']}")
    P("=" * 70)

    # ------------------------------------------------------------------
    # [1] 查找设备
    # ------------------------------------------------------------------
    P("\n[1/5] 查找设备...")
    ctx      = rs.context()
    dev_list = ctx.query_devices()
    if len(dev_list) == 0:
        P("  ❌ 未找到 RealSense 设备")
        return
    device = dev_list[0]
    P(f"  {device.get_info(rs.camera_info.name)}  "
      f"SN:{device.get_info(rs.camera_info.serial_number)}")

    motion_sensor = None
    for s in device.sensors:
        if s.get_info(rs.camera_info.name) == 'Motion Module':
            motion_sensor = s
    if not motion_sensor:
        P("  ❌ 未找到 IMU")
        return

    # ------------------------------------------------------------------
    # [2] 启动 IMU
    # ------------------------------------------------------------------
    P("\n[2/5] 启动 IMU...")
    imu_collector = IMUCollector()

    imu_profiles = []
    for sp in motion_sensor.get_stream_profiles():
        if (sp.stream_type() == rs.stream.accel
                and sp.fps() == preset_config['imu']['accel_fps']):
            imu_profiles.append(sp)
        elif (sp.stream_type() == rs.stream.gyro
              and sp.fps() == preset_config['imu']['gyro_fps']):
            imu_profiles.append(sp)
    if len(imu_profiles) < 2:
        for sp in motion_sensor.get_stream_profiles():
            if sp.stream_type() in [rs.stream.accel, rs.stream.gyro]:
                if not any(p.stream_type() == sp.stream_type()
                           for p in imu_profiles):
                    imu_profiles.append(sp)

    motion_sensor.open(imu_profiles)
    motion_sensor.start(imu_collector._imu_callback)
    P("  ✅ IMU 已启动")

    t0 = time.time()
    while (imu_collector.first_gyro_ts is None
           or imu_collector.first_accel_ts is None):
        time.sleep(0.05)
        if time.time() - t0 > 5:
            break
    P("  ✅ IMU 数据就绪")

    # ------------------------------------------------------------------
    # [3] 启动图像 Pipeline
    # ------------------------------------------------------------------
    P("\n[3/5] 启动图像 Pipeline...")
    pipeline  = rs.pipeline(ctx)
    rs_config = rs.config()
    rs_config.enable_device(device.get_info(rs.camera_info.serial_number))

    rgb_c   = preset_config['rgb']
    depth_c = preset_config['depth']
    ir_c    = preset_config['ir']

    rs_config.enable_stream(
        rs.stream.color,
        rgb_c['width'], rgb_c['height'], rs.format.bgr8, rgb_c['fps'])
    rs_config.enable_stream(
        rs.stream.depth,
        depth_c['width'], depth_c['height'], rs.format.z16, depth_c['fps'])
    rs_config.enable_stream(
        rs.stream.infrared, 1,
        ir_c['width'], ir_c['height'], rs.format.y8, ir_c['fps'])
    rs_config.enable_stream(
        rs.stream.infrared, 2,
        ir_c['width'], ir_c['height'], rs.format.y8, ir_c['fps'])

    profile = pipeline.start(rs_config)

    dep_sensor = profile.get_device().first_depth_sensor()
    if dep_sensor.supports(rs.option.visual_preset):
        dep_sensor.set_option(rs.option.visual_preset, 3)
    if dep_sensor.supports(rs.option.laser_power):
        dep_sensor.set_option(rs.option.laser_power, 360)

    P("\n  配置 RGB 传感器...")
    color_sensor = profile.get_device().first_color_sensor()
    rgb_ctrl     = RGBController(color_sensor, CONFIG['RGB'])
    rgb_ctrl.apply_all()
    align = rs.align(rs.stream.color)

    P(f"  ✅ Pipeline 已启动")
    P(f"     RGB:   {rgb_c['width']}x{rgb_c['height']} @ {rgb_c['fps']}fps")
    P(f"     Depth: {depth_c['width']}x{depth_c['height']} @ {depth_c['fps']}fps")
    P(f"     IR:    {ir_c['width']}x{ir_c['height']} @ {ir_c['fps']}fps")

    # ------------------------------------------------------------------
    # [4] 目录 & 预热
    # ------------------------------------------------------------------
    P("\n[4/5] 准备目录...")
    dirs = create_output_dirs(output_dir)
    P("  ✅ 目录已创建")

    P("  预热 30 帧...", end='')
    for _ in range(30):
        pipeline.wait_for_frames()
    P(" ✅")

    # ------------------------------------------------------------------
    # [5] 录制循环
    # ------------------------------------------------------------------
    P("\n[5/5] 就绪")
    P("  按键: [r]录制  [q]退出")
    P("        [+/-]曝光  [z/x]增益  [a]自动/手动曝光")
    P("=" * 70)

    window_name = f"D455 v4.1 HDF5 - {preset_key}"
    if CONFIG['SHOW_PREVIEW']:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)

    state         = 'idle'
    frame_count   = 0
    start_time    = None
    imu_saved     = 0
    sync_mgr      = FrameSyncManager()
    rgb_status    = rgb_ctrl.get_status()
    hdf5_writer   = None
    last_h5_path  = None

    ir_placeholder  = np.zeros((480, 848), dtype=np.uint8)
    dep_placeholder = np.zeros((480, 848), dtype=np.uint16)

    def stop_and_extract(reason="手动停止"):
        """
        统一的录制停止 + 提取 + 清理流程
        """
        nonlocal state, hdf5_writer, last_h5_path, imu_saved, frame_count, start_time

        state = 'idle'
        time.sleep(0.1)
        imu_collector.stop_recording()

        # 关闭 HDF5
        if hdf5_writer:
            last_h5_path = hdf5_writer.h5_path
            hdf5_writer.close()
            hdf5_writer = None

        # 保存 IMU
        imu_saved = finish_recording(dirs, imu_collector)

        et = time.time() - start_time if start_time else 0
        gc, ac = imu_collector.get_counts()
        P(f"\n  ⏹ {reason}")
        P(f"  📊 图像:{frame_count}  IMU:{imu_saved}  时长:{et:.1f}s")

        # 自动提取全部帧并删除 HDF5
        if last_h5_path and last_h5_path.exists():
            P(f"\n  🔄 自动提取全部帧并清理 HDF5...")
            extract_and_cleanup(last_h5_path, output_dir)
        else:
            P("  ⚠️ 无 HDF5 文件可提取")

    try:
        while True:
            frameset = pipeline.wait_for_frames()

            ir1_frame = frameset.get_infrared_frame(1)
            ir2_frame = frameset.get_infrared_frame(2)

            aligned     = align.process(frameset)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()

            if not all([color_frame, depth_frame, ir1_frame, ir2_frame]):
                continue

            should_save, ts_ns = sync_mgr.should_save(ir1_frame, color_frame)

            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(depth_frame.get_data())
            ir1_image   = np.asanyarray(ir1_frame.get_data())
            ir2_image   = np.asanyarray(ir2_frame.get_data())

            if depth_image.ndim == 3:
                depth_image = depth_image[:, :, 0]

            # IMU lead 阶段
            if state == 'lead':
                elapsed_lead = time.time() - start_time
                if elapsed_lead >= CONFIG['IMU_LEAD_TIME']:
                    state = 'recording'

                    max_frames = int(CONFIG['DURATION'] * preset_config['rgb']['fps'] * 1.5)
                    hdf5_writer = HDF5Writer(output_dir, preset_config, max_frames)

                    gc, ac = imu_collector.get_counts()
                    P(f"  📸 图像录制开始 (HDF5模式  g={gc} a={ac})")

            # 保存帧到 HDF5
            if state == 'recording' and should_save:
                success = hdf5_writer.write_frame(
                    color_image, depth_image,
                    ir1_image, ir2_image, ts_ns
                )

                if success:
                    frame_count += 1
                else:
                    # HDF5 容器满 → 自动停止并提取
                    P("  ⚠️ HDF5 容器已满")
                    stop_and_extract("HDF5 容器已满，自动停止")

                elapsed = time.time() - start_time
                if (CONFIG['DURATION'] > 0 and elapsed >=
                        CONFIG['DURATION'] + CONFIG['IMU_LEAD_TIME']):
                    # 达到时长限制 → 自动停止并提取
                    stop_and_extract("达到时长限制，自动停止")

            # 每 60 帧刷新一次曝光状态
            if frame_count % 60 == 0:
                rgb_status = rgb_ctrl.get_status()

            # UI
            if CONFIG['SHOW_PREVIEW']:
                display  = color_image.copy()
                gc, ac   = imu_collector.get_counts()
                elapsed  = time.time() - start_time if start_time else 0
                lead_rem = (max(0.0, CONFIG['IMU_LEAD_TIME'] - elapsed)
                            if state == 'lead' else 0.0)

                draw_ui(display, state, frame_count, gc, ac,
                        elapsed, preset_config['name'],
                        sync_mgr.dup_count, lead_rem,
                        rgb_status, ir1_image, depth_image)

                cv2.imshow(window_name, display)
                key = cv2.waitKey(1) & 0xFF

                # ---- 录制控制 ----
                if key in (ord('r'), ord('R')):
                    if state == 'idle':
                        state       = 'lead'
                        frame_count = 0
                        start_time  = time.time()
                        sync_mgr    = FrameSyncManager()
                        imu_collector.start_recording()
                        P(f"\n  🔴 录制开始 (IMU 提前 {CONFIG['IMU_LEAD_TIME']}s)")

                    elif state == 'recording':
                        stop_and_extract("手动停止录制")

                # ---- 退出 ----
                elif key in (ord('q'), ord('Q'), 27):
                    if state == 'recording':
                        stop_and_extract("退出时停止录制")
                    P("\n  退出...")
                    break

                # ---- 曝光控制 ----
                elif key in (ord('+'), ord('=')):
                    rgb_ctrl.exposure_up()
                    rgb_status = rgb_ctrl.get_status()

                elif key == ord('-'):
                    rgb_ctrl.exposure_down()
                    rgb_status = rgb_ctrl.get_status()

                elif key == ord('z'):
                    rgb_ctrl.gain_up()
                    rgb_status = rgb_ctrl.get_status()

                elif key == ord('x'):
                    rgb_ctrl.gain_down()
                    rgb_status = rgb_ctrl.get_status()

                elif key in (ord('a'), ord('A')):
                    rgb_ctrl.toggle_auto_exposure()
                    rgb_status = rgb_ctrl.get_status()

                elif key == ord(']'):
                    rgb_ctrl.contrast_up()
                    rgb_status = rgb_ctrl.get_status()

                elif key == ord('['):
                    rgb_ctrl.contrast_down()
                    rgb_status = rgb_ctrl.get_status()

    except KeyboardInterrupt:
        P("\n  中断")
        if state == 'recording':
            stop_and_extract("中断时停止录制")

    finally:
        # 兜底：如果录制状态还没清理
        if state == 'recording':
            stop_and_extract("finally 兜底停止")

        try:
            motion_sensor.stop()
            motion_sensor.close()
        except:
            pass
        try:
            pipeline.stop()
        except:
            pass
        if CONFIG['SHOW_PREVIEW']:
            cv2.destroyAllWindows()

    # 清理空目录
    if frame_count == 0:
        out_dir = Path(output_dir)
        if out_dir.exists():
            P(f"\n  🗑️ 未开始录制，自动清理目录: {out_dir}")
            try:
                shutil.rmtree(out_dir)
            except Exception as e:
                P(f"  ⚠️ 清理失败: {e}")

    # ------------------------------------------------------------------
    # 生成配置文件
    # ------------------------------------------------------------------
    if frame_count > 0:
        P("\n" + "=" * 70)
        P("  生成配置文件...")
        device_info = get_device_info(profile)
        generate_yaml(output_dir, device_info, preset_config, preset_key)

        device_info['rgb_settings'] = rgb_ctrl.get_status()
        json_path = Path(output_dir) / 'camera_info.json'
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(device_info, f, indent=2, ensure_ascii=False)
        P(f"  ✅ camera_info.json")
        P(f"     RGB: fx={device_info['color']['fx']:.2f} "
          f"fy={device_info['color']['fy']:.2f} "
          f"cx={device_info['color']['cx']:.2f} "
          f"cy={device_info['color']['cy']:.2f}")
        P(f"     IR:  fx={device_info['ir1']['fx']:.2f} "
          f"fy={device_info['ir1']['fy']:.2f}")

        et = time.time() - start_time if start_time else 0
        P(f"\n  📊 最终: 图像={frame_count}帧  IMU={imu_saved}条  {et:.1f}s")
        P(f"  输出: {output_dir}")
        P("=" * 70)


if __name__ == '__main__':
    if sys.platform == 'win32':
        try:
            import codecs
            sys.stdout = codecs.getwriter('utf-8')(
                sys.stdout.buffer, 'strict')
            sys.stderr = codecs.getwriter('utf-8')(
                sys.stderr.buffer, 'strict')
        except:
            pass
    main()
