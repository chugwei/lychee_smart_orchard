"""
荔枝计数系统 - 设备信息与 YAML 生成模块
"""

import pyrealsense2 as rs
import numpy as np
import json
from pathlib import Path


def P(msg, end='\n'):
    print(msg, end=end, flush=True)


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