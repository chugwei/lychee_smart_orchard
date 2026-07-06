"""
荔枝计数系统 - ZED2 设备信息与 YAML 生成模块
"""

import pyzed.sl as sl
import numpy as np
import json
from pathlib import Path


def P(msg, end='\n'):
    print(msg, end=end, flush=True)


def get_device_info(zed, preset_config):
    info = {}
    cam_info = zed.get_camera_information()

    info['device_name'] = 'ZED2'
    info['serial'] = str(cam_info.serial_number)
    try:
        info['firmware'] = str(cam_info.camera_firmware_version)
    except AttributeError:
        info['firmware'] = 'unknown'

    calib = cam_info.camera_configuration.calibration_parameters

    left_intr = calib.left_cam
    info['left'] = {
        'fx': left_intr.fx, 'fy': left_intr.fy,
        'cx': left_intr.cx, 'cy': left_intr.cy,
        'width': left_intr.image_size.width,
        'height': left_intr.image_size.height,
        'distortion': list(left_intr.disto),
    }

    right_intr = calib.right_cam
    info['right'] = {
        'fx': right_intr.fx, 'fy': right_intr.fy,
        'cx': right_intr.cx, 'cy': right_intr.cy,
        'width': right_intr.image_size.width,
        'height': right_intr.image_size.height,
        'distortion': list(right_intr.disto),
    }

    stereo_transform = calib.stereo_transform
    T = np.array(stereo_transform.m)
    info['T_left_to_right'] = T.tolist()
    info['baseline'] = abs(T[0, 3])

    try:
        sensors_config = cam_info.sensors_configuration
        imu_transform = sensors_config.camera_imu_transform
        Tbc = np.array(imu_transform.m)
        info['Tbc'] = Tbc.tolist()
    except Exception as e:
        P(f"  [!] IMU extrinsics failed: {e}")
        info['Tbc'] = np.eye(4).tolist()

    return info


def generate_yaml(output_dir, device_info, preset_config, preset_key):
    left = device_info['left']
    baseline = device_info['baseline']
    Tbc = np.array(device_info['Tbc'])

    rows = []
    for i in range(4):
        row = ', '.join([f'{Tbc[i, j]:.6f}' for j in range(4)])
        prefix = '          ' if i > 0 else ''
        suffix = ',' if i < 3 else ''
        rows.append(f'{prefix}{row}{suffix}')
    tbc_data = '\n'.join(rows)

    content = f"""%YAML:1.0

File.version: "1.0"

Camera.type: "Rectified"

Camera1.fx: {left['fx']:.6f}
Camera1.fy: {left['fy']:.6f}
Camera1.cx: {left['cx']:.6f}
Camera1.cy: {left['cy']:.6f}

Stereo.b: {baseline:.6f}

Camera.width: {left['width']}
Camera.height: {left['height']}

Camera.fps: {preset_config['fps']}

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
IMU.Frequency: {preset_config.get('imu_poll_hz', 400)}.0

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
    yaml_path = Path(output_dir) / f'ZED2_{preset_key}_StereoInertial.yaml'
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(content)
    P(f"  OK YAML: {yaml_path.name}")
    return yaml_path
