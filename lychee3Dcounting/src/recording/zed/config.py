"""
荔枝计数系统 - ZED2 配置模块

============================================================
主配置 (CONFIG)
============================================================
- PRESET: 预设模式，'A' 或 'B'，对应 PRESETS 中的配置
- OUTPUT_BASE: 输出目录基础路径
- DURATION: 单次录制最大时长(秒)，0 表示不限制
- SHOW_PREVIEW: 是否显示实时预览窗口

============================================================
RGB 图像配置 (CONFIG['RGB'])
============================================================
- auto_exposure: 是否启用自动曝光/增益
- exposure: 手动曝光值，范围 0-100
- gain: 手动增益值，范围 0-100
- brightness: 亮度，范围 0-8
- contrast: 对比度，范围 0-8
- saturation: 饱和度，范围 0-8
- sharpness: 锐度，范围 0-8
- auto_white_balance: 是否启用自动白平衡
- white_balance_temp: 手动白平衡色温(K)，范围 2800-6500

============================================================
预设模式 (PRESETS)
============================================================
预设 A - 高精度模式:
  - Left/Right: 1920x1080 @ 30fps
  - Depth: 1920x1080 @ 30fps (NEURAL)
  - IMU: 400Hz

预设 B - 实时模式:
  - Left/Right: 1280x720 @ 30fps
  - Depth: 1280x720 @ 30fps (QUALITY)
  - IMU: 400Hz
"""

CONFIG = {
    # ------------------- 主配置 -------------------
    'PRESET': 'A',
    'OUTPUT_BASE': './recordings_zed',

    # ------------------- 录制参数 -------------------
    'DURATION': 1200,            # 单次录制最大时长(秒)，0=不限制
    'IMU_LEAD_TIME': 1.0,       # IMU 预录制时间(秒)，提前开始采集 IMU 数据

    # ------------------- 显示与输出 -------------------
    'SHOW_PREVIEW': True,

    # ------------------- RGB 相机参数 -------------------
    'RGB': {
        # 曝光控制
        'auto_exposure': True,
        'exposure': 50,
        'gain': 50,

        # 图像增强
        'brightness': 4,
        'contrast': 4,
        'saturation': 4,
        'sharpness': 4,

        # 白平衡
        'auto_white_balance': True,
        'white_balance_temp': 4600,
    },
}

PRESETS = {
    # ------------------- 预设 A: 高精度模式 -------------------
    'A': {
        'name': '高精度模式',
        'resolution': 'HD2K',
        'width': 2208,
        'height': 1242,
        'fps': 15,
        'depth_mode': 'NEURAL',
        'imu_poll_hz': 400,
    },

    # ------------------- 预设 B: 实时模式 -------------------
    'B': {
        'name': '实时模式',
        'resolution': 'HD720',
        'width': 1280,
        'height': 720,
        'fps': 30,
        'depth_mode': 'QUALITY',
        'imu_poll_hz': 400,
    },
}
