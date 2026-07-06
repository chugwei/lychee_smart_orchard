"""
荔枝计数系统 - 配置模块

============================================================
主配置 (CONFIG)
============================================================
- PRESET: 预设模式，'A' 或 'B'，对应 PRESETS 中的配置
- OUTPUT_BASE: 输出目录基础路径
- DURATION: 单次录制最大时长(秒)，0 表示不限制
- SHOW_PREVIEW: 是否显示实时预览窗口
- IMU_LEAD_TIME: IMU 预录制时间(秒)，录制开始前提前采集 IMU 数据
- SAVE_VIDEO: 是否同时保存 RGB 视频文件

============================================================
RGB 图像配置 (CONFIG['RGB'])
============================================================
- auto_exposure: 是否启用自动曝光，True=自动，False=手动
- auto_exposure_priority: 自动曝光优先级，0=关闭，1=启用
  (仅在 auto_exposure=True 时生效)
- exposure: 手动曝光时间(微秒)，范围 1-10000
  (仅在 auto_exposure=False 时生效)
- gain: 模拟增益，范围 0-128
- gamma: 伽马校正值，范围 100-500
- brightness: 亮度偏移，范围 -64 到 64
- contrast: 对比度，范围 0-100
- auto_white_balance: 是否启用自动白平衡

============================================================
预设模式 (PRESETS)
============================================================
预设 A - 高精度模式:
  - RGB: 1280x720 @ 30fps
  - Depth: 848x480 @ 30fps
  - IR: 848x480 @ 30fps
  - IMU: 加速度 200Hz，陀螺仪 400Hz

预设 B - 实时模式:
  - RGB: 640x480 @ 30fps
  - Depth: 640x480 @ 30fps
  - IR: 640x480 @ 30fps
  - IMU: 加速度 200Hz，陀螺仪 200Hz
"""

import json
from pathlib import Path
from typing import Optional


_PARAMS_DIR = Path.home() / ".litchi_recorder"
_PARAMS_FILE = _PARAMS_DIR / "last_rgb_params.json"

# 需要持久化的RGB参数键
_RGB_PARAM_KEYS = [
    'auto_exposure', 'auto_exposure_priority', 'exposure',
    'gain', 'brightness', 'contrast', 'saturation',
    'auto_white_balance', 'white_balance_temp',
]

CONFIG = {
    # ------------------- 主配置 -------------------
    'PRESET': 'A',              # 预设模式: 'A' 或 'B'
    'OUTPUT_BASE': './recordings', # 输出目录基础路径

    # ------------------- 录制参数 -------------------
    'DURATION': 120,            # 单次录制最大时长(秒)，0=不限制
    'IMU_LEAD_TIME': 1.0,       # IMU 预录制时间(秒)，提前开始采集 IMU 数据

    # ------------------- 提取模式 -------------------
    'AUTO_EXTRACT': False,       # v1=True: 录制后自动提取并删除 HDF5
                                # v2=False: 保留 HDF5，后期手动提取

    # ------------------- 显示与输出 -------------------
    'SHOW_PREVIEW': True,          # 是否显示实时预览窗口
    'SAVE_VIDEO': False,        # v4.1: 不再直接保存视频（录制后可用 verify/ 生成）

    # ------------------- RGB 相机参数 -------------------
    'RGB': {
        # 曝光控制
        'auto_exposure': True,    # 自动曝光: True=自动，False=手动
        'auto_exposure_priority': 0,  # 自动曝光优先级: 0=优先曝光质量，1=优先帧率
        'exposure': 200,    # 手动曝光时间(微秒): 1-10000

        # 图像增强
        'gain': 16,           # 模拟增益: 0-128 (建议16~32，低噪点)
        'brightness': 0,      # 亮度偏移: -64 到 64 (0=默认，负值压暗)
        'contrast': 55,       # 对比度: 0-100 (建议55~65，增强色差边界)
        'saturation': 55,     # 饱和度: 0-100 (建议55~60，色彩更鲜明)

        # 白平衡
        'auto_white_balance': True,  # 自动白平衡: True=自动，False=手动
        'white_balance_temp': 5200,  # 手动白平衡色温(K): 2800-6500 (建议5000~5500)
    },
}

PRESETS = {
    # ------------------- 预设 A: 高精度模式 -------------------
    'A': {
        'name': '高精度模式',
        'rgb':   {'width': 1280, 'height': 800,  'fps': 15},
        'depth': {'width': 848,  'height': 480,  'fps': 15},
        'ir':    {'width': 848,  'height': 480,  'fps': 15},
        'imu':   {'accel_fps': 200, 'gyro_fps': 400},
    },

    # ------------------- 预设 B: 实时模式 -------------------
    'B': {
        'name': '实时模式',
        'rgb':   {'width': 640, 'height': 480, 'fps': 30},
        'depth': {'width': 640, 'height': 480, 'fps': 30},
        'ir':    {'width': 640, 'height': 480, 'fps': 30},
        'imu':   {'accel_fps': 200, 'gyro_fps': 200},
    },
}


def save_rgb_params(rgb_cfg: dict) -> bool:
    """保存RGB参数到JSON文件，下次启动时自动加载"""
    try:
        _PARAMS_DIR.mkdir(parents=True, exist_ok=True)
        params = {k: rgb_cfg.get(k) for k in _RGB_PARAM_KEYS}
        with open(_PARAMS_FILE, 'w', encoding='utf-8') as f:
            json.dump(params, f, indent=2, ensure_ascii=False)
        return True
    except Exception:
        return False


def load_rgb_params() -> Optional[dict]:
    """从JSON文件加载上次保存的RGB参数，不存在则返回None"""
    try:
        if not _PARAMS_FILE.exists():
            return None
        with open(_PARAMS_FILE, 'r', encoding='utf-8') as f:
            params = json.load(f)
        # 只返回有效的键
        return {k: params[k] for k in _RGB_PARAM_KEYS if k in params}
    except Exception:
        return None