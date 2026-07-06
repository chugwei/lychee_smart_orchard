"""
荔枝计数系统 - 工具函数模块 (ZED2)
"""

from pathlib import Path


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
