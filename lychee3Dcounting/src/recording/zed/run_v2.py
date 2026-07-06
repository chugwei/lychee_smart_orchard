"""
荔枝计数系统 - ZED2 录制器 v2.0
录制完成后仅保存 HDF5/SVO，不自动提取
稍后使用 extract.py 手动提取

Usage:
  python run_v2.py
  python -m recorder_zed.run_v2
"""

import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def main():
    from recorder_zed.recorder_v2 import main as pkg_main
    pkg_main()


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
