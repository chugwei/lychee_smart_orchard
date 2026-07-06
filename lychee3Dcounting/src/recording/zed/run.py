"""
荔枝计数系统 - ZED2 录制器 v1.0
独立运行入口（非包模式）
"""

import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def main():
    from recorder_zed.recorder import main as pkg_main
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
