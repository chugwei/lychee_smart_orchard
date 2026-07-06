"""
荔枝计数系统 - D455 录制器 v4.2
独立运行入口（非包模式）

子命令:
  record             录制（默认）
  extract <h5_path>  从 HDF5 文件提取帧
"""

import sys
import os

# If we add `recorder/` itself, Python may import `recorder.py` as a module,
# breaking package-relative imports like `.config`.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _setup_win_utf8():
    if sys.platform == 'win32':
        try:
            import codecs
            sys.stdout = codecs.getwriter('utf-8')(
                sys.stdout.buffer, 'strict')
            sys.stderr = codecs.getwriter('utf-8')(
                sys.stderr.buffer, 'strict')
        except:
            pass


def main():
    _setup_win_utf8()

    if len(sys.argv) >= 2 and sys.argv[1] in ('extract', 'e'):
        from recorder.hdf5 import main as extract_main
        sys.argv.pop(1)
        sys.exit(extract_main())

    from recorder.recorder import main as record_main
    record_main()


if __name__ == '__main__':
    main()
# Make sure the project root (parent of `recorder/`) is on sys.path.