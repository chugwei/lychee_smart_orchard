import os
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True)
    args = parser.parse_args()

    root = args.data
    cam0 = os.path.join(root, 'mav0', 'cam0', 'data')
    cam1 = os.path.join(root, 'mav0', 'cam1', 'data')
    ts_file = os.path.join(root, 'timestamps.txt')
    yaml_file = os.path.join(root, 'D455_A_StereoInertial.yaml')

    ok = True

    if not os.path.exists(cam0):
        print(f'❌ 缺少目录: {cam0}')
        ok = False
    if not os.path.exists(cam1):
        print(f'❌ 缺少目录: {cam1}')
        ok = False
    if not os.path.exists(ts_file):
        print(f'❌ 缺少文件: {ts_file}')
        ok = False
    if not os.path.exists(yaml_file):
        print(f'❌ 缺少文件: {yaml_file}')
        ok = False

    if not ok:
        return

    cam0_files = sorted([f for f in os.listdir(cam0) if f.endswith('.png')])
    cam1_files = sorted([f for f in os.listdir(cam1) if f.endswith('.png')])

    with open(ts_file, 'r', encoding='utf-8') as f:
        ts = [line.strip() for line in f if line.strip()]

    print(f'cam0: {len(cam0_files)}')
    print(f'cam1: {len(cam1_files)}')
    print(f'timestamps: {len(ts)}')

    if len(cam0_files) != len(cam1_files):
        print('❌ cam0/cam1 数量不一致')
        ok = False

    if len(cam0_files) != len(ts):
        print('❌ timestamps 与 cam0 数量不一致')
        ok = False

    cam0_stems = [os.path.splitext(f)[0] for f in cam0_files]
    cam1_stems = [os.path.splitext(f)[0] for f in cam1_files]

    if cam0_stems != cam1_stems:
        print('❌ cam0 与 cam1 文件名不一致')
        ok = False

    if cam0_stems[:len(ts)] != ts[:len(cam0_stems)]:
        print('⚠ timestamps 与图像文件名不完全一致')

    if ok:
        print('✅ 数据集结构检查通过')

if __name__ == '__main__':
    main()