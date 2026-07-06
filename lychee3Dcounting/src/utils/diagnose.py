"""
诊断脚本：检查录制数据的时间戳和特征匹配情况
用法: python diagnose.py /path/to/litchi_A_023
"""

import sys
import numpy as np
from pathlib import Path
import cv2


def diagnose(dataset_dir):
    ds = Path(dataset_dir)

    print("=" * 60)
    print(f"  诊断数据集: {ds.name}")
    print("=" * 60)

    # ----------------------------------------------------------------
    # 1. 时间戳检查
    # ----------------------------------------------------------------
    print("\n[1] 时间戳检查")

    # 图像时间戳
    ts_file = ds / 'timestamps.txt'
    if ts_file.exists():
        img_ts = np.loadtxt(ts_file, dtype=np.int64)
        print(f"  图像: {len(img_ts)} 帧")
        print(f"    范围: {img_ts[0]} ~ {img_ts[-1]}")
        print(f"    时长: {(img_ts[-1] - img_ts[0]) / 1e9:.3f}s")

        # 帧间隔
        diffs = np.diff(img_ts)
        print(f"    帧间隔: 平均={np.mean(diffs)/1e6:.2f}ms  "
              f"最小={np.min(diffs)/1e6:.2f}ms  "
              f"最大={np.max(diffs)/1e6:.2f}ms")

        # 判断单位
        avg_diff_s = np.mean(diffs) / 1e9
        if avg_diff_s > 1.0:
            print(f"    ⚠️ 帧间隔 {avg_diff_s:.1f}s — 时间戳单位可能不对！")
        elif avg_diff_s < 0.01:
            print(f"    ⚠️ 帧间隔 {avg_diff_s*1000:.1f}ms — 可能是毫秒不是纳秒")
        else:
            print(f"    ✅ 帧间隔 {avg_diff_s*1000:.1f}ms — 正常")
    else:
        print("  ❌ timestamps.txt 不存在")
        img_ts = None

    # IMU 时间戳
    imu_file = ds / 'mav0' / 'imu0' / 'data.csv'
    if imu_file.exists():
        imu_lines = open(imu_file).readlines()
        data_lines = [l for l in imu_lines if not l.startswith('#')]
        imu_ts = np.array([int(l.split(',')[0]) for l in data_lines])
        print(f"\n  IMU: {len(imu_ts)} 条")
        print(f"    范围: {imu_ts[0]} ~ {imu_ts[-1]}")
        print(f"    时长: {(imu_ts[-1] - imu_ts[0]) / 1e9:.3f}s")

        imu_diffs = np.diff(imu_ts)
        print(f"    间隔: 平均={np.mean(imu_diffs)/1e6:.2f}ms  "
              f"频率={1e9/np.mean(imu_diffs):.0f}Hz")

        # 判断单位
        avg_imu_diff_s = np.mean(imu_diffs) / 1e9
        if avg_imu_diff_s > 0.1:
            print(f"    ⚠️ IMU间隔 {avg_imu_diff_s*1000:.1f}ms — 单位可能不对！")
        elif avg_imu_diff_s < 0.0001:
            print(f"    ⚠️ IMU间隔 {avg_imu_diff_s*1e6:.1f}us — 可能是微秒不是纳秒")
        else:
            print(f"    ✅ IMU间隔 {avg_imu_diff_s*1e6:.1f}us — 正常")
    else:
        print("  ❌ imu0/data.csv 不存在")
        imu_ts = None

    # 时间戳对齐检查
    if img_ts is not None and imu_ts is not None:
        print(f"\n  对齐检查:")
        print(f"    图像起始: {img_ts[0]}")
        print(f"    IMU 起始: {imu_ts[0]}")

        if imu_ts[0] > img_ts[0]:
            print(f"    ⚠️ IMU 晚于图像起始 {(imu_ts[0]-img_ts[0])/1e6:.1f}ms")
        else:
            print(f"    ✅ IMU 早于图像起始 {(img_ts[0]-imu_ts[0])/1e6:.1f}ms")

        if imu_ts[-1] < img_ts[-1]:
            print(f"    ⚠️ IMU 早于图像结束 {(img_ts[-1]-imu_ts[-1])/1e6:.1f}ms")
        else:
            print(f"    ✅ IMU 覆盖至图像结束")

        # 每帧 IMU 数量
        imu_per_frame = []
        for i in range(min(100, len(img_ts))):
            if i == 0:
                mask = imu_ts <= img_ts[i]
            else:
                mask = (imu_ts > img_ts[i-1]) & (imu_ts <= img_ts[i])
            imu_per_frame.append(np.sum(mask))

        imu_per_frame = np.array(imu_per_frame)
        print(f"    每帧IMU (前100帧): 平均={np.mean(imu_per_frame):.1f}  "
              f"最少={np.min(imu_per_frame)}  最多={np.max(imu_per_frame)}")

        if np.min(imu_per_frame) == 0:
            zero_frames = np.where(imu_per_frame == 0)[0]
            print(f"    ❌ {len(zero_frames)} 帧没有IMU数据! 帧号: {zero_frames[:10]}")
        else:
            print(f"    ✅ 所有帧都有IMU数据")

    # ----------------------------------------------------------------
    # 2. 特征匹配检查
    # ----------------------------------------------------------------
    print("\n[2] 特征匹配检查 (ORB)")

    cam0_dir = ds / 'mav0' / 'cam0' / 'data'
    cam1_dir = ds / 'mav0' / 'cam1' / 'data'

    if not cam0_dir.exists():
        print("  ❌ cam0/data 不存在")
        return

    images = sorted(cam0_dir.glob('*.png'))
    print(f"  图像数量: {len(images)}")

    if len(images) < 2:
        print("  ❌ 图像不足")
        return

    # ORB 检测器（与 SLAM3 一致的参数）
    orb = cv2.ORB_create(
        nfeatures=1200,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=19,
        firstLevel=0,
        WTA_K=2,
        patchSize=31,
        fastThreshold=20
    )

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    # 检查连续帧之间的匹配
    sample_indices = list(range(0, min(len(images), 200), 10))
    match_ratios = []
    kp_counts = []

    for i in range(len(sample_indices) - 1):
        idx_a = sample_indices[i]
        idx_b = sample_indices[i + 1]

        img_a = cv2.imread(str(images[idx_a]), cv2.IMREAD_GRAYSCALE)
        img_b = cv2.imread(str(images[idx_b]), cv2.IMREAD_GRAYSCALE)

        if img_a is None or img_b is None:
            continue

        kp_a, des_a = orb.detectAndCompute(img_a, None)
        kp_b, des_b = orb.detectAndCompute(img_b, None)

        kp_counts.append(len(kp_a))

        if des_a is None or des_b is None or len(des_a) < 10 or len(des_b) < 10:
            match_ratios.append(0.0)
            continue

        matches = bf.match(des_a, des_b)
        good = [m for m in matches if m.distance < 50]

        ratio = len(good) / max(len(kp_a), 1)
        match_ratios.append(ratio)

    kp_counts = np.array(kp_counts)
    match_ratios = np.array(match_ratios)

    print(f"  ORB 特征点: 平均={np.mean(kp_counts):.0f}  "
          f"最少={np.min(kp_counts)}  最多={np.max(kp_counts)}")
    print(f"  帧间匹配率: 平均={np.mean(match_ratios)*100:.1f}%  "
          f"最低={np.min(match_ratios)*100:.1f}%")

    if np.mean(kp_counts) < 300:
        print(f"  ⚠️ 特征点偏少，建议降低 minThFAST 或增大 nFeatures")
    else:
        print(f"  ✅ 特征点数量正常")

    if np.mean(match_ratios) < 0.15:
        print(f"  ❌ 匹配率极低！场景纹理过于重复或运动过大")
        print(f"     建议: 降低相机移动速度 / 增加光照 / 调整拍摄距离")
    elif np.mean(match_ratios) < 0.30:
        print(f"  ⚠️ 匹配率偏低，可能导致跟踪不稳定")
    else:
        print(f"  ✅ 匹配率正常")

    # ----------------------------------------------------------------
    # 3. 立体匹配检查
    # ----------------------------------------------------------------
    print("\n[3] 立体匹配检查 (cam0 vs cam1)")

    if cam1_dir.exists():
        cam1_images = sorted(cam1_dir.glob('*.png'))
        if len(cam1_images) >= len(images):
            stereo_ratios = []
            for i in sample_indices[:20]:
                img_l = cv2.imread(str(images[i]), cv2.IMREAD_GRAYSCALE)
                img_r = cv2.imread(str(cam1_images[i]), cv2.IMREAD_GRAYSCALE)

                if img_l is None or img_r is None:
                    continue

                kp_l, des_l = orb.detectAndCompute(img_l, None)
                kp_r, des_r = orb.detectAndCompute(img_r, None)

                if des_l is None or des_r is None:
                    continue

                matches = bf.match(des_l, des_r)
                good = [m for m in matches if m.distance < 50]
                ratio = len(good) / max(len(kp_l), 1)
                stereo_ratios.append(ratio)

            if stereo_ratios:
                stereo_ratios = np.array(stereo_ratios)
                print(f"  立体匹配率: 平均={np.mean(stereo_ratios)*100:.1f}%  "
                      f"最低={np.min(stereo_ratios)*100:.1f}%")

                if np.mean(stereo_ratios) < 0.10:
                    print(f"  ❌ 立体匹配率极低！左右相机可能没有重叠区域")
                else:
                    print(f"  ✅ 立体匹配正常")

    # ----------------------------------------------------------------
    # 总结
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  诊断总结")
    print("=" * 60)

    issues = []

    if img_ts is not None:
        avg_diff_s = np.mean(np.diff(img_ts)) / 1e9
        if avg_diff_s > 1.0 or avg_diff_s < 0.005:
            issues.append("时间戳单位可能不正确")

    if imu_ts is not None and img_ts is not None:
        if np.min(imu_per_frame) == 0:
            issues.append("部分图像帧没有对应的IMU数据")

    if len(match_ratios) > 0 and np.mean(match_ratios) < 0.15:
        issues.append("帧间特征匹配率过低")

    if len(kp_counts) > 0 and np.mean(kp_counts) < 300:
        issues.append("特征点数量不足")

    if issues:
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
    else:
        print("  ✅ 未发现明显问题")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("用法: python diagnose.py <数据集目录>")
        sys.exit(1)
    diagnose(sys.argv[1])
