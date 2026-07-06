"""
把绕树一圈的帧投影到一个圆柱面上
适用于：相机大致在同一高度水平环绕
"""

import cv2
import numpy as np
import math
import json
import glob
import os
from pathlib import Path


# =========================================================
# 配置
# =========================================================
SCENE_DIR = r'E:\Myprojects\Litchi\recordings\litchi_A_030'

# 全景图参数
PAN_WIDTH = 4096       # 全景图宽度（像素）
PAN_HEIGHT = 1024      # 全景图高度（像素）
FOV_H = 90             # 每帧的水平视场角（度）
FOV_V = 65             # 每帧的垂直视场角（度）


# =========================================================
# 工具函数
# =========================================================
def load_trajectory(path):
    traj = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 8:
                continue
            ts = int(float(parts[0]))
            t = np.array([float(x) for x in parts[1:4]])
            q = np.array([float(x) for x in parts[4:8]])
            traj[ts] = {'t': t, 'q': q}
    return traj


def quat_to_rotmat(qx, qy, qz, qw):
    n = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
    if n < 1e-12:
        return np.eye(3)
    qx, qy, qz, qw = qx/n, qy/n, qz/n, qw/n
    return np.array([
        [1-2*qy*qy-2*qz*qz, 2*qx*qy-2*qz*qw, 2*qx*qz+2*qy*qw],
        [2*qx*qy+2*qz*qw, 1-2*qx*qx-2*qz*qz, 2*qy*qz-2*qx*qw],
        [2*qx*qz-2*qy*qw, 2*qy*qz+2*qx*qw, 1-2*qx*qx-2*qy*qy]
    ])


def load_image_map(folder):
    mapping = {}
    for fp in glob.glob(os.path.join(folder, '*.png')):
        try:
            mapping[int(Path(fp).stem)] = fp
        except:
            pass
    arr = np.array(sorted(mapping.keys()), dtype=np.int64)
    return mapping, arr


def nearest_ts(query, ts_list, max_diff=50_000_000):
    idx = np.searchsorted(ts_list, query)
    best = None
    for i in [idx - 1, idx]:
        if 0 <= i < len(ts_list):
            d = abs(int(ts_list[i]) - int(query))
            if d <= max_diff and (best is None or d < best[1]):
                best = (int(ts_list[i]), d)
    return best[0] if best else None


# =========================================================
# 主逻辑：拼接全景图
# =========================================================
def main():
    print("=" * 60)
    print("SLAM轨迹 + RGB帧 → 圆柱全景图")
    print("=" * 60)

    # 加载
    cam_json = os.path.join(SCENE_DIR, 'camera_info.json')
    with open(cam_json, encoding='utf-8') as f:
        cam = json.load(f)
    FX = cam['color']['fx']
    FY = cam['color']['fy']
    CX = cam['color']['cx']
    CY = cam['color']['cy']

    traj_path = None
    for cand in [
        os.path.join(SCENE_DIR, 'CameraTrajectory.txt'),
        *glob.glob(os.path.join(SCENE_DIR, 'f_litchi_*.txt')),
    ]:
        if os.path.exists(cand):
            traj_path = cand
            break

    traj = load_trajectory(traj_path)
    traj_ts = np.array(sorted(traj.keys()), dtype=np.int64)
    rgb_map, rgb_ts = load_image_map(
        os.path.join(SCENE_DIR, 'rgb', 'data'))

    print(f"轨迹: {len(traj_ts)} 帧  RGB: {len(rgb_ts)} 张")

    # 计算轨迹中心（树的位置近似）
    cam_positions = np.array([traj[ts]['t'] for ts in traj_ts])
    tree_center = cam_positions.mean(axis=0)
    print(f"轨迹中心: {tree_center}")

    # 创建全景图
    panorama = np.zeros((PAN_HEIGHT, PAN_WIDTH, 3), dtype=np.float64)
    weight_map = np.zeros((PAN_HEIGHT, PAN_WIDTH), dtype=np.float64)

    # 每帧投影到圆柱面
    count = 0
    for i, ts in enumerate(traj_ts):
        if i % 50 == 0:
            print(f"  处理帧 {i}/{len(traj_ts)}")

        rgb_t = nearest_ts(ts, rgb_ts, 50_000_000)
        if rgb_t is None:
            continue

        rgb = cv2.imread(rgb_map[rgb_t])
        if rgb is None:
            continue

        img_h, img_w = rgb.shape[:2]
        cam_pos = traj[ts]['t']

        # 相机朝向树中心的方向
        to_tree = tree_center - cam_pos
        to_tree[2] = 0  # 只看水平方向
        if np.linalg.norm(to_tree) < 0.01:
            continue
        to_tree = to_tree / np.linalg.norm(to_tree)

        # 相机的朝向角（相对于世界坐标系）
        cam_yaw = math.atan2(to_tree[1], to_tree[0])

        # 对图像每个像素计算全景图中的位置
        for v_px in range(0, img_h, 2):  # 步长2加速
            for u_px in range(0, img_w, 2):
                # 像素 → 相机坐标系方向
                dx = (u_px - CX) / FX
                dy = (v_px - CY) / FY
                dz = 1.0

                # 转到世界坐标系的水平角度
                world_angle = cam_yaw + math.atan2(dx, dz)

                # 映射到全景图列
                pan_col = int((world_angle / (2 * math.pi) + 0.5)
                              * PAN_WIDTH) % PAN_WIDTH

                # 垂直角度
                vert_angle = math.atan2(dy, math.sqrt(dx*dx + dz*dz))
                pan_row = int(PAN_HEIGHT / 2
                              - vert_angle / math.radians(FOV_V)
                              * PAN_HEIGHT / 2)

                if 0 <= pan_row < PAN_HEIGHT and 0 <= pan_col < PAN_WIDTH:
                    # 高斯权重（中心权重高，边缘权重低）
                    cu = (u_px - img_w/2) / (img_w/2)
                    cv = (v_px - img_h/2) / (img_h/2)
                    w = math.exp(-2 * (cu*cu + cv*cv))

                    panorama[pan_row, pan_col] += rgb[v_px, u_px] * w
                    weight_map[pan_row, pan_col] += w

        count += 1

    # 归一化
    mask = weight_map > 0
    for c in range(3):
        panorama[:, :, c][mask] /= weight_map[mask]
    panorama = panorama.astype(np.uint8)

    # 保存
    out_dir = os.path.join(SCENE_DIR, 'panorama')
    os.makedirs(out_dir, exist_ok=True)

    pano_path = os.path.join(out_dir, 'panorama.png')
    cv2.imwrite(pano_path, panorama)
    print(f"\n全景图已保存: {pano_path}")
    print(f"尺寸: {PAN_WIDTH}x{PAN_HEIGHT}")
    print(f"使用帧数: {count}")

    # 保存权重图（用于判断哪些区域有数据）
    weight_path = os.path.join(out_dir, 'weight_map.png')
    weight_norm = (weight_map / weight_map.max() * 255).astype(np.uint8)
    cv2.imwrite(weight_path, weight_norm)
    print(f"权重图: {weight_path}")

    print(f"\n注意: 圆柱投影有畸变，果实形状会被拉伸")
    print(f"      建议在全景图上做YOLO检测后，用3D信息去重")


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
    input("\n按回车退出...")
