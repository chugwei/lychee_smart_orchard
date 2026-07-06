"""
16_window_voting.py
时间窗口投票法 - 修复版
主要修复：
1. Depth 读取后 squeeze（720,1280,1）→（720,1280）
2. 使用 RGB 内参做反投影（YOLO 在 RGB 图上检测）
3. 自动读取 camera_info.json
4. 深度 ROI 内缩 30%，用众数代替中位数
"""

import os
import cv2
import sys
import math
import glob
import time
import json
import numpy as np
import open3d as o3d

from pathlib import Path
from sklearn.cluster import DBSCAN
from collections import defaultdict
from ultralytics import YOLO


# =========================================================
# ⭐ 配置区 - 只需修改这两行
# =========================================================
SCENE_DIR  = r'E:\Myprojects\Litchi\recordings\litchi_A_030'  # 数据集路径，包含 rgb/depth/camera_info.json/CameraTrajectory.txt
MODEL_PATH = r'E:\Myprojects\Litchi\lychee-yolov8m2.pt'  # YOLO 训练好的模型权重路径

# YOLO 检测参数
CONF = 0.5  # 置信度阈值。低于此值的检测框被丢弃。降低可检出更多果实但增加误检，提高则减少误检但可能漏检
IOU = 0.5  # 非极大值抑制(NMS)的IOU阈值。低于此值认为两个框重叠太多需合并。降低保留更多重叠框，提高合并更多

# 同步参数
MAX_SYNC_NS = 50_000_000  # 帧同步时间阈值，单位纳秒(50ms=50000000ns)。IR摄像头30fps间隔约33ms，超过此阈值认为不同步被丢弃
MIN_DEPTH_MM = 200  # 最小有效深度值(毫米)。低于此深度被认为是近处干扰，果实太近会超出清晰范围，应大于此值
MAX_DEPTH_MM = 2500  # 最大有效深度值(毫米)。高于此深度被认为是远处干扰，果实太远难以检测，应小于此值

# 时间窗口参数 - 控制emporal聚合
WINDOW_SIZE = 16  # 时间窗口大小(帧数)。每多少帧一起处理，越大聚合越稳定但精度降低，建议15-50
WINDOW_STRIDE = 8  # 时间窗口步长(帧数)。窗口滑动步长，越小候选点越多结果越精细但计算量大，建议为WINDOW_SIZE的一半

# 窗口内聚类参数
WIN_VOXEL_MM = 5  # 窗口内体素降采样尺寸(毫米)。分割成小立方体取平均，越小精度越高但点越稀疏，建议5-20
WIN_DBSCAN_EPS_MM = 30  # 窗口内DBSCAN聚类距离阈值(毫米)。同一簇内点间最大距离，越大越容易聚成一簇但可能错误合并，建议30-80
WIN_MIN_SAMPLES = 5  # 窗口内最小样本数形成簇。少于此点数被认为是噪声被丢弃，越大越严格但候选点减少，建议2-5
WIN_MAX_CLUSTER_MM = 50  # 单个簇最大尺度(毫米)。超过此值的大簇会被重新分割，越大允许簇越大但可能包含多个果实，建议40-80

# 跨窗口投票参数 - 关键调参项
VOTE_DBSCAN_EPS_MM = 15  # 跨窗口合并距离阈值(毫米)。荔枝直径约30-40mm，偏大以合并漂移。越大容易将不同帧的同一果实合并，但可能错误合并不同果实，建议30-60
VOTE_MIN_VOTES = 10  # 最少投票数。成为最终果实需要的最少候选点数，越大越严格但可能漏检微弱果实，建议3-10

SINGLE_FRUIT_WEIGHT_G = 20.0  # 单个果实预估重量(克)。用于估算总产量，会影响最终重量显示但不影响检测结果


# =========================================================
# 自动读取相机参数
# =========================================================
cam_json = os.path.join(SCENE_DIR, 'camera_info.json')
if os.path.exists(cam_json):
    with open(cam_json, encoding='utf-8') as _f:
        _cam = json.load(_f)

    # ⭐ YOLO 在 RGB 图上检测，depth 已 align 到 RGB，用 RGB 内参反投影
    FX = _cam['color']['fx']  # RGB相机x方向焦距(像素)
    FY = _cam['color']['fy']  # RGB相机y方向焦距(像素)
    CX = _cam['color']['cx']  # RGB相机x方向主点(像素)
    CY = _cam['color']['cy']  # RGB相机y方向主点(像素)

    # RGB-to-IR 外参（Twc 是 IR 位姿，RGB 点需要先转到 IR 坐标系）
    T_COLOR_TO_IR = np.array(_cam.get(
        'T_color_to_ir1', np.eye(4).tolist()))  # 4x4变换矩阵，将RGB坐标转换到IR坐标系

    print(f"[INFO] 相机参数来自 camera_info.json")
    print(f"       RGB: fx={FX:.2f} fy={FY:.2f} "
          f"cx={CX:.2f} cy={CY:.2f}")
    print(f"       T_color_to_ir 平移: "
          f"{np.array(T_COLOR_TO_IR)[:3,3]*1000} mm")
else:
    # 默认值（D455 Preset A）
    FX, FY = 960.0, 960.0
    CX, CY = 640.0, 360.0
    T_COLOR_TO_IR = np.eye(4)
    print(f"[WARN] 未找到 camera_info.json，使用默认参数")
    print(f"       请从 litchi_A_002 复制 camera_info.json")

# 自动查找轨迹文件
TRAJ_PATH = None
for _cand in [
    os.path.join(SCENE_DIR, 'CameraTrajectory.txt'),
    *glob.glob(os.path.join(SCENE_DIR, 'f_litchi_*.txt')),
    *glob.glob(os.path.join(SCENE_DIR, 'f_*.txt')),
]:
    if os.path.exists(_cand):
        TRAJ_PATH = _cand
        break

RGB_DIR   = os.path.join(SCENE_DIR, 'rgb',   'data')
DEPTH_DIR = os.path.join(SCENE_DIR, 'depth', 'data')
OUT_DIR   = os.path.join(SCENE_DIR, 'results_window')


# =========================================================
# 启动检查
# =========================================================
def startup_check():
    ok = True
    if TRAJ_PATH is None:
        print(f"[ERR] 未找到轨迹文件，请先运行 ORB-SLAM3")
        print(f"      WSL2: ~/run_litchi_slam.sh "
              f"{os.path.basename(SCENE_DIR)}")
        print(f"      然后复制到 Windows:")
        name = os.path.basename(SCENE_DIR)
        print(f"      cp ~/ORB_SLAM3/f_{name}.txt "
              f"'/mnt/f/.../recordings/{name}/CameraTrajectory.txt'")
        ok = False
    else:
        print(f"[OK] 轨迹: {os.path.basename(TRAJ_PATH)}")

    for label, folder in [('RGB', RGB_DIR), ('Depth', DEPTH_DIR)]:
        n = len(glob.glob(os.path.join(folder, '*.png')))
        if n == 0:
            print(f"[ERR] {label} 目录为空: {folder}")
            ok = False
        else:
            print(f"[OK] {label}: {n} 张")

    if not os.path.exists(MODEL_PATH):
        print(f"[ERR] 模型不存在: {MODEL_PATH}")
        ok = False
    else:
        print(f"[OK] 模型: {os.path.basename(MODEL_PATH)}")

    if not os.path.exists(cam_json):
        print(f"[WARN] camera_info.json 缺失，反投影精度会降低")
        print(f"       建议：从同相机的数据集复制一份")

    return ok


# =========================================================
# 工具函数
# =========================================================
def P(msg):
    print(msg, flush=True)


def load_trajectory(path):
    traj = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 8:
                continue
            ts = int(float(parts[0]))
            t  = np.array([float(x) for x in parts[1:4]])
            q  = np.array([float(x) for x in parts[4:8]])
            traj[ts] = {'t': t, 'q': q}
    return traj


def quat_to_rotmat(qx, qy, qz, qw):
    n = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
    if n < 1e-12:
        return np.eye(3)
    qx, qy, qz, qw = qx/n, qy/n, qz/n, qw/n
    return np.array([
        [1-2*qy*qy-2*qz*qz, 2*qx*qy-2*qz*qw,   2*qx*qz+2*qy*qw],
        [2*qx*qy+2*qz*qw,   1-2*qx*qx-2*qz*qz, 2*qy*qz-2*qx*qw],
        [2*qx*qz-2*qy*qw,   2*qy*qz+2*qx*qw,   1-2*qx*qx-2*qy*qy]
    ])


def build_Twc(t, q):
    """构建 IR 相机的世���到相机变换矩阵"""
    T = np.eye(4)
    T[:3, :3] = quat_to_rotmat(*q)
    T[:3, 3]  = t
    return T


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
    idx  = np.searchsorted(ts_list, query)
    best = None
    for i in [idx - 1, idx]:
        if 0 <= i < len(ts_list):
            d = abs(int(ts_list[i]) - int(query))
            if d <= max_diff and (best is None or d < best[1]):
                best = (int(ts_list[i]), d)
    return best[0] if best else None


def voxel_downsample(points, voxel_m):
    if len(points) == 0:
        return np.empty((0, 3))
    vox = {}
    for p in points:
        key = tuple(np.floor(p / voxel_m).astype(int))
        if key not in vox:
            vox[key] = [p.copy(), 1]
        else:
            vox[key][0] += p
            vox[key][1] += 1
    return np.array([v[0] / v[1] for v in vox.values()])


def depth_mode(roi, min_mm, max_mm, bin_mm=10):
    """用众数（量化到 bin_mm 精度）代替中位数，更鲁棒"""
    valid = roi[(roi >= min_mm) & (roi <= max_mm)]
    if len(valid) == 0:
        return None
    bins    = (valid // bin_mm).astype(int)
    mode_b  = np.bincount(bins - bins.min()).argmax() + bins.min()
    mask    = (bins == mode_b)
    return float(valid[mask].mean())


# =========================================================
# 第一阶段：逐帧提取世界坐标点
# =========================================================
def extract_all_frame_points(traj, traj_ts, rgb_map, rgb_ts,
                              depth_map, depth_ts, model):
    P("\n[阶段1] 逐帧提取世界坐标点...")

    frame_points = []
    stats = {'frames': 0, 'detected': 0, 'boxes': 0, 'depth_ok': 0}
    t0 = time.time()

    for i, ts in enumerate(traj_ts):
        if i % 100 == 0:
            P(f"  帧 {i:4d}/{len(traj_ts)} | "
              f"检测={stats['detected']:4d} | "
              f"深度OK={stats['depth_ok']:4d} | "
              f"{time.time()-t0:.1f}s")

        stats['frames'] += 1

        rgb_t = nearest_ts(ts, rgb_ts,   MAX_SYNC_NS)
        dep_t = nearest_ts(ts, depth_ts, MAX_SYNC_NS)
        if rgb_t is None or dep_t is None:
            continue

        rgb = cv2.imread(rgb_map[rgb_t])
        dep = cv2.imread(depth_map[dep_t], cv2.IMREAD_UNCHANGED)
        if rgb is None or dep is None:
            continue

        # ⭐ 修复1：squeeze 掉多余维度
        if dep.ndim == 3:
            dep = dep[:, :, 0]
        if dep.ndim != 2:
            continue

        try:
            results = model.predict(
                source=rgb, conf=CONF, iou=IOU, verbose=False)
        except:
            continue

        boxes = results[0].boxes if results else None
        if boxes is None or len(boxes) == 0:
            continue

        stats['detected'] += 1

        # ⭐ Twc 是 IR 相机的位姿（ORB-SLAM3 用 IR cam0 估计）
        Twc_ir = build_Twc(traj[ts]['t'], traj[ts]['q'])

        # ⭐ RGB 到 IR 的变换（从 camera_info.json 读取）
        T_c2ir = T_COLOR_TO_IR  # 将 RGB 相机坐标系的点转到 IR 坐标系

        for box in boxes:
            stats['boxes'] += 1
            xyxy      = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = xyxy.tolist()

            h, w = dep.shape[:2]
            bw, bh = x2 - x1, y2 - y1

            # ⭐ 修复2：内缩 30% 避免边缘深度噪声
            cx1 = int(max(0,     x1 + 0.30 * bw))
            cx2 = int(min(w - 1, x2 - 0.30 * bw))
            cy1 = int(max(0,     y1 + 0.30 * bh))
            cy2 = int(min(h - 1, y2 - 0.30 * bh))

            if cx2 <= cx1 or cy2 <= cy1:
                continue

            roi = dep[cy1:cy2+1, cx1:cx2+1]

            # ⭐ 修复3：用众数代替中位数
            z_mm = depth_mode(roi, MIN_DEPTH_MM, MAX_DEPTH_MM)
            if z_mm is None:
                continue

            stats['depth_ok'] += 1
            z_m = z_mm / 1000.0

            # bbox 中心像素（浮点数精度）
            u = (x1 + x2) / 2.0
            v = (y1 + y2) / 2.0

            # ⭐ 修复4：用 RGB 内参反投影到 RGB 相机坐标系
            Pc_rgb = np.array([
                (u - CX) * z_m / FX,
                (v - CY) * z_m / FY,
                z_m,
                1.0
            ])

            # ⭐ 修复5：先把 RGB 坐标系的点转到 IR 坐标系
            #          再用 IR 相机的 Twc 转到世界坐标系
            Pc_ir = T_c2ir @ Pc_rgb
            Pw    = (Twc_ir @ Pc_ir)[:3]

            frame_points.append((i, Pw))

    P(f"\n  阶段1完成: {stats}")
    P(f"  总提取点数: {len(frame_points)}")
    return frame_points


# =========================================================
# 第二阶段：窗口内聚类
# =========================================================
def window_clustering(frame_points, n_total_frames):
    P(f"\n[阶段2] 窗口内聚类 "
      f"(窗口={WINDOW_SIZE}帧, 步长={WINDOW_STRIDE}帧)")

    pts_by_frame = defaultdict(list)
    for fidx, pt in frame_points:
        pts_by_frame[fidx].append(pt)

    windows, start = [], 0
    while start < n_total_frames:
        end = min(start + WINDOW_SIZE, n_total_frames)
        windows.append((start, end))
        start += WINDOW_STRIDE
        if end >= n_total_frames:
            break

    P(f"  窗口数: {len(windows)}")
    all_candidates = []
    window_stats   = []

    for win_idx, (w_start, w_end) in enumerate(windows):
        win_pts = []
        for fidx in range(w_start, w_end):
            if fidx in pts_by_frame:
                win_pts.extend(pts_by_frame[fidx])

        if len(win_pts) < 3:
            window_stats.append(
                f"  窗口{win_idx:3d} [{w_start:4d}-{w_end:4d}]: "
                f"点数={len(win_pts):4d} → 太少跳过")
            continue

        win_pts  = np.array(win_pts)
        vox_pts  = voxel_downsample(win_pts, WIN_VOXEL_MM / 1000.0)

        if len(vox_pts) < 2:
            continue

        eps_m  = WIN_DBSCAN_EPS_MM / 1000.0
        labels = DBSCAN(eps=eps_m,
                        min_samples=WIN_MIN_SAMPLES).fit_predict(vox_pts)

        win_centers = []
        for lb in sorted(set(labels)):
            if lb == -1:
                continue
            cluster  = vox_pts[labels == lb]
            if len(cluster) < WIN_MIN_SAMPLES:
                continue
            extent   = np.linalg.norm(
                cluster.max(axis=0) - cluster.min(axis=0))
            max_ext  = WIN_MAX_CLUSTER_MM / 1000.0

            if extent > max_ext:
                labels2 = DBSCAN(
                    eps=eps_m * 0.5,
                    min_samples=WIN_MIN_SAMPLES).fit_predict(cluster)
                for lb2 in sorted(set(labels2)):
                    if lb2 == -1:
                        continue
                    sub = cluster[labels2 == lb2]
                    if (np.linalg.norm(sub.max(0) - sub.min(0)) <= max_ext
                            and len(sub) >= WIN_MIN_SAMPLES):
                        win_centers.append(sub.mean(axis=0))
            else:
                win_centers.append(cluster.mean(axis=0))

        all_candidates.extend(win_centers)
        n_db = len(set(labels)) - (1 if -1 in labels else 0)
        window_stats.append(
            f"  窗口{win_idx:3d} [{w_start:4d}-{w_end:4d}]: "
            f"原始={len(win_pts):4d} 体素={len(vox_pts):3d} "
            f"簇={n_db} → 候选={len(win_centers)}")

    P("  (显示前15个和后5个窗口)")
    for s in window_stats[:15]:
        P(s)
    if len(window_stats) > 20:
        P("  ...")
    for s in window_stats[-5:]:
        P(s)

    all_candidates = (np.array(all_candidates)
                      if all_candidates else np.empty((0, 3)))
    P(f"\n  总候选果心数: {len(all_candidates)}")
    return all_candidates


# =========================================================
# 第三阶段：跨窗口投票合并
# =========================================================
def vote_and_merge(candidates):
    P(f"\n[阶段3] 跨窗口投票合并 "
      f"(eps={VOTE_DBSCAN_EPS_MM}mm, 最少投票={VOTE_MIN_VOTES})")

    if len(candidates) == 0:
        P("  无候选果心！")
        return np.empty((0, 3)), []

    labels  = DBSCAN(
        eps=VOTE_DBSCAN_EPS_MM / 1000.0,
        min_samples=VOTE_MIN_VOTES).fit_predict(candidates)

    n_raw   = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int((labels == -1).sum())
    P(f"  DBSCAN: {n_raw} 簇  {n_noise} 噪声")

    final_centers, final_clusters = [], []
    for lb in sorted(set(labels)):
        if lb == -1:
            continue
        cluster = candidates[labels == lb]
        center  = cluster.mean(axis=0)
        final_centers.append(center)
        final_clusters.append(cluster)

        spread = cluster.max(0) - cluster.min(0)
        P(f"  果实: 投票={len(cluster):3d}  "
          f"center=({center[0]:.3f},{center[1]:.3f},{center[2]:.3f})  "
          f"spread=({spread[0]*1000:.1f},{spread[1]*1000:.1f},"
          f"{spread[2]*1000:.1f})mm")

    final_centers = (np.array(final_centers)
                     if final_centers else np.empty((0, 3)))
    return final_centers, final_clusters

# ── 诊断：分析点的分散程度 ──
def diagnose(frame_points, candidates, final_centers, traj, traj_ts):
    P("\n[诊断] 分析点的聚集情况...")

    # 1. 轨迹平滑度
    traj_pos = np.array([traj[ts]['t'] for ts in traj_ts])
    diffs = np.linalg.norm(np.diff(traj_pos, axis=0), axis=1)
    P(f"  轨迹: 帧间位移 均值={diffs.mean()*1000:.1f}mm "
      f"最大={diffs.max()*1000:.1f}mm std={diffs.std()*1000:.1f}mm")
    if diffs.std() > 0.01:
        P(f"  ⚠️ 轨迹抖动大，SLAM位姿估计不稳定")

    # 2. 原始点在Z方向的分布
    all_pts = np.array([fp[1] for fp in frame_points])
    P(f"  原始点范围:")
    P(f"    X: [{all_pts[:,0].min():.3f}, {all_pts[:,0].max():.3f}] "
      f"跨度={all_pts[:,0].ptp():.3f}m")
    P(f"    Y: [{all_pts[:,1].min():.3f}, {all_pts[:,1].max():.3f}] "
      f"跨度={all_pts[:,1].ptp():.3f}m")
    P(f"    Z: [{all_pts[:,2].min():.3f}, {all_pts[:,2].max():.3f}] "
      f"跨度={all_pts[:,2].ptp():.3f}m")

    # 3. 候选果心的最近邻距离
    if len(candidates) > 1:
        from scipy.spatial.distance import pdist
        dists = pdist(candidates)
        P(f"  候选果心最近邻距离: min={dists.min()*1000:.1f}mm "
          f"mean={dists.mean()*1000:.1f}mm")

    # 4. 最终果实的投票数分布
    P(f"  最终果实投票数:")
    for i, c in enumerate(final_centers):
        P(f"    果实{i+1}: 投票={len(c) if hasattr(c, '__len__') else '?'}")

# =========================================================
# 可视化
# =========================================================
def visualize_result(frame_points, candidates, final_centers, traj, traj_ts):
    from open3d.visualization import VisualizerWithKeyCallback
    N = len(final_centers)
    P("\n[可视化] 构建3D场景...")
    P("  按键: 1=原始点  2=候选果心  3=最终果实  0=全部显示  Q=退出")

    # ── 固定元素 ──
    coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)

    cam_pos = np.array([traj[ts]['t'] for ts in traj_ts])
    step = max(1, len(cam_pos) // 300)
    sampled = cam_pos[::step]
    traj_ls = None
    if len(sampled) >= 2:
        traj_ls = o3d.geometry.LineSet()
        traj_ls.points = o3d.utility.Vector3dVector(sampled)
        traj_ls.lines  = o3d.utility.Vector2iVector(
            [[i, i+1] for i in range(len(sampled)-1)])
        traj_ls.paint_uniform_color([0.3, 0.5, 1.0])

    # ── 三组可切换的几何体 ──
    geom_gray = None
    if frame_points:
        pts = np.array([fp[1] for fp in frame_points])[::3]
        geom_gray = o3d.geometry.PointCloud()
        geom_gray.points = o3d.utility.Vector3dVector(pts)
        geom_gray.paint_uniform_color([0.7, 0.7, 0.7])

    geom_yellow = None
    if len(candidates) > 0:
        geom_yellow = o3d.geometry.PointCloud()
        geom_yellow.points = o3d.utility.Vector3dVector(candidates)
        geom_yellow.paint_uniform_color([1.0, 0.8, 0.0])

    geom_spheres = []
    colors_list = [
        [1, 0, 0],    [0, 0.8, 0],  [0, 0.4, 1],  [1, 0.5, 0],
        [0.8, 0, 0.8],[0, 0.8, 0.8],[1, 1, 0],    [1, 0, 0.5],
    ]
    for i, center in enumerate(final_centers):
        color = colors_list[i % len(colors_list)]
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.020)
        sphere.translate(center)
        sphere.paint_uniform_color(color)
        geom_spheres.append(sphere)

    # ── 创建窗口 ──
    vis = VisualizerWithKeyCallback()
    vis.create_window(
        window_name=f"荔枝计数: {N} 颗",
        width=1280, height=720)

    # 添加固定元素（始终显示）
    vis.add_geometry(coord)
    if traj_ls:
        vis.add_geometry(traj_ls)

    # 添加可切换元素（初始全部显示）
    if geom_gray:
        vis.add_geometry(geom_gray)
    if geom_yellow:
        vis.add_geometry(geom_yellow)
    for s in geom_spheres:
        vis.add_geometry(s)

    # 渲染一帧获取初始视角
    vis.poll_events()
    vis.update_renderer()

    # ── 状态 ──
    state = {'gray': True, 'yellow': True, 'spheres': True}

    def apply_state():
        """根据 state 字典，移除/重新添加几何体来控制可见性"""
        # 灰色点
        if geom_gray:
            vis.remove_geometry(geom_gray, False)
            if state['gray']:
                vis.add_geometry(geom_gray, False)

        # 黄色候选
        if geom_yellow:
            vis.remove_geometry(geom_yellow, False)
            if state['yellow']:
                vis.add_geometry(geom_yellow, False)

        # 彩色球
        for s in geom_spheres:
            vis.remove_geometry(s, False)
        if state['spheres']:
            for s in geom_spheres:
                vis.add_geometry(s, False)

        vis.poll_events()
        vis.update_renderer()

    def show_only(key):
        if key == '0':
            state['gray'] = True
            state['yellow'] = True
            state['spheres'] = True
        elif key == '1':
            state['gray'] = True
            state['yellow'] = False
            state['spheres'] = False
        elif key == '2':
            state['gray'] = False
            state['yellow'] = True
            state['spheres'] = False
        elif key == '3':
            state['gray'] = False
            state['yellow'] = False
            state['spheres'] = True
        apply_state()
        mode_names = {
            '0': '全部', '1': '原始点', '2': '候选果心', '3': '最终果实'
        }
        P(f"  → 切换到: {mode_names[key]}")

    # ── 注册按键回调 ──
    vis.register_key_callback(ord('0'), lambda v: show_only('0'))
    vis.register_key_callback(ord('1'), lambda v: show_only('1'))
    vis.register_key_callback(ord('2'), lambda v: show_only('2'))
    vis.register_key_callback(ord('3'), lambda v: show_only('3'))

    # ── 运行 ──
    P("  窗口已打开")
    vis.run()
    vis.destroy_window()




# =========================================================
# 主流程
# =========================================================
def main():
    P("=" * 60)
    P("荔枝 3D 计数 —— 时间窗口投票法")
    P("=" * 60)
    P(f"场景: {SCENE_DIR}")
    P(f"轨迹: {TRAJ_PATH}")
    P(f"输出: {OUT_DIR}")
    P(f"参数: CONF={CONF}  VOTE_EPS={VOTE_DBSCAN_EPS_MM}mm  "
      f"MIN_VOTES={VOTE_MIN_VOTES}")

    P("\n[预检]")
    if not startup_check():
        P("\n❌ 预检失败，请修复后重试")
        return

    os.makedirs(OUT_DIR, exist_ok=True)

    P("\n加载数据...")
    traj      = load_trajectory(TRAJ_PATH)
    traj_ts   = np.array(sorted(traj.keys()), dtype=np.int64)
    rgb_map,  rgb_ts_arr  = load_image_map(RGB_DIR)
    dep_map,  dep_ts_arr  = load_image_map(DEPTH_DIR)
    model     = YOLO(MODEL_PATH)

    P(f"轨迹: {len(traj_ts)} 帧  "
      f"RGB: {len(rgb_ts_arr)} 张  "
      f"深度: {len(dep_ts_arr)} 张")

    # 阶段1
    frame_points = extract_all_frame_points(
        traj, traj_ts, rgb_map, rgb_ts_arr,
        dep_map, dep_ts_arr, model)

    if not frame_points:
        P("❌ 未提取到点，请检查:")
        P("   1. CONF 是否过高（当前 {CONF}，可降低到 0.3）")
        P("   2. 深度范围是否合适（当前 "
          f"{MIN_DEPTH_MM}-{MAX_DEPTH_MM}mm）")
        return

    np.save(os.path.join(OUT_DIR, 'frame_points_raw.npy'),
            np.array([fp[1] for fp in frame_points]))

    # 阶段2
    candidates = window_clustering(frame_points, len(traj_ts))
    if len(candidates) == 0:
        P("❌ 无候选果心")
        return
    np.save(os.path.join(OUT_DIR, 'candidates.npy'), candidates)

    # 阶段3
    final_centers, final_clusters = vote_and_merge(candidates)

    N = len(final_centers)
    W = N * SINGLE_FRUIT_WEIGHT_G

    P("\n" + "=" * 60)
    P("最终结果")
    P("=" * 60)
    P(f"检测果实数: {N}")
    P(f"预估产量:   {W:.1f} g  ({W/1000:.3f} kg)")

    if N > 0:
        P(f"\n果实位置:")
        for i, center in enumerate(final_centers):
            votes = len(final_clusters[i]) if i < len(final_clusters) else 0
            P(f"  果实{i+1:3d}: "
              f"({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f})  "
              f"投票={votes}")
        np.savetxt(os.path.join(OUT_DIR, 'final_centers.txt'),
                   final_centers, fmt='%.6f')

    # 保存汇总
    with open(os.path.join(OUT_DIR, 'summary.txt'), 'w',
              encoding='utf-8') as f:
        f.write(f"方法: 时间窗口投票法\n")
        f.write(f"场景: {SCENE_DIR}\n")
        f.write(f"轨迹: {TRAJ_PATH}\n")
        f.write(f"相机内参: fx={FX:.3f} fy={FY:.3f} "
                f"cx={CX:.3f} cy={CY:.3f}\n")
        f.write(f"果实数: {N}\n")
        f.write(f"产量: {W:.1f} g\n")
        f.write(f"CONF={CONF}  VOTE_EPS={VOTE_DBSCAN_EPS_MM}mm  "
                f"MIN_VOTES={VOTE_MIN_VOTES}\n")
        f.write(f"总帧数: {len(traj_ts)}\n")
        f.write(f"总提取点: {len(frame_points)}\n")
        f.write(f"候选果心: {len(candidates)}\n")
        for i, center in enumerate(final_centers):
            votes = len(final_clusters[i]) if i < len(final_clusters) else 0
            f.write(f"果实{i+1}: {center.tolist()}  votes={votes}\n")

    P(f"\n结果已保存: {OUT_DIR}")

    visualize_result(frame_points, candidates, final_centers, traj, traj_ts)
    P("\n=== 完成 ===")


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
    P("\n按回车退出...")
    input()