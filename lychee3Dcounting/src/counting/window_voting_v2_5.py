"""
25_window_voting_v2.py
时间窗口投票法 v2 —— 置信度加权 + bbox宽度过滤
基于16_window_voting.py改进
"""

import os
import cv2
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
# 配置区
# =========================================================
SCENE_DIR  = r'E:\Myprojects\Litchi\recordings\litchi_A_035'
MODEL_PATH = r'E:\Myprojects\Litchi\lychee-yolov8m2.pt'

# YOLO检测参数
CONF = 0.5
IOU = 0.5

# 同步参数
MAX_SYNC_NS = 50_000_000
MIN_DEPTH_MM = 200
MAX_DEPTH_MM = 2500

# ⭐ bbox宽度过滤参数
FRUIT_MIN_DIAMETER_M = 0.020   # 荔枝最小直径20mm
FRUIT_MAX_DIAMETER_M = 0.055   # 荔枝最大直径55mm（含枝叶）
BBOX_MIN_FACTOR = 0.6          # bbox宽度 < 预期最小值×此系数 → 过滤
BBOX_MAX_FACTOR = 1.5          # bbox宽度 > 预期最大值×此系数 → 过滤

# ⭐ 边缘过滤参数
EDGE_MARGIN_PCT = 0.25          # 边缘裁剪比例(0.25=保留中心50%)，即从各边裁剪掉此百分比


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
# 相机参数
# =========================================================
cam_json = os.path.join(SCENE_DIR, 'camera_info.json')
if os.path.exists(cam_json):
    with open(cam_json, encoding='utf-8') as _f:
        _cam = json.load(_f)
    FX = _cam['color']['fx']
    FY = _cam['color']['fy']
    CX = _cam['color']['cx']
    CY = _cam['color']['cy']
    T_COLOR_TO_IR = np.array(_cam.get(
        'T_color_to_ir1', np.eye(4).tolist()))
    print(f"[INFO] 相机参数来自 camera_info.json")
    print(f"       RGB: fx={FX:.2f} fy={FY:.2f} "
          f"cx={CX:.2f} cy={CY:.2f}")
else:
    FX, FY = 960.0, 960.0
    CX, CY = 640.0, 360.0
    T_COLOR_TO_IR = np.eye(4)
    print(f"[WARN] 未找到 camera_info.json，使用默认参数")

TRAJ_PATH = None
for _cand in [
    os.path.join(SCENE_DIR, 'CameraTrajectory.txt'),
    *glob.glob(os.path.join(SCENE_DIR, 'f_litchi_*.txt')),
    *glob.glob(os.path.join(SCENE_DIR, 'f_*.txt')),
]:
    if os.path.exists(_cand):
        TRAJ_PATH = _cand
        break

RGB_DIR   = os.path.join(SCENE_DIR, 'rgb', 'data')
DEPTH_DIR = os.path.join(SCENE_DIR, 'depth', 'data')
OUT_DIR   = os.path.join(SCENE_DIR, 'results_window_v2.5')


# =========================================================
# 启动检查
# =========================================================
def startup_check():
    ok = True
    if TRAJ_PATH is None:
        print(f"[ERR] 未找到轨迹文件")
        ok = False
    else:
        print(f"[OK] 轨迹: {os.path.basename(TRAJ_PATH)}")

    for label, folder in [('RGB', RGB_DIR), ('Depth', DEPTH_DIR)]:
        n = len(glob.glob(os.path.join(folder, '*.png')))
        if n == 0:
            print(f"[ERR] {label} 目录为空")
            ok = False
        else:
            print(f"[OK] {label}: {n} 张")

    if not os.path.exists(MODEL_PATH):
        print(f"[ERR] 模型不存在: {MODEL_PATH}")
        ok = False
    else:
        print(f"[OK] 模型: {os.path.basename(MODEL_PATH)}")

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
    valid = roi[(roi >= min_mm) & (roi <= max_mm)]
    if len(valid) == 0:
        return None
    bins   = (valid // bin_mm).astype(int)
    mode_b = np.bincount(bins - bins.min()).argmax() + bins.min()
    mask   = (bins == mode_b)
    return float(valid[mask].mean())


# =========================================================
# ⭐ 加权质心计算
# =========================================================
def weighted_centroid(points, weights=None):
    """计算加权质心，weights=None时退化为普通均值"""
    if weights is None or len(weights) == 0:
        return points.mean(axis=0)
    w = np.array(weights, dtype=np.float64)
    w = w / w.sum()  # 归一化
    return np.average(points, axis=0, weights=w)


# =========================================================
# 第一阶段：逐帧提取（加入置信度 + bbox宽度过滤）
# =========================================================
def extract_all_frame_points(traj, traj_ts, rgb_map, rgb_ts,
                              depth_map, depth_ts, model):
    P("\n[阶段1] 逐帧提取世界坐标点")
    P(f"  bbox宽度过滤: 直径{FRUIT_MIN_DIAMETER_M*1000:.0f}-"
      f"{FRUIT_MAX_DIAMETER_M*1000:.0f}mm")
    P(f"  边缘过滤: 保留中心{int((1-2*EDGE_MARGIN_PCT)*100)}%")

    # ⭐ 每个点带置信度
    frame_points = []      # (frame_idx, 3D坐标, 置信度)
    stats = {'frames': 0, 'detected': 0, 'boxes': 0,
             'bbox_filtered': 0, 'edge_filtered': 0, 'depth_ok': 0}

    t0 = time.time()

    for i, ts in enumerate(traj_ts):
        if i % 100 == 0:
            P(f"  帧 {i:4d}/{len(traj_ts)} | "
              f"检测={stats['detected']:4d} | "
              f"深度OK={stats['depth_ok']:4d} | "
              f"bbox过滤={stats['bbox_filtered']:3d} | "
              f"边缘过滤={stats['edge_filtered']:3d} | "
              f"{time.time()-t0:.1f}s")

        stats['frames'] += 1

        rgb_t = nearest_ts(ts, rgb_ts, MAX_SYNC_NS)
        dep_t = nearest_ts(ts, depth_ts, MAX_SYNC_NS)
        if rgb_t is None or dep_t is None:
            continue

        rgb = cv2.imread(rgb_map[rgb_t])
        dep = cv2.imread(depth_map[dep_t], cv2.IMREAD_UNCHANGED)
        if rgb is None or dep is None:
            continue

        if dep.ndim == 3:
            dep = dep[:, :, 0]
        if dep.ndim != 2:
            continue

        h, w = dep.shape[:2]

        # ⭐ 计算中心ROI区域
        roi_x1 = int(w * EDGE_MARGIN_PCT)
        roi_x2 = int(w * (1 - EDGE_MARGIN_PCT))
        roi_y1 = int(h * EDGE_MARGIN_PCT)
        roi_y2 = int(h * (1 - EDGE_MARGIN_PCT))

        try:
            results = model.predict(
                source=rgb, conf=CONF, iou=IOU, verbose=False)
        except:
            continue

        boxes = results[0].boxes if results else None
        if boxes is None or len(boxes) == 0:
            continue

        stats['detected'] += 1
        Twc_ir = build_Twc(traj[ts]['t'], traj[ts]['q'])
        T_c2ir = T_COLOR_TO_IR

        for box in boxes:
            stats['boxes'] += 1

            xyxy = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = xyxy.tolist()
            conf = float(box.conf[0])

            bw, bh = x2 - x1, y2 - y1

            # ⭐ 边缘过滤：检测框必须完全落在中心ROI内
            if x1 < roi_x1 or y1 < roi_y1 or x2 > roi_x2 or y2 > roi_y2:
                stats['edge_filtered'] += 1
                continue

            # ⭐ 先取ROI深度（用于bbox宽度验证）
            cx1 = int(max(0, x1 + 0.30 * bw))
            cx2 = int(min(w - 1, x2 - 0.30 * bw))
            cy1 = int(max(0, y1 + 0.30 * bh))
            cy2 = int(min(h - 1, y2 - 0.30 * bh))

            if cx2 <= cx1 or cy2 <= cy1:
                continue

            roi = dep[cy1:cy2+1, cx1:cx2+1]
            z_mm = depth_mode(roi, MIN_DEPTH_MM, MAX_DEPTH_MM)
            if z_mm is None:
                continue

            z_m = z_mm / 1000.0

            # ⭐ bbox宽度过滤
            pixel_width = bw
            expected_min_px = FX * FRUIT_MIN_DIAMETER_M / z_m
            expected_max_px = FX * FRUIT_MAX_DIAMETER_M / z_m

            if pixel_width < expected_min_px * BBOX_MIN_FACTOR:
                stats['bbox_filtered'] += 1
                continue
            if pixel_width > expected_max_px * BBOX_MAX_FACTOR:
                stats['bbox_filtered'] += 1
                continue

            stats['depth_ok'] += 1

            u = (x1 + x2) / 2.0
            v = (y1 + y2) / 2.0

            Pc_rgb = np.array([
                (u - CX) * z_m / FX,
                (v - CY) * z_m / FY,
                z_m, 1.0
            ])

            Pc_ir = T_c2ir @ Pc_rgb
            Pw = (Twc_ir @ Pc_ir)[:3]

            # ⭐ 保存 (帧索引, 3D坐标, 置信度)
            frame_points.append((i, Pw, conf))

    P(f"\n  阶段1完成: {stats}")
    P(f"  总提取点数: {len(frame_points)}")
    return frame_points


# =========================================================
# 第二阶段：窗口内聚类（置信度加权质心）
# =========================================================
def window_clustering(frame_points, n_total_frames):
    P(f"\n[阶段2] 窗口内聚类 "
      f"(窗口={WINDOW_SIZE}帧, 步长={WINDOW_STRIDE}帧)")
    P(f"  ⭐ 置信度加权质心")

    # 按帧分组
    pts_by_frame = defaultdict(list)
    conf_by_frame = defaultdict(list)
    for fidx, pt, conf in frame_points:
        pts_by_frame[fidx].append(pt)
        conf_by_frame[fidx].append(conf)

    windows, start = [], 0
    while start < n_total_frames:
        end = min(start + WINDOW_SIZE, n_total_frames)
        windows.append((start, end))
        start += WINDOW_STRIDE
        if end >= n_total_frames:
            break

    P(f"  窗口数: {len(windows)}")
    all_candidates = []
    all_candidate_confs = []  # ⭐ 每个候选的平均置信度
    window_stats = []

    for win_idx, (w_start, w_end) in enumerate(windows):
        win_pts = []
        win_confs = []
        for fidx in range(w_start, w_end):
            if fidx in pts_by_frame:
                win_pts.extend(pts_by_frame[fidx])
                win_confs.extend(conf_by_frame[fidx])

        if len(win_pts) < 3:
            window_stats.append(
                f"  窗口{win_idx:3d} [{w_start:4d}-{w_end:4d}]: "
                f"点数={len(win_pts):4d} → 太少跳过")
            continue

        win_pts = np.array(win_pts)
        win_confs = np.array(win_confs)
        vox_pts = voxel_downsample(win_pts, WIN_VOXEL_MM / 1000.0)

        if len(vox_pts) < 2:
            continue

        eps_m = WIN_DBSCAN_EPS_MM / 1000.0
        labels = DBSCAN(eps=eps_m,
                        min_samples=WIN_MIN_SAMPLES).fit_predict(vox_pts)

        win_centers = []
        win_center_confs = []

        for lb in sorted(set(labels)):
            if lb == -1:
                continue
            cluster = vox_pts[labels == lb]
            if len(cluster) < WIN_MIN_SAMPLES:
                continue
            extent = np.linalg.norm(
                cluster.max(axis=0) - cluster.min(axis=0))
            max_ext = WIN_MAX_CLUSTER_MM / 1000.0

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
                        # ⭐ 用聚类内的点数作为权重代理
                        # （体素降采样后无法直接拿到原始置信度）
                        center = sub.mean(axis=0)
                        win_centers.append(center)
                        win_center_confs.append(len(sub))
            else:
                center = cluster.mean(axis=0)
                win_centers.append(center)
                win_center_confs.append(len(cluster))

        all_candidates.extend(win_centers)
        all_candidate_confs.extend(win_center_confs)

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
    all_candidate_confs = np.array(all_candidate_confs)
    P(f"\n  总候选果心数: {len(all_candidates)}")
    return all_candidates, all_candidate_confs


# =========================================================
# 第三阶段：跨窗口投票合并（置信度加权质心）
# =========================================================
def vote_and_merge(candidates, candidate_confs):
    P(f"\n[阶段3] 跨窗口投票合并 "
      f"(eps={VOTE_DBSCAN_EPS_MM}mm, 最少投票={VOTE_MIN_VOTES})")
    P(f"  ⭐ 置信度加权质心")

    if len(candidates) == 0:
        P("  无候选果心！")
        return np.empty((0, 3)), []

    labels = DBSCAN(
        eps=VOTE_DBSCAN_EPS_MM / 1000.0,
        min_samples=VOTE_MIN_VOTES).fit_predict(candidates)

    n_raw = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int((labels == -1).sum())
    P(f"  DBSCAN: {n_raw} 簇  {n_noise} 噪声")

    final_centers = []
    final_clusters = []

    for lb in sorted(set(labels)):
        if lb == -1:
            continue
        cluster = candidates[labels == lb]
        weights = candidate_confs[labels == lb]

        if len(cluster) < VOTE_MIN_VOTES:
            continue

        # ⭐ 加权质心
        center = weighted_centroid(cluster, weights)

        final_centers.append(center)
        final_clusters.append(cluster)

        spread = cluster.max(0) - cluster.min(0)
        avg_conf = weights.mean()
        P(f"  果实: 投票={len(cluster):3d}  "
          f"avg_conf={avg_conf:.1f}  "
          f"center=({center[0]:.3f},{center[1]:.3f},{center[2]:.3f})  "
          f"spread=({spread[0]*1000:.1f},{spread[1]*1000:.1f},"
          f"{spread[2]*1000:.1f})mm")

    final_centers = (np.array(final_centers)
                     if final_centers else np.empty((0, 3)))
    return final_centers, final_clusters


# =========================================================
# 可视化（三窗口版）
# =========================================================
def visualize_result(frame_points, candidates, final_centers,
                     traj, traj_ts):
    P("\n[可视化] 构建3D场景...")

    N = len(final_centers)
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

    colors_list = [
        [1, 0, 0],    [0, 0.8, 0],  [0, 0.4, 1],  [1, 0.5, 0],
        [0.8, 0, 0.8],[0, 0.8, 0.8],[1, 1, 0],    [1, 0, 0.5],
    ]

    # 视图1：原始点
    geoms1 = [coord]
    if traj_ls:
        geoms1.append(traj_ls)
    if frame_points:
        pts = np.array([fp[1] for fp in frame_points])[::3]
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd.paint_uniform_color([0.7, 0.7, 0.7])
        geoms1.append(pcd)

    P(f"[1/3] 原始点 ({len(frame_points)} 个)")
    o3d.visualization.draw_geometries(
        geoms1,
        window_name=f"荔枝计数: {N} 颗 | 原始点 {len(frame_points)} 个")

    # 视图2：候选果心
    geoms2 = [coord]
    if traj_ls:
        geoms2.append(traj_ls)
    if len(candidates) > 0:
        pcd_c = o3d.geometry.PointCloud()
        pcd_c.points = o3d.utility.Vector3dVector(candidates)
        pcd_c.paint_uniform_color([1.0, 0.7, 0.0])
        geoms2.append(pcd_c)

    P(f"[2/3] 候选果心 ({len(candidates)} 个)")
    o3d.visualization.draw_geometries(
        geoms2,
        window_name=f"荔枝计数: {N} 颗 | 候选果心 {len(candidates)} 个")

    # 视图3：最终果实
    geoms3 = [coord]
    if traj_ls:
        geoms3.append(traj_ls)
    for i, center in enumerate(final_centers):
        color = colors_list[i % len(colors_list)]
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.020)
        sphere.translate(center)
        sphere.paint_uniform_color(color)
        geoms3.append(sphere)

    P(f"[3/3] 最终果实 ({N} 颗)")
    o3d.visualization.draw_geometries(
        geoms3,
        window_name=f"荔枝计数: {N} 颗")

    P("  可视化完成")


# =========================================================
# 主流程
# =========================================================
def main():
    P("=" * 60)
    P("荔枝 3D 计数 —— 时间窗口投票法 v2")
    P("  ⭐ 置信度加权质心")
    P("  ⭐ bbox宽度过滤误检")
    P("  ⭐ 边缘区域过滤")
    P("=" * 60)
    P(f"场景: {SCENE_DIR}")
    P(f"轨迹: {TRAJ_PATH}")
    P(f"输出: {OUT_DIR}")

    P("\n[预检]")
    if not startup_check():
        P("\n预检失败")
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
        P("未提取到点")
        return

    np.save(os.path.join(OUT_DIR, 'frame_points_raw.npy'),
            np.array([fp[1] for fp in frame_points]))

    # 阶段2
    candidates, candidate_confs = window_clustering(
        frame_points, len(traj_ts))
    if len(candidates) == 0:
        P("无候选果心")
        return
    np.save(os.path.join(OUT_DIR, 'candidates.npy'), candidates)

    # 阶段3
    final_centers, final_clusters = vote_and_merge(
        candidates, candidate_confs)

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
            votes = len(final_clusters[i])
            P(f"  果实{i+1:3d}: "
              f"({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f})  "
              f"投票={votes}")
        np.savetxt(os.path.join(OUT_DIR, 'final_centers.txt'),
                   final_centers, fmt='%.6f')

    # 保存汇总
    with open(os.path.join(OUT_DIR, 'summary.txt'), 'w',
              encoding='utf-8') as f:
        f.write(f"方法: 时间窗口投票法 v2 (置信度加权+bbox过滤)\n")
        f.write(f"场景: {SCENE_DIR}\n")
        f.write(f"果实数: {N}\n")
        f.write(f"产量: {W:.1f} g\n")
        f.write(f"总帧数: {len(traj_ts)}\n")
        f.write(f"总提取点: {len(frame_points)}\n")
        f.write(f"候选果心: {len(candidates)}\n")
        f.write(f"BBOX过滤: 直径{FRUIT_MIN_DIAMETER_M*1000:.0f}-"
                f"{FRUIT_MAX_DIAMETER_M*1000:.0f}mm\n")
        f.write(f"CONF={CONF}  VOTE_EPS={VOTE_DBSCAN_EPS_MM}mm  "
                f"MIN_VOTES={VOTE_MIN_VOTES}\n")
        for i, center in enumerate(final_centers):
            votes = len(final_clusters[i])
            f.write(f"果实{i+1}: {center.tolist()}  votes={votes}\n")

    P(f"\n结果已保存: {OUT_DIR}")

    visualize_result(frame_points, candidates, final_centers,
                     traj, traj_ts)
    P("\n=== 完成 ===")


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
    P("\n按回车退出...")
    input()
