"""
18_incremental_tracking.py
增量追踪法 v2 —— 追踪 + 后处理合并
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
from ultralytics import YOLO


# =========================================================
# 配置
# =========================================================
SCENE_DIR  = r'E:\Myprojects\Litchi\recordings\litchi_A_016'
MODEL_PATH = r'E:\Myprojects\Litchi\lychee-yolov8m2.pt'

CONF = 0.5
IOU = 0.5
MAX_SYNC_NS = 50_000_000
MIN_DEPTH_MM = 200
MAX_DEPTH_MM = 2500

# 追踪参数
MATCH_DIST_MM = 80       # 匹配距离(毫米)，适当放大以容忍漂移
MIN_TRACK_HITS = 5       # 最少命中帧数
MAX_MISSED = 30          # 最大连续丢失帧数

# ⭐ 后处理合并参数（核心新增）
MERGE_EPS_MM = 50        # 合并距离(毫米)，最终中心间距<此值的果实合并
                          # 荔枝间距通常>50mm，漂移导致的重复轨迹通常<50mm
MERGE_MIN_VOTES = 2      # 合并后至少要包含几个原始轨迹

SINGLE_FRUIT_WEIGHT_G = 20.0


# =========================================================
# 相机参数（与之前相同）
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
else:
    FX, FY = 960.0, 960.0
    CX, CY = 640.0, 360.0
    T_COLOR_TO_IR = np.eye(4)
    print(f"[WARN] 使用默认相机参数")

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
OUT_DIR   = os.path.join(SCENE_DIR, 'results_tracking')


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


def depth_mode(roi, min_mm, max_mm, bin_mm=10):
    valid = roi[(roi >= min_mm) & (roi <= max_mm)]
    if len(valid) == 0:
        return None
    bins   = (valid // bin_mm).astype(int)
    mode_b = np.bincount(bins - bins.min()).argmax() + bins.min()
    mask   = (bins == mode_b)
    return float(valid[mask].mean())


# =========================================================
# 追踪器（与 v1 相同）
# =========================================================
class FruitTracker:

    def __init__(self, match_dist_mm, min_hits, max_missed):
        self.match_dist_m = match_dist_mm / 1000.0
        self.min_hits = min_hits
        self.max_missed = max_missed
        self.fruits = []
        self.frozen = []
        self.next_id = 0

    def update(self, detections):
        if len(detections) == 0:
            for f in self.fruits:
                f['missed'] += 1
            self._freeze_expired()
            return

        n_det = len(detections)
        n_fruit = len(self.fruits)

        if n_fruit == 0:
            for pt in detections:
                self._new_fruit(pt)
            return

        det_pts = np.array(detections)
        fruit_pts = np.array([f['center'] for f in self.fruits])

        dists = np.linalg.norm(
            det_pts[:, None, :] - fruit_pts[None, :, :], axis=2)

        matched_det = set()
        matched_fruit = set()

        while True:
            if (len(matched_det) == n_det or
                    len(matched_fruit) == n_fruit):
                break

            min_dist = np.inf
            min_di, min_fi = -1, -1
            for di in range(n_det):
                if di in matched_det:
                    continue
                for fi in range(n_fruit):
                    if fi in matched_fruit:
                        continue
                    if dists[di, fi] < min_dist:
                        min_dist = dists[di, fi]
                        min_di, min_fi = di, fi

            if min_dist > self.match_dist_m:
                break

            matched_det.add(min_di)
            matched_fruit.add(min_fi)

            fruit = self.fruits[min_fi]
            new_pt = detections[min_di]

            alpha = 0.15
            fruit['center'] = (fruit['center'] * (1 - alpha)
                                + new_pt * alpha)
            fruit['hits'] += 1
            fruit['missed'] = 0
            fruit['points'].append(new_pt)

        for di in range(n_det):
            if di not in matched_det:
                self._new_fruit(detections[di])

        for fi in range(n_fruit):
            if fi not in matched_fruit:
                self.fruits[fi]['missed'] += 1

        self._freeze_expired()

    def _new_fruit(self, pt):
        self.fruits.append({
            'id': self.next_id,
            'center': pt.copy(),
            'hits': 1,
            'missed': 0,
            'points': [pt.copy()],
        })
        self.next_id += 1

    def _freeze_expired(self):
        still_active = []
        for f in self.fruits:
            if f['missed'] > self.max_missed:
                self.frozen.append(f)
            else:
                still_active.append(f)
        self.fruits = still_active

    def get_confirmed(self):
        self.frozen.extend(self.fruits)
        self.fruits = []
        return [f for f in self.frozen if f['hits'] >= self.min_hits]


# =========================================================
# ⭐ 后处理合并（核心新增）
# =========================================================
def post_merge(confirmed_fruits, merge_eps_mm, merge_min_votes):
    """
    追踪结束后，对所有确认果实做合并。

    问题：SLAM漂移导致同一颗果实在不同时间段被创建为不同轨迹。
    解决：把最终中心距离 < merge_eps_mm 的轨迹合并。

    合并时用 hits 加权平均计算最终位置（命中次数多的轨迹更可信）。
    """
    P(f"\n[后处理合并] eps={merge_eps_mm}mm  最少轨迹={merge_min_votes}")

    if len(confirmed_fruits) == 0:
        return []

    # 用最终中心做 DBSCAN
    centers = np.array([f['center'] for f in confirmed_fruits])
    labels = DBSCAN(
        eps=merge_eps_mm / 1000.0,
        min_samples=1  # 先宽松聚类，后面用 merge_min_votes 过滤
    ).fit_predict(centers)

    n_groups = len(set(labels)) - (1 if -1 in labels else 0)
    P(f"  聚类结果: {n_groups} 组（合并前 {len(confirmed_fruits)} 个轨迹）")

    merged = []
    for lb in sorted(set(labels)):
        if lb == -1:
            continue

        group = [confirmed_fruits[i] for i in range(len(labels))
                 if labels[i] == lb]

        # ⭐ hits 加权平均
        total_hits = sum(f['hits'] for f in group)
        weighted_center = np.zeros(3)
        for f in group:
            weighted_center += f['center'] * f['hits']
        weighted_center /= total_hits

        # 合并所有观测点
        all_points = []
        for f in group:
            all_points.extend(f['points'])

        all_points = np.array(all_points)
        spread = all_points.max(0) - all_points.min(0)

        merged.append({
            'center': weighted_center,
            'hits': total_hits,
            'n_tracks': len(group),
            'points': all_points,
            'spread': spread,
            'track_ids': [f['id'] for f in group],
        })

    # 过滤：合并后 hits 仍然太少的丢弃
    final = [m for m in merged if m['hits'] >= merge_min_votes * 3]
    rejected = len(merged) - len(final)
    if rejected > 0:
        P(f"  过滤掉 {rejected} 个低命中组")

    # 按 hits 降序排列
    final.sort(key=lambda m: m['hits'], reverse=True)

    P(f"  合并后: {len(final)} 颗果实")
    for i, m in enumerate(final):
        s = m['spread']
        P(f"  果实{i+1:3d}: "
          f"center=({m['center'][0]:.3f},{m['center'][1]:.3f},"
          f"{m['center'][2]:.3f})  "
          f"hits={m['hits']:4d}  tracks={m['n_tracks']}  "
          f"spread=({s[0]*1000:.1f},{s[1]*1000:.1f},"
          f"{s[2]*1000:.1f})mm")

    return final


# =========================================================
# 主流程
# =========================================================
def main():
    P("=" * 60)
    P("荔枝 3D 计数 —— 增量追踪法 v2")
    P("=" * 60)
    P(f"场景: {SCENE_DIR}")
    P(f"参数: MATCH_DIST={MATCH_DIST_MM}mm  "
      f"MIN_HITS={MIN_TRACK_HITS}  "
      f"MERGE_EPS={MERGE_EPS_MM}mm")

    traj      = load_trajectory(TRAJ_PATH)
    traj_ts   = np.array(sorted(traj.keys()), dtype=np.int64)
    rgb_map,  rgb_ts_arr  = load_image_map(RGB_DIR)
    dep_map,  dep_ts_arr  = load_image_map(DEPTH_DIR)
    model     = YOLO(MODEL_PATH)

    P(f"轨迹: {len(traj_ts)} 帧  "
      f"RGB: {len(rgb_ts_arr)} 张  "
      f"深度: {len(dep_ts_arr)} 张")

    os.makedirs(OUT_DIR, exist_ok=True)

    tracker = FruitTracker(
        match_dist_mm=MATCH_DIST_MM,
        min_hits=MIN_TRACK_HITS,
        max_missed=MAX_MISSED
    )

    all_world_pts = []

    P("\n[阶段1] 逐帧追踪")
    t0 = time.time()

    for i, ts in enumerate(traj_ts):
        if i % 50 == 0:
            P(f"  帧 {i:4d}/{len(traj_ts)} | "
              f"活跃={len(tracker.fruits):2d}  "
              f"冻结={len(tracker.frozen):2d} | "
              f"{time.time()-t0:.1f}s")

        tracker._current_frame = i

        rgb_t = nearest_ts(ts, rgb_ts_arr, MAX_SYNC_NS)
        dep_t = nearest_ts(ts, dep_ts_arr, MAX_SYNC_NS)
        if rgb_t is None or dep_t is None:
            tracker.update([])
            continue

        rgb = cv2.imread(rgb_map[rgb_t])
        dep = cv2.imread(dep_map[dep_t], cv2.IMREAD_UNCHANGED)
        if rgb is None or dep is None:
            tracker.update([])
            continue

        if dep.ndim == 3:
            dep = dep[:, :, 0]
        if dep.ndim != 2:
            tracker.update([])
            continue

        try:
            results = model.predict(source=rgb, conf=CONF, iou=IOU,
                                    verbose=False)
        except:
            tracker.update([])
            continue

        boxes = results[0].boxes if results else None
        if boxes is None or len(boxes) == 0:
            tracker.update([])
            continue

        Twc_ir = build_Twc(traj[ts]['t'], traj[ts]['q'])
        T_c2ir = T_COLOR_TO_IR

        detections = []
        for box in boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = xyxy.tolist()

            h, w = dep.shape[:2]
            bw, bh = x2 - x1, y2 - y1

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
            u = (x1 + x2) / 2.0
            v = (y1 + y2) / 2.0

            Pc_rgb = np.array([
                (u - CX) * z_m / FX,
                (v - CY) * z_m / FY,
                z_m, 1.0
            ])

            Pc_ir = T_c2ir @ Pc_rgb
            Pw = (Twc_ir @ Pc_ir)[:3]

            detections.append(Pw)
            all_world_pts.append(Pw)

        tracker.update(detections)

    # 获取追踪结果
    confirmed = tracker.get_confirmed()
    P(f"\n  追踪完成: {len(confirmed)} 个原始轨迹（合并前）")

    # ⭐ 阶段2：后处理合并
    merged = post_merge(confirmed, MERGE_EPS_MM, MERGE_MIN_VOTES)

    N = len(merged)
    W = N * SINGLE_FRUIT_WEIGHT_G

    P(f"\n{'='*60}")
    P("最终结果")
    P(f"{'='*60}")
    P(f"检测果实数: {N}")
    P(f"预估产量:   {W:.1f} g  ({W/1000:.3f} kg)")

    if N > 0:
        centers = np.array([m['center'] for m in merged])
        np.savetxt(os.path.join(OUT_DIR, 'final_centers.txt'),
                   centers, fmt='%.6f')

    # 保存汇总
    with open(os.path.join(OUT_DIR, 'summary.txt'), 'w',
              encoding='utf-8') as f:
        f.write(f"方法: 增量追踪法 v2\n")
        f.write(f"场景: {SCENE_DIR}\n")
        f.write(f"果实数: {N}\n")
        f.write(f"产量: {W:.1f} g\n")
        f.write(f"追踪轨迹数(合并前): {len(confirmed)}\n")
        f.write(f"合并后: {N}\n")
        for i, m in enumerate(merged):
            s = m['spread']
            f.write(f"果实{i+1}: {m['center'].tolist()}  "
                    f"hits={m['hits']}  tracks={m['n_tracks']}  "
                    f"spread={[round(x*1000,1) for x in s]}\n")

    P(f"\n结果已保存: {OUT_DIR}")

    # 可视化
    P("\n[可视化]")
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
    if all_world_pts:
        pts = np.array(all_world_pts)[::3]
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd.paint_uniform_color([0.7, 0.7, 0.7])
        geoms1.append(pcd)

    P(f"[1/2] 原始点 ({len(all_world_pts)} 个)")
    o3d.visualization.draw_geometries(
        geoms1, window_name=f"[1/2] 原始点")

    # 视图2：最终果实
    geoms2 = [coord]
    if traj_ls:
        geoms2.append(traj_ls)
    for i, m in enumerate(merged):
        color = colors_list[i % len(colors_list)]
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.020)
        sphere.translate(m['center'])
        sphere.paint_uniform_color(color)
        geoms2.append(sphere)

    P(f"[2/2] 最终果实 ({N} 颗)")
    o3d.visualization.draw_geometries(
        geoms2, window_name=f"[2/2] 最终果实 ({N} 颗)")

    P("\n=== 完成 ===")


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
    P("\n按回车退出...")
    input()
