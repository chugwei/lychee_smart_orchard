"""
19_tracking_voting.py
追踪 + 投票混合方案
核心思想：追踪器负责帧间平滑，后处理用中位数+保守合并+分裂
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
SCENE_DIR  = r'E:\Myprojects\Litchi\recordings\litchi_A_035'
MODEL_PATH = r'E:\Myprojects\Litchi\lychee-yolov8m2.pt'

CONF = 0.5
IOU = 0.5
MAX_SYNC_NS = 50_000_000
MIN_DEPTH_MM = 200
MAX_DEPTH_MM = 2500

# 追踪参数
MATCH_DIST_MM = 80       # 帧间匹配距离(毫米)
MIN_TRACK_HITS = 8       # 最少命中帧数才算有效轨迹
MAX_MISSED = 30          # 最大连续丢失帧数

# ⭐ 后处理参数
MERGE_EPS_MM = 30        # 轨迹合并距离(毫米)
                          # 比纯追踪的80mm更保守
                          # 比窗口投票的20mm更宽容
                          # 建议30-50
FRUIT_MAX_MM = 40        # 单颗荔枝最大尺寸(毫米)
                          # 超过此值的簇会被分裂
SPLIT_EPS_MM = 10        # 分裂用的eps(毫米)

SINGLE_FRUIT_WEIGHT_G = 20.0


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
OUT_DIR   = os.path.join(SCENE_DIR, 'results_tracking_voting')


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
# 追踪器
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
# ⭐ 阶段2：追踪后处理（核心逻辑）
# =========================================================
def track_postprocessing(confirmed_tracks):
    """
    对追踪器输出的轨迹做后处理合并。

    策略：
      1. 每个轨迹用中位数计算位置（比均值更抗漂移异常值）
      2. DBSCAN 保守合并（eps=40mm）
      3. 合并后检查 spread，太大则分裂
      4. 最终过滤

    为什么用中位数：
      轨迹的观测点中，前半段位置准确，后半段漂移了
      均值会被漂移拉偏，中位数更接近真实位置
    """
    P(f"\n[阶段2] 轨迹后处理")
    P(f"  合并eps={MERGE_EPS_MM}mm  "
      f"最大尺寸={FRUIT_MAX_MM}mm  分裂eps={SPLIT_EPS_MM}mm")

    if len(confirmed_tracks) == 0:
        P("  无轨迹")
        return []

    # ── Step 1: 计算每个轨迹的中位数位置 ──
    P(f"\n  [Step 1] 计算轨迹中位数位置")
    track_info = []
    for f in confirmed_tracks:
        pts = np.array(f['points'])
        # ⭐ 中位数：比均值更抗漂移
        median_pos = np.median(pts, axis=0)
        # 均值（用于对比）
        mean_pos = pts.mean(axis=0)
        spread = pts.max(0) - pts.min(0)

        track_info.append({
            'id': f['id'],
            'median': median_pos,
            'mean': mean_pos,
            'hits': f['hits'],
            'points': pts,
            'spread': spread,
            'drift': np.linalg.norm(median_pos - mean_pos) * 1000,
        })

    # 打印轨迹信息
    for ti in track_info:
        P(f"  轨迹{ti['id']:3d}: "
          f"hits={ti['hits']:3d}  "
          f"median=({ti['median'][0]:.3f},{ti['median'][1]:.3f},"
          f"{ti['median'][2]:.3f})  "
          f"drift={ti['drift']:.1f}mm  "
          f"spread=({ti['spread'][0]*1000:.0f},"
          f"{ti['spread'][1]*1000:.0f},"
          f"{ti['spread'][2]*1000:.0f})mm")

    # ── Step 2: 用中位数位置做 DBSCAN ──
    P(f"\n  [Step 2] DBSCAN 合并 (eps={MERGE_EPS_MM}mm)")
    medians = np.array([ti['median'] for ti in track_info])
    labels = DBSCAN(
        eps=MERGE_EPS_MM / 1000.0,
        min_samples=1
    ).fit_predict(medians)

    n_groups = len(set(labels)) - (1 if -1 in labels else 0)
    P(f"  结果: {n_groups} 组")

    # ── Step 3: 每组合并，检查 spread ──
    P(f"\n  [Step 3] 合并 + 分裂")
    fruit_candidates = []

    for lb in sorted(set(labels)):
        if lb == -1:
            continue

        group = [track_info[i] for i in range(len(labels))
                 if labels[i] == lb]

        # 合并组内所有观测点
        all_pts = np.vstack([ti['points'] for ti in group])
        total_hits = sum(ti['hits'] for ti in group)

        # hits 加权中位数位置
        weighted_pos = np.zeros(3)
        for ti in group:
            weighted_pos += ti['median'] * ti['hits']
        weighted_pos /= total_hits

        spread = all_pts.max(0) - all_pts.min(0)
        max_spread_mm = max(spread) * 1000

        P(f"  组(lb={lb}): "
          f"轨迹数={len(group)}  "
          f"总hits={total_hits}  "
          f"spread=({spread[0]*1000:.0f},{spread[1]*1000:.0f},"
          f"{spread[2]*1000:.0f})mm")

        if max_spread_mm <= FRUIT_MAX_MM or len(group) == 1:
            # 尺寸正常，直接保留
            fruit_candidates.append({
                'center': weighted_pos,
                'hits': total_hits,
                'n_tracks': len(group),
                'points': all_pts,
                'spread': spread,
                'track_ids': [ti['id'] for ti in group],
            })
        else:
            # ⭐ 大组分裂：用小 eps 重新聚类
            P(f"    → spread={max_spread_mm:.0f}mm > {FRUIT_MAX_MM}mm，分裂")
            sub_labels = DBSCAN(
                eps=SPLIT_EPS_MM / 1000.0,
                min_samples=2
            ).fit_predict(all_pts)

            for slb in sorted(set(sub_labels)):
                if slb == -1:
                    continue
                sub_pts = all_pts[sub_labels == slb]
                sub_spread = sub_pts.max(0) - sub_pts.min(0)
                sub_max = max(sub_spread) * 1000

                if sub_max <= FRUIT_MAX_MM * 1.5 and len(sub_pts) >= 3:
                    fruit_candidates.append({
                        'center': sub_pts.mean(axis=0),
                        'hits': len(sub_pts),
                        'n_tracks': len(group),
                        'points': sub_pts,
                        'spread': sub_spread,
                        'track_ids': [ti['id'] for ti in group],
                    })
                    P(f"    子簇: 点数={len(sub_pts)}  "
                      f"spread=({sub_spread[0]*1000:.0f},"
                      f"{sub_spread[1]*1000:.0f},"
                      f"{sub_spread[2]*1000:.0f})mm")

    # ── Step 4: 最终过滤 ──
    P(f"\n  [Step 4] 过滤")
    final = []
    reject_count = 0

    for fc in fruit_candidates:
        max_spread_mm = max(fc['spread']) * 1000
        n_pts = len(fc['points'])

        # ⭐ 三条过滤条件
        cond_spread = max_spread_mm <= FRUIT_MAX_MM * 1.5  # 尺寸合理
        cond_pts = n_pts >= 5                               # 点数足够
        cond_hits = fc['hits'] >= 10                        # 命中数足够

        if cond_spread and cond_pts and cond_hits:
            final.append(fc)
        else:
            reject_count += 1
            reasons = []
            if not cond_spread:
                reasons.append(f"spread={max_spread_mm:.0f}mm")
            if not cond_pts:
                reasons.append(f"pts={n_pts}")
            if not cond_hits:
                reasons.append(f"hits={fc['hits']}")
            P(f"  过滤: {', '.join(reasons)}")

    if reject_count > 0:
        P(f"  过滤掉 {reject_count} 个")

    # ⭐ 第二轮：对剩余果实再做一次保守合并
    if len(final) > 1:
        P(f"\n  [Step 5] 二次合并 (eps={MERGE_EPS_MM * 0.7:.0f}mm)")
        second_centers = np.array([f['center'] for f in final])
        second_labels = DBSCAN(
            eps=MERGE_EPS_MM * 0.7 / 1000.0,
            min_samples=1
        ).fit_predict(second_centers)

        n2 = len(set(second_labels)) - (1 if -1 in second_labels else 0)
        if n2 < len(final):
            P(f"  二次合并: {len(final)} → {n2}")
            merged2 = []
            for lb in sorted(set(second_labels)):
                if lb == -1:
                    continue
                group = [final[i] for i in range(len(second_labels))
                        if second_labels[i] == lb]

                all_pts = np.vstack([f['points'] for f in group])
                total_hits = sum(f['hits'] for f in group)
                weighted = np.zeros(3)
                for f in group:
                    weighted += f['center'] * f['hits']
                weighted /= total_hits
                spread = all_pts.max(0) - all_pts.min(0)

                merged2.append({
                    'center': weighted,
                    'hits': total_hits,
                    'n_tracks': sum(f['n_tracks'] for f in group),
                    'points': all_pts,
                    'spread': spread,
                    'track_ids': [],
                })

            # 再次过滤
            final = [f for f in merged2
                    if max(f['spread']) * 1000 <= FRUIT_MAX_MM * 2
                    and f['hits'] >= 10]

    final.sort(key=lambda m: m['hits'], reverse=True)


    P(f"\n  最终结果: {len(final)} 颗果实")
    for i, fc in enumerate(final):
        s = fc['spread']
        P(f"  果实{i+1:3d}: "
          f"center=({fc['center'][0]:.3f},{fc['center'][1]:.3f},"
          f"{fc['center'][2]:.3f})  "
          f"hits={fc['hits']:4d}  tracks={fc['n_tracks']}  "
          f"spread=({s[0]*1000:.1f},{s[1]*1000:.1f},"
          f"{s[2]*1000:.1f})mm")

    return final


# =========================================================
# 主流程
# =========================================================
def main():
    P("=" * 60)
    P("荔枝 3D 计数 —— 追踪 + 投票混合方案")
    P("=" * 60)
    P(f"场景: {SCENE_DIR}")
    P(f"追踪: MATCH_DIST={MATCH_DIST_MM}mm  "
      f"MIN_HITS={MIN_TRACK_HITS}")
    P(f"合并: EPS={MERGE_EPS_MM}mm  "
      f"MAX_SIZE={FRUIT_MAX_MM}mm  "
      f"SPLIT_EPS={SPLIT_EPS_MM}mm")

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

    # ── 阶段1：逐帧追踪 ──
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

    confirmed = tracker.get_confirmed()
    P(f"\n  追踪完成: {len(confirmed)} 个轨迹（后处理前）")

    # ── 阶段2：后处理 ──
    fruits = track_postprocessing(confirmed)

    N = len(fruits)
    W = N * SINGLE_FRUIT_WEIGHT_G

    P(f"\n{'='*60}")
    P("最终结果")
    P(f"{'='*60}")
    P(f"检测果实数: {N}")
    P(f"预估产量:   {W:.1f} g  ({W/1000:.3f} kg)")

    if N > 0:
        centers = np.array([f['center'] for f in fruits])
        np.savetxt(os.path.join(OUT_DIR, 'final_centers.txt'),
                   centers, fmt='%.6f')

    # 保存汇总
    with open(os.path.join(OUT_DIR, 'summary.txt'), 'w',
              encoding='utf-8') as f:
        f.write(f"方法: 追踪+投票混合方案\n")
        f.write(f"场景: {SCENE_DIR}\n")
        f.write(f"果实数: {N}\n")
        f.write(f"产量: {W:.1f} g\n")
        f.write(f"原始轨迹数: {len(confirmed)}\n")
        f.write(f"MERGE_EPS={MERGE_EPS_MM}mm\n")
        f.write(f"FRUIT_MAX={FRUIT_MAX_MM}mm\n")
        for i, fc in enumerate(fruits):
            s = fc['spread']
            f.write(f"果实{i+1}: {fc['center'].tolist()}  "
                    f"hits={fc['hits']}  "
                    f"tracks={fc['n_tracks']}  "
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
    for i, fc in enumerate(fruits):
        color = colors_list[i % len(colors_list)]
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.020)
        sphere.translate(fc['center'])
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
