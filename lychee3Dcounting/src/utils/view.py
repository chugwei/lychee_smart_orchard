import numpy as np
import open3d as o3d

# 选一个文件加载
pts = np.load('recordings/litchi_A_016/results_window/candidates.npy')     # 原始点云
# pts = np.load('candidates.npy')         # 候选果心

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(pts)
pcd.paint_uniform_color([0.3, 0.6, 1.0])  # 蓝色

o3d.visualization.draw_geometries([pcd], window_name="点云预览")
