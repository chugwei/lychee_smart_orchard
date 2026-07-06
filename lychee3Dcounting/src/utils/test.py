# 快速检查轨迹质量
import numpy as np

traj = []
with open('recordings\litchi_A_016\f_litchi_A_016.txt') as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) == 8:
            t = [float(x) for x in parts[1:4]]
            traj.append(t)
traj = np.array(traj)

# 相邻帧位移
diffs = np.linalg.norm(np.diff(traj, axis=0), axis=1)
print(f"平均帧间位移: {diffs.mean()*1000:.2f} mm")
print(f"最大帧间位移: {diffs.max()*1000:.2f} mm")
print(f"位移标准差:   {diffs.std()*1000:.2f} mm")

# 如果标准差很大或最大值异常大，说明轨迹有问题
# 正常手持拍摄：平均 2-5mm/帧，最大不超过 20mm
