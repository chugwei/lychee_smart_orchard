# Smart Orchard —— 智慧果园智能视觉项目

> 基于计算机视觉与深度学习的果园智能化解决方案  
> 涵盖 **荔枝精准计数与产量预估** 和 **蒂蛀虫（Dizhu Chong）目标检测** 两大方向

---

## 📦 项目概览

本仓库包含两个独立的视觉子项目，分别解决果园智能化中的不同问题：

| 子项目 | 说明 | 核心技术 |
|--------|------|---------|
| `lychee3Dcounting/` | 荔枝精准计数与产量预估系统 | YOLOv8 + ORB-SLAM3 + 双目视觉 + 时间窗口投票法 |
| `lycheedizhuchongDetect/` | 蒂蛀虫（害虫）目标检测系统 | YOLOv5 + GhostDynamicConv + EMA 注意力机制 |

---

## 🥭 子项目一：荔枝精准计数与产量预估系统

**目录：** [`lychee3Dcounting/`](./lychee3Dcounting/)

### 核心问题

用移动相机拍摄荔枝视频时，同一颗果实在多帧中被重复检测，导致计数严重偏大。本项目利用双目视觉、深度信息和 SLAM 位姿估计，将 2D 检测结果映射到统一 3D 世界坐标系，并提出了 **时间窗口投票法** 实现鲁棒去重。

### 技术路线

```
相机输入 → YOLOv8 检测 → 深度采样
         → 3D 反投影 → ORB-SLAM3 位姿估计
         → 世界坐标变换 → 时间窗口投票法去重
         → 果实数 × 单果均重 → 产量估计
```

### 核心创新：时间窗口投票法

传统全局聚类（DBSCAN、密度峰值法）因 SLAM 累积漂移而失败。时间窗口投票法通过以下方式解决：

1. **短时间窗口** → 每个窗口内漂移可忽略
2. **窗口内聚类** → 在每个短窗口内独立运行 DBSCAN
3. **跨窗口投票** → 通过加权投票合并各窗口聚类结果

### 实验验证

已在 D435i 小场景上成功验证 **4 颗荔枝计数正确** ✅，主线方法可行性已证明。D455 Stereo-Inertial 高频 IMU 采集链路已打通，正在推进真实树场景实验。

### 主要模块

| 模块 | 功能 |
|------|------|
| `src/detection/` | YOLOv8 / Mask2Former / Mask R-CNN 荔枝检测 |
| `src/counting/` | 时间窗口投票法（v1/v2/v2.5）、HDBSCAN、跟踪投票等多种算法 |
| `src/recording/` | D455 / D435i / ZED 相机数据录制工具 |
| `src/experiments/` | 模型训练与评估脚本 |
| `src/verify/` | 3D→2D 投影验证与可视化 |
| `models/` | 预训练权重（YOLOv8m + MSCAM） |

> 详细文档见 [`lychee3Dcounting/README.md`](./lychee3Dcounting/README.md)（英文）

---

## 🐛 子项目二：蒂蛀虫目标检测系统

**目录：** [`lycheedizhuchongDetect/`](./lycheedizhuchongDetect/)

### 项目简介

基于 [YOLOv5 v6.0](https://github.com/ultralytics/yolov5) 改进的蒂蛀虫（Dizhu Chong）目标检测项目，支持检测蒂蛀虫的 **成虫（adult）**、**茧（cocoon）**、**蛹（pupa）** 三个生命阶段。

### 主要特点

- 🐛 **三类检测**：成虫、茧、蛹
- 🧠 **改进网络结构**：引入 `C3_GhostDynamicConv` + `EMA` 注意力机制
- 🔬 **多种实验配置**：包含 `RFAConv`、`PPA`、`DAttention` 等模块对比
- 📦 **预训练权重**：提供 `yolov5s.pt` / `yolov5s.onnx` 可直接使用

### 模型配置

| 配置文件 | 说明 |
|---------|------|
| `yolov5s.yaml` | 标准 YOLOv5s 基线 |
| `yolov5s_C3_GhostDynamicConv_EMA3.yaml` | **推荐** — 使用 GhostDynamicConv + EMA 注意力 |
| `yolov5s_RFAConv+C3/` | 使用 RFAConv 感受野注意力卷积 |

### 快速使用

```bash
# 检测图片
python detect.py --weights yolov5s.pt --source data/images/1.jpg

# 快速训练（使用改进模型）
python mytrain.py
```

> 详细文档见 [`lycheedizhuchongDetect/README.md`](./lycheedizhuchongDetect/README.md)

---

## 🛠️ 环境要求总览

| 组件 | lychee3Dcounting | lycheedizhuchongDetect |
|------|------------------|----------------------|
| Python | 3.9 – 3.11 | ≥ 3.7 |
| CUDA | ≥ 11.8（可选） | ≥ 11.0（可选） |
| 关键依赖 | ultralytics, open3d, pyrealsense2 | torch, YOLOv5 |
| 特殊依赖 | ORB-SLAM3, Intel RealSense SDK 2.0 | 无 |
| 系统 | Ubuntu 20.04+（SLAM）/ Windows | Windows / Linux |

---

## 🚀 快速开始

```bash
# 克隆仓库
git clone https://github.com/your-username/smart_orchard.git
cd smart_orchard

# 荔枝计数系统
cd lychee3Dcounting
pip install -r requirements.txt
# 配置路径后运行
python src/counting/window_voting_v1.py

# 蒂蛀虫检测系统
cd ../lycheedizhuchongDetect
pip install -r requirements.txt
python detect.py --weights yolov5s.pt --source data/images/1.jpg
```

---

## 📁 目录结构

```
smart_orchard/
├── lychee3Dcounting/             # 荔枝精准计数与产量预估
│   ├── src/
│   │   ├── detection/            # YOLO / Mask2Former 检测
│   │   ├── counting/             # 时间窗口投票法等计数算法
│   │   ├── recording/            # 相机录制工具（D455/D435i/ZED）
│   │   ├── experiments/          # 模型训练与评估
│   │   ├── verify/               # 3D→2D 投影验证
│   │   └── utils/                # 工具脚本
│   ├── configs/                  # ORB-SLAM3 相机标定文件
│   ├── docs/                     # 项目文档（含中文）
│   ├── models/                   # 预训练权重
│   └── README.md                 # 英文说明
│
├── lycheedizhuchongDetect/       # 蒂蛀虫目标检测
│   ├── models/                   # 模型定义（含改进模块）
│   ├── detect.py                 # 检测脚本
│   ├── train.py / mytrain.py     # 训练脚本
│   ├── data.yaml                 # 数据集配置
│   └── README.md                 # 英文说明
│
└── README_zh.md                  # 本文件（中文总览）
```

---
