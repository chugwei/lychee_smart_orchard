# 基于双目视觉与时空融合的荔枝精准计数与产量预估系统

**Lychee Precision Counting & Yield Estimation System**



## 📋 项目概述

本项目解决视频果实计数中的**核心重复计数问题**。在用移动相机拍摄荔枝视频时，同一颗果实会在多帧中被重复检测到，导致总数严重偏大。

我们的方案利用双目视觉、深度信息、SLAM位姿估计将 2D 检测结果映射到统一 3D 世界坐标系，并提出了**时间窗口投票法**实现鲁棒去重。

### 时间窗口投票法

传统全局聚类（DBSCAN、密度峰值法）因 SLAM 累积漂移而失败——随时间推移，位姿误差累积导致同一果实的 3D 投影位置漂移，或不同果实的位置合并。时间窗口投票法通过以下方式解决：

1. **短时间窗口** → 每个窗口内漂移可忽略
2. **窗口内聚类** → 在每个短窗口内独立运行 DBSCAN
3. **跨窗口投票** → 通过加权投票合并各窗口聚类结果


### 系统流程

```
相机输入 → YOLO 检测 → 深度采样
         → 3D 反投影 → SLAM 位姿估计
         → 世界坐标变换 → 时间窗口投票
         → 果实数 × 单果均重 → 产量估计
```

---

##  项目结构

```
Litchi/
├── src/
│   ├── detection/                    # YOLO 荔枝检测
│   │   ├── detect_lychee.py          # 对录制数据批量检测
│   │   ├── segment_mask2former.py    # Mask2Former 分割
│   │   ├── segment_maskrcnn.py       # Mask R-CNN 分割
│   │   ├── segment_yolo12.py         # YOLOv12 分割
│   │   └── lychee_yolov8m.yaml       # 模型配置（ONNX 导出）
│   │
│   ├── counting/                     # 核心计数算法
│   │   ├── window_voting_v1.py       # [v1] 时间窗口投票（原始版）
│   │   ├── window_voting_v2.py       # [v2] 改进版投票
│   │   ├── window_voting_v2_5.py     # [v2.5] 精炼版
│   │   ├── window_voting_hdbscan.py  # HDBSCAN 变体
│   │   ├── tracking_voting.py        # 基于跟踪的投票
│   │   ├── incremental_tracking.py   # 增量跟踪
│   │   └── window_voting_grabcut.py  # GrabCut 增强投票
│   │
│   ├── recording/                    # 数据录制工具
│   │   ├── d455/                     # 便携版 D455 录制器（单文件）
│   │   │   ├── record_d455.py        # 主录制脚本
│   │   │   ├── requirements.txt      # 录制依赖
│   │   │   └── README_zh.md          # 录制使用说明
│   │   ├── d455_package/             # 模块化 D455 录制器（Python 包）
│   │   ├── zed/                      # ZED 相机录制器
│   │   ├── recordv4.1.py             # D435i 录制器（旧版）
│   │   └── check_scene_orb.py        # ORB-SLAM3 数据集校验
│   │
│   ├── experiments/                  # 模型训练与评估
│   │   └── scripts/
│   │       ├── train_yolo.py         # YOLO 检测训练
│   │       ├── train_maskrcnn.py     # Mask R-CNN 训练
│   │       ├── train_unet.py         # U-Net 训练
│   │       ├── convert_data.py       # 数据集格式转换
│   │       ├── analyze_results.py    # 结果分析与可视化
│   │       └── transforms.py         # 数据增强变换
│   │
│   ├── verify/                       # 验证工具（Python 包）
│   │   ├── cli.py                    # 命令行：3D→2D 投影 / 生成验证视频
│   │   ├── core.py                   # 相机模型与数据加载
│   │   ├── projection.py             # 3D→2D 投影验证
│   │   ├── render.py                 # 可视化渲染
│   │   └── video.py                  # 验证视频生成
│   │
│   └── utils/                        # 工具脚本
│       ├── diagnose.py               # 检测与深度诊断
│       ├── gen.py                    # DCRNN 合成数据生成
│       ├── label-auto.py             # 基于场景变化的自动标注
│       ├── verify_run.py             # 验证结果运行器
│       ├── view.py                   # 图像查看器
│       └── test*.py                  # 集成测试
│
├── configs/
│   └── D455F_640x480_Stereo.yaml     # ORB-SLAM3 相机标定文件
│
├── docs/
│   └── project_overview_zh.md        # 详细项目文档
│
├── models/                           # 预训练权重
│   ├── lychee-yolov8m2.pt            # 主模型：YOLOv8m + MSCAM
│   ├── lychee-yolov8m2.onnx          # ONNX 导出格式
│   ├── best.pt                       # YOLO 早期权重
│   ├── best_yolo12.pt                # YOLOv12 权重
│   ├── best_mask2former.pth          # Mask2Former 分割权重
│   ├── best_maskrcnn.pth             # Mask R-CNN 分割权重
│   └── 30.pt                         # 额外权重
│
├── requirements.txt                  # Python 依赖
├── .gitignore
├── README.md                         # 英文 README
└── README_zh.md                      # 本文件
```

---

## 🚀 快速开始

### 环境要求

| 组件 | 版本 | 用途 |
|------|------|------|
| Python | 3.9 - 3.11 | 运行环境 |
| CUDA | ≥ 11.8（可选） | GPU 加速 |
| Intel RealSense SDK 2.0 | ≥ 2.54 | 相机录制 |
| ORB-SLAM3 | 最新版 | 相机位姿估计 |
| Ubuntu 20.04+（WSL/原生） | — | ORB-SLAM3 运行环境 |

### 安装

```bash
# 1. 克隆仓库
git clone https://github.com/your-username/Litchi.git
cd Litchi

# 2. 安装 Python 依赖
pip install -r requirements.txt

# 3. 模型权重已包含在 models/ 目录中

# 4. （如需录制）安装 RealSense SDK
#    下载地址：https://github.com/IntelRealSense/librealsense/releases
```

### 运行检测与计数

```bash
# 先修改脚本中的路径配置：
#   SCENE_DIR  = 录制数据集的路径
#   MODEL_PATH = 模型权重的路径

python src/counting/window_voting_v1.py
```

### 数据录制

```bash
# D455 相机录制
cd src/recording/d455/
pip install -r requirements.txt
python record_d455.py
# 按 'r' 开始/停止录制，按 'q' 退出
```

### 验证

```bash
# 将 3D 计数结果投影回 2D 图像进行可视化验证
python -m src.verify all \
    --scene-dir /path/to/scene \
    --results-dir /path/to/results
```

---


