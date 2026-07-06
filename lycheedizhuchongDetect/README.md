# YOLOv5 地主虫检测

基于 [YOLOv5 v6.0](https://github.com/ultralytics/yolov5) 改进的地主虫（Dizhu Chong）目标检测项目，支持检测地主虫的**成虫**、**茧**、**蛹**三个阶段。

---

## 项目特点

- 🐛 **三类检测**：成虫 (adult)、茧 (cocoon)、蛹 (pupa)
- 🧠 **改进网络结构**：引入 `C3_GhostDynamicConv` + `EMA` 注意力机制
- 🔬 **多种实验配置**：包含 `RFAConv`、`PPA`、`DAttention` 等模块对比
- 📦 **预训练权重**：提供训练好的 `yolov5s.pt` / `yolov5s.onnx` 可直接使用

## 环境要求

```bash
pip install -r requirements.txt
```

## 快速开始

### 检测

使用预训练模型进行检测：

```bash
# 检测图片
python detect.py --weights yolov5s.pt --source data/images/1.jpg

# 检测视频
python detect.py --weights yolov5s.pt --source video.mp4

# 使用 ONNX 推理
python detect.py --weights yolov5s.onnx --source data/images/1.jpg
```

### 训练

1. **准备数据集**：按 YOLO 格式整理图片和标签，修改 `data.yaml` 中的路径

2. **快速训练**（使用改进模型）：
   ```bash
   python mytrain.py
   ```

3. **自定义训练**：
   ```bash
   python train.py --data data.yaml --cfg models/yolov5s_C3_GhostDynamicConv_EMA3.yaml --weights '' --epochs 200 --batch-size 16
   ```

### 模型导出

```bash
python export.py --weights runs/train/exp/weights/best.pt --include onnx torchscript
```

## 模型配置

项目包含多种模型配置，位于 `models/` 目录：

| 配置文件 | 说明 |
|---|---|
| `yolov5s.yaml` | 标准 YOLOv5s 基线 |
| `yolov5s_C3_GhostDynamicConv_EMA3.yaml` | **推荐** — 使用 GhostDynamicConv + EMA 注意力 |
| `yolov5s_RFAConv+C3/` | 使用 RFAConv 感受野注意力卷积 |

### 改进模块说明

- **C3_GhostDynamicConv**：在 C3 模块中融合 Ghost 卷积 + DynamicConv，减少参数量同时保持表达能力
- **EMA（Efficient Multi-Scale Attention）**：高效多尺度注意力机制，增强特征聚焦
- **RFAConv**：感受野注意力卷积，自适应调整卷积感受野

## 数据集格式

```
dataset/
├── images/
│   ├── train/    # 训练图片
│   ├── val/      # 验证图片
│   └── test/     # 测试图片
└── labels/
    ├── train/    # 训练标签
    ├── val/      # 验证标签
    └── test/     # 测试标签
```

标签格式（YOLO 格式）：`class x_center y_center width height`

类别映射：`0-adult`（成虫）, `1-cocoon`（茧）, `2-pupa`（蛹）

## 文件说明

```
├── train.py          # 训练脚本
├── detect.py         # 检测脚本
├── val.py            # 验证/评估脚本
├── export.py         # 模型导出脚本
├── mytrain.py        # 快速训练入口（预设参数）
├── data.yaml         # 数据集配置
├── models/
│   ├── common.py     # 网络模块（含 GhostDynamicConv, EMA, RFAConv 等）
│   ├── yolo.py       # YOLO 网络定义
│   └── *.yaml        # 模型结构配置文件
└── utils/            # 工具函数
```

## 结果

使用改进模型（C3_GhostDynamicConv + EMA）在测试集上的检测效果请参考 `runs/` 下的训练日志（需自行训练生成）。

---

> 本项目基于 [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5)（GPL-3.0 协议），在原版基础上进行了网络结构改进和迁移学习适配。