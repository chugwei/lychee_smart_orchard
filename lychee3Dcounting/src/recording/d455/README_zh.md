# D455 视频录制器 - 移植使用说明

## 📋 概述

本工具用于从 Intel RealSense D455 深度相机同步录制以下数据：

| 数据类型 | 说明 | 格式 |
|---------|------|------|
| RGB | 彩色图像 | BGR8, PNG |
| Depth | 深度图（16位） | Z16, PNG |
| IR1 (cam0) | 左红外 | Y8, PNG |
| IR2 (cam1) | 右红外 | Y8, PNG |
| IMU | 陀螺仪 + 加速度计 | CSV |

录制完成后自动生成：
- **ORB-SLAM3 标定文件**（YAML）
- **相机内外参**（camera_info.json）
- **时间戳索引**（timestamps.txt, data.csv）

---

## 🖥️ 环境要求

### 硬件

| 组件 | 要求 |
|------|------|
| 相机 | Intel RealSense D455 或 D455F |
| USB | **USB 3.0** 接口 + USB 3.0 线缆 |
| 磁盘 | SSD 推荐（录制 120 秒约需 2-4 GB 空间） |

> ⚠️ **USB 2.0 带宽不足**，会导致丢帧或无法启动。请务必使用 USB 3.0。

### 软件

| 组件 | 版本要求 | 说明 |
|------|---------|------|
| 操作系统 | Windows 10/11 (64位) | Linux 也可用，需调整安装方式 |
| Python | 3.9 - 3.11 | **不建议 3.12+**（pyrealsense2 兼容性） |
| Intel RealSense SDK 2.0 | ≥ 2.54 | 提供底层驱动和运行时 |
| pip | 最新版 | 用于安装 Python 包 |

---

## 🚀 安装步骤

### 第一步：安装 Intel RealSense SDK 2.0

1. 访问 https://github.com/IntelRealSense/librealsense/releases
2. 下载最新的 `Intel.RealSense.SDK.exe`（Windows 版）
3. 运行安装程序，按默认选项安装
4. 安装完成后，**重新插拔相机 USB 线**
5. 验证安装：打开命令行运行：
   ```
   rs-enumerate-devices
   ```
   应该能看到你的 D455 设备信息

### 第二步：安装 Python（如果尚未安装）

1. 访问 https://www.python.org/downloads/
2. 下载 **Python 3.11**（推荐）
3. 安装时勾选 **"Add Python to PATH"**

### 第三步：安装 Python 依赖

打开命令行（CMD / PowerShell / 终端），进入本文件夹，执行：

```bash
pip install -r requirements.txt
```

如果网络慢，可使用国内镜像：

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 第四步：验证安装

```bash
python -c "import pyrealsense2 as rs; import cv2; import h5py; print('All OK')"
```

如果没有报错，说明环境配置成功。

---

## ▶️ 使用方法

### 基本运行

```bash
python record_d455.py
```

运行后会弹出 OpenCV 预览窗口，显示实时画面。

### 键盘操作

| 按键 | 功能 |
|------|------|
| `r` | 开始录制 / 停止录制 |
| `q` 或 `ESC` | 退出程序 |
| `+` / `=` | 增加曝光时间 |
| `-` | 减少曝光时间 |
| `z` | 增加增益 |
| `x` | 减少增益 |
| `a` | 切换 自动/手动 曝光 |
| `[` | 减少对比度 |
| `]` | 增加对比度 |

### 录制流程

1. 运行 `python record_d455.py`
2. 预览窗口出现后，调整曝光使画面清晰
3. 按 `r` 开始录制（先采集 1 秒 IMU 数据，再开始录图像）
4. 录制过程中左上角显示红色 "REC" 指示
5. 再按 `r` 停止录制
6. 程序自动将 HDF5 提取为 PNG 帧，然后删除 HDF5
7. 按 `q` 退出

---

## 📁 输出目录结构

录制完成后，在 `./recordings/` 下生成如下目录：

```
recordings/
└── litchi_A_001/              ← 自动递增编号
    ├── timestamps.txt         ← 所有帧的时间戳（纳秒）
    ├── camera_info.json       ← 相机内外参（JSON）
    ├── D455_A_StereoInertial.yaml  ← ORB-SLAM3 标定文件
    │
    ├── rgb/
    │   ├── data/              ← RGB 图像（PNG, 1280x720）
    │   │   ├── 1717xxx001.png
    │   │   ├── 1717xxx034.png
    │   │   └── ...
    │   └── data.csv           ← 时间戳-文件名索引
    │
    ├── depth/
    │   ├── data/              ← 深度图（16位 PNG, 1280x720）
    │   └── data.csv
    │
    └── mav0/
        ├── cam0/
        │   ├── data/          ← 左红外 IR1（PNG, 848x480）
        │   └── data.csv
        ├── cam1/
        │   ├── data/          ← 右红外 IR2（PNG, 848x480）
        │   └── data.csv
        └── imu0/
            └── data.csv       ← IMU 数据（陀螺仪+加速度计）
```

> **注意**：录制过程中会临时生成 `recording.h5`（HDF5 文件），提取完成后自动删除。

---

## ⚙️ 配置修改

打开 `record_d455.py`，修改顶部的 `CONFIG` 字典：

```python
CONFIG = {
    'PRESET': 'A',              # 'A'=高精度(1280x720), 'B'=实时(640x480)
    'OUTPUT_BASE': './recordings',  # 输出目录
    'DURATION': 120,            # 最长录制秒数，0=不限制
    'SHOW_PREVIEW': True,       # False=无头模式（不弹窗）
    'IMU_LEAD_TIME': 1.0,       # IMU 提前采集秒数

    'RGB': {
        'auto_exposure': True,  # False=手动曝光
        'exposure': 200,        # 手动曝光值(微秒)，仅 auto_exposure=False 生效
        'gain': 64,             # 增益 0-128
        'brightness': 0,        # 亮度 -64 到 64
        'contrast': 50,         # 对比度 0-100
        'auto_white_balance': True,
    },
}
```

### 两种预设模式

| 预设 | RGB 分辨率 | Depth/IR 分辨率 | 适用场景 |
|------|-----------|----------------|---------|
| A | 1280×720 @ 30fps | 848×480 @ 30fps | 高精度采集 |
| B | 640×480 @ 30fps | 640×480 @ 30fps | 实时预览、调试 |

---

## ❓ 常见问题

### Q: 提示"未找到 RealSense 设备"
- 检查 USB 线是否插紧，是否为 USB 3.0 线缆
- 换一个 USB 3.0 接口试试
- 运行 `rs-enumerate-devices` 确认 SDK 能识别设备
- 如果是 D455F，确认固件版本 ≥ 5.16

### Q: 提示"未找到 IMU (Motion Module)"
- D455 和 D435i 自带 IMU，D435 不带
- 如果是 D455F，确认固件支持 Motion Module

### Q: 录制时画面卡顿或丢帧
- 确认使用 USB 3.0（不是 USB 2.0）
- 关闭其他占用 USB 带宽的设备
- 尝试预设 B（640x480）降低带宽需求
- 将输出目录设在 SSD 上

### Q: pyrealsense2 安装失败
- 确认 Python 版本为 3.9-3.11
- Windows: 需要先安装 Visual C++ Build Tools
- 尝试预编译版本：`pip install pyrealsense2 --only-binary=pyrealsense2`

### Q: HDF5 文件很大怎么办？
- 录制结束后会自动提取并删除 HDF5
- 如果中途断电导致 HDF5 残留，可以手动运行提取：
  ```python
  # 在 Python 中执行
  from record_d455 import extract_frames_from_hdf5
  extract_frames_from_hdf5('./recordings/litchi_A_001/recording.h5',
                           './recordings/litchi_A_001/')
  ```

### Q: Linux 下如何使用？
- 安装 librealsense：参考 https://github.com/IntelRealSense/librealsense
- 安装 Python 包：`pip install pyrealsense2 opencv-python numpy h5py`
- 如果 pyrealsense2 没有预编译包，需要从源码编译 librealsense
- 需要配置 udev rules 让非 root 用户也能访问相机

---

## 📦 移植清单

将以下文件复制到目标电脑即可：

```
portable_recorder/
├── record_d455.py      ← 主程序（单文件，自包含）
├── requirements.txt    ← Python 依赖清单
└── 使用说明.md          ← 本文档
```

**额外需要在目标电脑上安装的**：
1. Intel RealSense SDK 2.0（驱动 + 运行时）
2. Python 3.9-3.11
3. `pip install -r requirements.txt`

---

## 🔬 录制数据的后续用途

录制的数据可以直接用于：
1. **ORB-SLAM3 位姿估计**：使用 `mav0/cam0/` + `mav0/cam1/` 的 IR 图像
2. **荔枝计数**：使用 `rgb/` + `depth/` + SLAM 轨迹进行 3D 计数
3. **相机标定验证**：查看 `camera_info.json` 中的内外参

生成的 `D455_A_StereoInertial.yaml` 可直接作为 ORB-SLAM3 的配置文件使用。
