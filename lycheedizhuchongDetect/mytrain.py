# mytrain.py
# 地主虫检测快速训练入口 — 使用改进后的 C3_GhostDynamicConv + EMA 模型
import train

if __name__ == "__main__":
    args = {
        "cfg": "models/yolov5s_C3_GhostDynamicConv_EMA3.yaml",  # 改进模型配置
        "data": "data.yaml",                                     # 数据集配置
        "epochs": 200,                                           # 训练轮数
        "batch_size": 16,                                        # 批次大小
        "imgsz": 640,                                            # 输入图像尺寸
    }
    train.run(**args)