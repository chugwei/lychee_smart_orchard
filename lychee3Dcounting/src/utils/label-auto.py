"""
YOLO检测 + GrabCut 半自动标注流水线 (鲁棒版)
修复了：1) GC_INIT_WITH_MASK 样本不足错误
        2) NumPy 溢出警告
        3) 多种图片格式支持
"""
import os
import cv2
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO

# ========== 配置区 ==========
IMAGE_DIR = "E:/BaiduNetdiskDownload/litchidata_475/litchidata_475/images/train"
OUTPUT_DIR = "E:/BaiduNetdiskDownload/litchidata_475/litchidata_475/images/train/grabcut_annotations"
YOLO_MODEL_PATH = "./lychee-yolov8m2.pt"
CONF_THRESHOLD = 0.5
GRABCUT_ITER = 3
MASK_ERODE_KERNEL = (3, 3)
SAVE_VIS = True
SAVE_MASKS = True
SAVE_COCO_JSON = True

# ========== 工具函数 ==========
def grabcut_from_bbox(img, bbox, iter_count=GRABCUT_ITER):
    x1, y1, x2, y2 = map(int, bbox)
    h, w = img.shape[:2]
    margin = 10
    x1_s = max(0, x1 - margin)
    y1_s = max(0, y1 - margin)
    x2_s = min(w, x2 + margin)
    y2_s = min(h, y2 + margin)

    roi = img[y1_s:y2_s, x1_s:x2_s]
    if roi.size == 0:
        return np.zeros((h, w), dtype=np.uint8)

    # 初始化
    mask = np.zeros(roi.shape[:2], np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    rect = (margin, margin, x2 - x1, y2 - y1)

    # 第一遍：矩形初始化
    cv2.grabCut(roi, mask, rect, bgd_model, fgd_model, 1, cv2.GC_INIT_WITH_RECT)

    # 准备先验标记
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    red_mask1 = cv2.inRange(hsv_roi, (0, 50, 50), (10, 255, 255))
    red_mask2 = cv2.inRange(hsv_roi, (170, 50, 50), (180, 255, 255))
    red_mask = red_mask1 | red_mask2

    # 标记前景：红色像素 → GC_FGD
    fgd_pixels = red_mask > 0
    # 标记背景：边缘像素 → GC_BGD
    bgd_mask = np.zeros_like(mask, dtype=bool)
    bgd_mask[:margin, :] = True
    bgd_mask[-margin:, :] = True
    bgd_mask[:, :margin] = True
    bgd_mask[:, -margin:] = True

    # 安全检查：确保前后景样本都不为空
    has_fgd = np.any(fgd_pixels)
    has_bgd = np.any(bgd_mask)

    if has_fgd and has_bgd:
        # 有足够的先验，注入先验后再次迭代
        mask[fgd_pixels] = cv2.GC_FGD
        mask[bgd_mask] = cv2.GC_BGD
        try:
            cv2.grabCut(roi, mask, None, bgd_model, fgd_model, iter_count - 1, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            # 如果依然失败（极少情况），只依赖第一次矩形结果
            pass
    else:
        # 先验不足，直接使用第一次矩形迭代的结果（已经迭代了1次）
        # 不再进行第二次迭代
        pass

    # 生成二值掩膜
    instance_mask = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)

    # 映射回全图
    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[y1_s:y2_s, x1_s:x2_s] = instance_mask

    # 轻微腐蚀
    kernel = np.ones(MASK_ERODE_KERNEL, np.uint8)
    full_mask = cv2.erode(full_mask, kernel, iterations=1)

    return full_mask

def mask_to_rle(mask):
    mask = np.asfortranarray(mask.astype(np.uint8))
    rle = cv2.imencode('.png', mask)[1]
    return rle.tobytes().hex()

# ========== 主流程 ==========
def main():
    model = YOLO(YOLO_MODEL_PATH)

    # 支持 jpg/png/jpeg
    img_exts = (".jpg", ".jpeg", ".png")
    image_files = [p for p in Path(IMAGE_DIR).iterdir() if p.suffix.lower() in img_exts]
    if not image_files:
        print(f"错误：在 {IMAGE_DIR} 中未找到任何图片文件 (jpg/jpeg/png)")
        return
    image_paths = sorted(image_files)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    mask_dir = os.path.join(OUTPUT_DIR, "masks")
    vis_dir = os.path.join(OUTPUT_DIR, "visuals")
    if SAVE_MASKS:
        os.makedirs(mask_dir, exist_ok=True)
    if SAVE_VIS:
        os.makedirs(vis_dir, exist_ok=True)

    coco_annotations = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "lychee", "supercategory": "fruit"}]
    }
    annotation_id = 0

    for img_path in tqdm(image_paths, desc="处理图片"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        image_id = img_path.stem if img_path.stem.isdigit() else abs(hash(img_path.stem)) % (10**8)

        results = model(img, conf=CONF_THRESHOLD, verbose=False)
        boxes = results[0].boxes

        # 使用 uint16 以避免溢出警告（实例数 * 50 可能 > 255）
        combined_mask = np.zeros((h, w), dtype=np.uint16)
        instance_id = 0

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])

            mask = grabcut_from_bbox(img, (x1, y1, x2, y2))

            # 给每个实例分配一个灰度值（1-255循环），用于可视化区分
            gray_val = 50 + (instance_id * 30) % 206  # 范围 50-255
            combined_mask[mask > 0] = gray_val

            if SAVE_MASKS:
                single_mask_name = f"{img_path.stem}_instance{instance_id:02d}.png"
                cv2.imwrite(os.path.join(mask_dir, single_mask_name), mask)

            # COCO 标注
            rle = mask_to_rle(mask)
            ys, xs = np.where(mask > 0)
            if len(xs) > 0:
                coco_bbox = [int(xs.min()), int(ys.min()),
                             int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
                area = int(len(xs))
            else:
                coco_bbox = [0, 0, 1, 1]
                area = 1
            coco_annotations["annotations"].append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": 1,
                "segmentation": {"size": [h, w], "counts": rle},
                "bbox": coco_bbox,
                "area": area,
                "iscrowd": 0,
                "confidence": conf
            })
            annotation_id += 1
            instance_id += 1

        # 保存可视化图（将 uint16 转为 uint8 显示）
        if SAVE_VIS:
            vis_img = img.copy()
            # 将 combined_mask 映射到 0-255 显示
            overlay = np.zeros_like(vis_img)
            if instance_id > 0:
                # 归一化到 0-255
                overlay[:, :, 1] = (combined_mask * 255 // combined_mask.max()).astype(np.uint8)
            vis_img = cv2.addWeighted(vis_img, 0.6, overlay, 0.4, 0)
            cv2.imwrite(os.path.join(vis_dir, f"{img_path.stem}_grabcut.png"), vis_img)

        coco_annotations["images"].append({
            "id": image_id,
            "file_name": img_path.name,
            "width": w,
            "height": h
        })

    if SAVE_COCO_JSON:
        json_path = os.path.join(OUTPUT_DIR, "annotations_coco.json")
        with open(json_path, 'w') as f:
            json.dump(coco_annotations, f, indent=2)
        print(f"\n✅ COCO 格式标注已保存至 {json_path}")

    print("✅ 所有处理完成！")

if __name__ == "__main__":
    main()