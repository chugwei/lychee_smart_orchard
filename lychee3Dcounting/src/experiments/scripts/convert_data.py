"""
Convert LabelMe JSON dataset to YOLO detection, YOLO segmentation, COCO, and U-Net mask formats.
Usage: python convert_data.py
"""
import json
import os
import glob
import shutil
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw

DATASET_DIR = r"E:\Myprojects\Litchi\merged_dataset_with_neg"
OUTPUT_DIR = r"E:\Myprojects\Litchi\experiments\data"

CLASSES = ["litchi"]
CLASS_MAP = {"litchi": 0}


def polygon_to_bbox(points):
    """Convert polygon points to YOLO bbox format (x_center, y_center, w, h) normalized."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    return x_min, y_min, x_max, y_max


def process_single_json(json_path, img_w, img_h):
    """Parse one LabelMe JSON, return list of (class_id, bbox, polygon_points)."""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    annotations = []
    for shape in data.get("shapes", []):
        if shape["label"] not in CLASS_MAP:
            continue
        class_id = CLASS_MAP[shape["label"]]
        points = shape["points"]

        # bounding box
        x_min, y_min, x_max, y_max = polygon_to_bbox(points)
        x_center = (x_min + x_max) / 2.0 / img_w
        y_center = (y_min + y_max) / 2.0 / img_h
        w = (x_max - x_min) / img_w
        h = (y_max - y_min) / img_h

        # normalized polygon points
        norm_points = []
        for px, py in points:
            norm_points.append((px / img_w, py / img_h))

        annotations.append({
            "class_id": class_id,
            "bbox": (x_center, y_center, w, h),
            "polygon": norm_points,
            "abs_points": points,
            "bbox_abs": (x_min, y_min, x_max, y_max),
        })
    return annotations


# ============================================================
# 1. YOLO Detection Format
# ============================================================
def convert_to_yolo_detection():
    print("=" * 60)
    print("Converting to YOLO Detection format...")
    out_dir = os.path.join(OUTPUT_DIR, "yolo_det")
    for split in ["train", "val", "test"]:
        img_dir = os.path.join(out_dir, split, "images")
        lbl_dir = os.path.join(out_dir, split, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        src_split = os.path.join(DATASET_DIR, split)
        jsons = glob.glob(os.path.join(src_split, "*.json"))
        count = 0
        for jp in jsons:
            with open(jp, 'r', encoding='utf-8') as f:
                data = json.load(f)
            img_file = data.get("imagePath", os.path.basename(jp).replace(".json", ".jpg"))
            img_path = os.path.join(src_split, img_file)
            if not os.path.exists(img_path):
                continue
            img_w = data.get("imageWidth", 0)
            img_h = data.get("imageHeight", 0)
            if img_w == 0 or img_h == 0:
                img = Image.open(img_path)
                img_w, img_h = img.size

            anns = process_single_json(jp, img_w, img_h)

            # copy image
            dst_img = os.path.join(img_dir, img_file)
            if not os.path.exists(dst_img):
                shutil.copy2(img_path, dst_img)

            # write label
            stem = os.path.splitext(img_file)[0]
            lbl_path = os.path.join(lbl_dir, stem + ".txt")
            with open(lbl_path, 'w') as f:
                for ann in anns:
                    cx, cy, w, h = ann["bbox"]
                    f.write(f"{ann['class_id']} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
            count += 1
        print(f"  {split}: {count} images converted")

    # YAML config
    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, 'w') as f:
        f.write(f"path: {os.path.abspath(out_dir)}\n")
        f.write(f"train: train/images\n")
        f.write(f"val: val/images\n")
        f.write(f"test: test/images\n")
        f.write(f"\nnc: {len(CLASSES)}\n")
        f.write(f"names: {CLASSES}\n")
    print(f"  YAML saved: {yaml_path}")


# ============================================================
# 2. YOLO Segmentation Format
# ============================================================
def convert_to_yolo_segmentation():
    print("=" * 60)
    print("Converting to YOLO Segmentation format...")
    out_dir = os.path.join(OUTPUT_DIR, "yolo_seg")
    for split in ["train", "val", "test"]:
        img_dir = os.path.join(out_dir, split, "images")
        lbl_dir = os.path.join(out_dir, split, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        src_split = os.path.join(DATASET_DIR, split)
        jsons = glob.glob(os.path.join(src_split, "*.json"))
        count = 0
        for jp in jsons:
            with open(jp, 'r', encoding='utf-8') as f:
                data = json.load(f)
            img_file = data.get("imagePath", os.path.basename(jp).replace(".json", ".jpg"))
            img_path = os.path.join(src_split, img_file)
            if not os.path.exists(img_path):
                continue
            img_w = data.get("imageWidth", 0)
            img_h = data.get("imageHeight", 0)
            if img_w == 0 or img_h == 0:
                img = Image.open(img_path)
                img_w, img_h = img.size

            anns = process_single_json(jp, img_w, img_h)

            dst_img = os.path.join(img_dir, img_file)
            if not os.path.exists(dst_img):
                shutil.copy2(img_path, dst_img)

            stem = os.path.splitext(img_file)[0]
            lbl_path = os.path.join(lbl_dir, stem + ".txt")
            with open(lbl_path, 'w') as f:
                for ann in anns:
                    pts_str = " ".join(f"{px:.6f} {py:.6f}" for px, py in ann["polygon"])
                    f.write(f"{ann['class_id']} {pts_str}\n")
            count += 1
        print(f"  {split}: {count} images converted")

    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, 'w') as f:
        f.write(f"path: {os.path.abspath(out_dir)}\n")
        f.write(f"train: train/images\n")
        f.write(f"val: val/images\n")
        f.write(f"test: test/images\n")
        f.write(f"\nnc: {len(CLASSES)}\n")
        f.write(f"names: {CLASSES}\n")
    print(f"  YAML saved: {yaml_path}")


# ============================================================
# 3. COCO Format (for Mask R-CNN)
# ============================================================
def convert_to_coco():
    print("=" * 60)
    print("Converting to COCO format...")
    out_dir = os.path.join(OUTPUT_DIR, "coco")
    os.makedirs(out_dir, exist_ok=True)

    for split in ["train", "val", "test"]:
        src_split = os.path.join(DATASET_DIR, split)
        jsons = sorted(glob.glob(os.path.join(src_split, "*.json")))

        coco = {
            "images": [],
            "annotations": [],
            "categories": [{"id": 0, "name": "litchi", "supercategory": "fruit"}]
        }
        ann_id = 0
        img_id = 0

        # copy images to split/images/
        img_out = os.path.join(out_dir, split, "images")
        os.makedirs(img_out, exist_ok=True)

        for jp in jsons:
            with open(jp, 'r', encoding='utf-8') as f:
                data = json.load(f)
            img_file = data.get("imagePath", os.path.basename(jp).replace(".json", ".jpg"))
            img_path = os.path.join(src_split, img_file)
            if not os.path.exists(img_path):
                continue
            img_w = data.get("imageWidth", 0)
            img_h = data.get("imageHeight", 0)
            if img_w == 0 or img_h == 0:
                img = Image.open(img_path)
                img_w, img_h = img.size

            anns = process_single_json(jp, img_w, img_h)

            dst_img = os.path.join(img_out, img_file)
            if not os.path.exists(dst_img):
                shutil.copy2(img_path, dst_img)

            coco["images"].append({
                "id": img_id,
                "file_name": img_file,
                "width": img_w,
                "height": img_h,
            })
            for ann in anns:
                x_min, y_min, x_max, y_max = ann["bbox_abs"]
                bw = x_max - x_min
                bh = y_max - y_min
                # flatten polygon for COCO segmentation field
                seg = []
                for px, py in ann["abs_points"]:
                    seg.extend([px, py])
                coco["annotations"].append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 0,
                    "bbox": [x_min, y_min, bw, bh],
                    "area": bw * bh,
                    "segmentation": [seg],
                    "iscrowd": 0,
                })
                ann_id += 1
            img_id += 1

        coco_path = os.path.join(out_dir, f"{split}.json")
        with open(coco_path, 'w') as f:
            json.dump(coco, f)
        print(f"  {split}: {img_id} images, {ann_id} annotations -> {coco_path}")


# ============================================================
# 4. Binary Masks (for U-Net)
# ============================================================
def convert_to_masks():
    print("=" * 60)
    print("Converting to binary mask format (for U-Net)...")
    mask_dir = os.path.join(OUTPUT_DIR, "unet")
    TARGET_SIZE = 512

    for split in ["train", "val", "test"]:
        src_split = os.path.join(DATASET_DIR, split)
        jsons = sorted(glob.glob(os.path.join(src_split, "*.json")))

        img_out = os.path.join(mask_dir, split, "images")
        msk_out = os.path.join(mask_dir, split, "masks")
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(msk_out, exist_ok=True)

        count = 0
        for jp in jsons:
            with open(jp, 'r', encoding='utf-8') as f:
                data = json.load(f)
            img_file = data.get("imagePath", os.path.basename(jp).replace(".json", ".jpg"))
            img_path = os.path.join(src_split, img_file)
            if not os.path.exists(img_path):
                continue

            img_w = data.get("imageWidth", 0)
            img_h = data.get("imageHeight", 0)
            if img_w == 0 or img_h == 0:
                img = Image.open(img_path)
                img_w, img_h = img.size

            anns = process_single_json(jp, img_w, img_h)

            # resize image
            img = Image.open(img_path).convert("RGB")
            img_resized = img.resize((TARGET_SIZE, TARGET_SIZE), Image.BILINEAR)
            img_resized.save(os.path.join(img_out, img_file))

            # create mask
            mask = Image.new("L", (img_w, img_h), 0)
            draw = ImageDraw.Draw(mask)
            for ann in anns:
                pts = [(p[0], p[1]) for p in ann["abs_points"]]
                if len(pts) >= 3:
                    draw.polygon(pts, fill=255)
            mask_resized = mask.resize((TARGET_SIZE, TARGET_SIZE), Image.NEAREST)
            stem = os.path.splitext(img_file)[0]
            mask_resized.save(os.path.join(msk_out, stem + ".png"))
            count += 1
        print(f"  {split}: {count} image-mask pairs created ({TARGET_SIZE}x{TARGET_SIZE})")


if __name__ == "__main__":
    convert_to_yolo_detection()
    convert_to_yolo_segmentation()
    convert_to_coco()
    convert_to_masks()
    print("\nAll conversions complete!")
