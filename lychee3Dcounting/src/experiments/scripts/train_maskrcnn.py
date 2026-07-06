"""
Mask R-CNN training for litchi instance segmentation.
Supports: train from scratch, continue from checkpoint.
Metrics: loss, COCO mAP (bbox/segm), mIoU.
Output: results.json + report.md
"""
import os
import sys
import time
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from pycocotools.coco import COCO
from pycocotools import mask as coco_mask
from pycocotools.cocoeval import COCOeval
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
import transforms as T

# ── Config ──────────────────────────────────────────────────
DATA_DIR = r"E:\Myprojects\Litchi\experiments\data\coco"
SAVE_DIR = r"E:\Myprojects\Litchi\experiments\results\maskrcnn_{backbone}"
BATCH_SIZE = 1
LR = 0.001
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 0
NUM_CLASSES = 2       # background + litchi
MAX_IMG_SIZE = 640


# ── Dataset ─────────────────────────────────────────────────
def resize_image_and_annotations(img, anns, img_info, max_size=640):
    orig_w, orig_h = img.size
    scale = min(max_size / orig_w, max_size / orig_h, 1.0)
    if scale < 1.0:
        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
        img = img.resize((new_w, new_h), Image.BILINEAR)
        new_anns = []
        for ann in anns:
            new_ann = dict(ann)
            x, y, w, h = ann["bbox"]
            new_ann["bbox"] = [x * scale, y * scale, w * scale, h * scale]
            new_ann["area"] = ann["area"] * scale * scale
            if isinstance(ann["segmentation"], list):
                new_seg = []
                for seg in ann["segmentation"]:
                    scaled = []
                    for i in range(0, len(seg), 2):
                        scaled.extend([seg[i] * scale, seg[i + 1] * scale])
                    new_seg.append(scaled)
                new_ann["segmentation"] = new_seg
            new_anns.append(new_ann)
        return img, new_anns, {"width": new_w, "height": new_h}
    return img, anns, img_info


class CocoLitchiDataset(Dataset):
    def __init__(self, split, transforms=None):
        self.coco = COCO(os.path.join(DATA_DIR, f"{split}.json"))
        self.img_dir = os.path.join(DATA_DIR, split, "images")
        self.ids = list(sorted(self.coco.imgs.keys()))
        self.transforms = transforms

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        img = Image.open(os.path.join(self.img_dir, img_info["file_name"])).convert("RGB")
        anns = self.coco.loadAnns(self.coco.getAnnIds(imgIds=img_id))
        img, anns, img_info = resize_image_and_annotations(img, anns, img_info, MAX_IMG_SIZE)

        boxes, masks, labels, areas, iscrowd = [], [], [], [], []
        img_w, img_h = img_info["width"], img_info["height"]

        for ann in anns:
            x, y, w, h = ann["bbox"]
            x, y = max(0, x), max(0, y)
            x2, y2 = min(x + w, img_w), min(y + h, img_h)
            w, h = x2 - x, y2 - y
            if w < 1 or h < 1:
                continue
            boxes.append([x, y, x2, y2])
            labels.append(ann["category_id"] + 1)
            areas.append(w * h)
            iscrowd.append(ann.get("iscrowd", 0))

            if isinstance(ann["segmentation"], list):
                clipped_seg = []
                for seg in ann["segmentation"]:
                    clipped = [max(0, min(seg[i], img_w - 1)) if i % 2 == 0
                               else max(0, min(seg[i], img_h - 1))
                               for i in range(len(seg))]
                    if len(clipped) >= 6:
                        clipped_seg.append(clipped)
                if not clipped_seg:
                    continue
                rles = coco_mask.frPyObjects(clipped_seg, img_h, img_w)
                rle = coco_mask.merge(rles)
            else:
                rle = ann["segmentation"]
            m = coco_mask.decode(rle)
            if m.ndim == 3:
                m = m[:, :, 0]
            masks.append(m)

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            masks = torch.zeros((0, img_h, img_w), dtype=torch.uint8)
            labels = torch.zeros((0,), dtype=torch.int64)
            areas = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            masks = torch.as_tensor(np.stack(masks), dtype=torch.uint8)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            areas = torch.as_tensor(areas, dtype=torch.float32)
            iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)

        target = {
            "boxes": boxes, "labels": labels, "masks": masks,
            "image_id": torch.tensor([img_id]),
            "area": areas, "iscrowd": iscrowd,
        }
        if self.transforms:
            img, target = self.transforms(img, target)
        return img, target


def get_transform(train):
    t = [T.ToTensor()]
    if train:
        t.append(T.RandomHorizontalFlip(0.5))
    return T.Compose(t)


# ── Model ───────────────────────────────────────────────────
def get_model(backbone="resnet50"):
    if backbone == "resnet101":
        backbone_net = resnet_fpn_backbone('resnet101', weights="DEFAULT", trainable_layers=3)
        model = MaskRCNN(backbone_net, num_classes=91)
    else:
        model = maskrcnn_resnet50_fpn(weights="DEFAULT")

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, NUM_CLASSES)
    return model


# ── Training ────────────────────────────────────────────────
def train_one_epoch(model, optimizer, data_loader, device, epoch):
    model.train()
    total_loss, num_batches = 0, 0
    t0 = time.time()
    for i, (images, targets) in enumerate(data_loader):
        images = list(img.to(device) for img in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        optimizer.zero_grad()
        losses.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += losses.item()
        num_batches += 1
        if (i + 1) % 500 == 0:
            print(f"  Epoch {epoch}: {i+1}/{len(data_loader)}, "
                  f"loss={losses.item():.4f}, {time.time()-t0:.0f}s")
    return total_loss / max(num_batches, 1)


# ── Evaluation ──────────────────────────────────────────────
@torch.no_grad()
def evaluate_loss(model, data_loader, device):
    model.train()  # need train mode to get losses
    total_loss, n = 0, 0
    for images, targets in data_loader:
        images = list(img.to(device) for img in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)
        total_loss += sum(loss.item() for loss in loss_dict.values())
        n += 1
    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate_coco(model, data_loader, device, iou_type="bbox"):
    """COCO evaluation for bbox or segm."""
    model.eval()
    coco_results = []
    for images, targets in data_loader:
        images = list(img.to(device) for img in images)
        outputs = model(images)
        for output, target in zip(outputs, targets):
            img_id = target["image_id"].item()
            scores = output["scores"].cpu().numpy()
            labels = output["labels"].cpu().numpy()
            boxes = output["boxes"].cpu().numpy()
            masks_pred = output["masks"].cpu().numpy()

            for i in range(len(boxes)):
                if scores[i] < 0.05:
                    continue
                x1, y1, x2, y2 = boxes[i]
                result = {
                    "image_id": img_id,
                    "category_id": labels[i] - 1,
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(scores[i]),
                }
                if iou_type == "segm":
                    m = masks_pred[i, 0] > 0.5
                    rle = coco_mask.encode(np.asfortranarray(m.astype(np.uint8)))
                    rle["counts"] = rle["counts"].decode("utf-8")
                    result["segmentation"] = rle
                coco_results.append(result)

    if not coco_results:
        return {"mAP": 0.0, "mAP50": 0.0, "mAP75": 0.0}

    coco_gt = data_loader.dataset.coco
    coco_dt = coco_gt.loadRes(coco_results)
    coco_eval = COCOeval(coco_gt, coco_dt, iou_type)
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    return {
        "mAP": float(coco_eval.stats[0]),
        "mAP50": float(coco_eval.stats[1]),
        "mAP75": float(coco_eval.stats[2]),
    }


@torch.no_grad()
def evaluate_miou(model, data_loader, device, score_thresh=0.5):
    """Compute mask IoU (mIoU) on the dataset."""
    model.eval()
    total_iou, count = 0.0, 0
    for images, targets in data_loader:
        images = list(img.to(device) for img in images)
        outputs = model(images)
        for output, target in zip(outputs, targets):
            gt_masks = target["masks"].numpy()
            if gt_masks.shape[0] == 0:
                continue
            gt_union = np.any(gt_masks > 0, axis=0).astype(np.uint8)

            pred_masks = output["masks"].cpu().numpy()
            scores = output["scores"].cpu().numpy()
            pred_union = np.zeros_like(gt_union)
            for i in range(len(pred_masks)):
                if scores[i] >= score_thresh:
                    pred_union |= (pred_masks[i, 0] > 0.5).astype(np.uint8)

            inter = np.logical_and(gt_union, pred_union).sum()
            union = np.logical_or(gt_union, pred_union).sum()
            if union > 0:
                total_iou += inter / union
                count += 1

    return total_iou / max(count, 1)


# ── Markdown Report ─────────────────────────────────────────
def generate_report(results, save_dir):
    """Generate a markdown report with all key metrics."""
    model_name = results["model"]
    history = results["history"]
    val_metrics = results.get("val_coco_metrics_bbox", {})
    val_segm = results.get("val_coco_metrics_segm", {})
    test_metrics = results.get("test_coco_metrics_bbox", {})
    test_segm = results.get("test_coco_metrics_segm", {})
    val_miou = results.get("val_mIoU", 0)
    test_miou = results.get("test_mIoU", 0)

    # Find best epoch
    best_epoch = min(history, key=lambda x: x["val_loss"])

    lines = []
    lines.append(f"# {model_name} 训练报告\n")
    lines.append("## 实验配置\n")
    lines.append(f"| 参数 | 值 |")
    lines.append(f"|------|-----|")
    lines.append(f"| 模型 | {model_name} |")
    lines.append(f"| 数据集 | Litchi Instance Segmentation (COCO) |")
    lines.append(f"| 训练集 | {results.get('train_images', 'N/A')} 张图片 |")
    lines.append(f"| 验证集 | {results.get('val_images', 'N/A')} 张图片 |")
    lines.append(f"| 测试集 | {results.get('test_images', 'N/A')} 张图片 |")
    lines.append(f"| 类别数 | {NUM_CLASSES} (背景 + 荔枝) |")
    lines.append(f"| 总Epoch | {results['epochs']} |")
    lines.append(f"| Batch Size | {results['batch_size']} |")
    lines.append(f"| 初始学习率 | {results['lr']} |")
    lines.append(f"| 设备 | {DEVICE} |")
    if results.get("continued_from"):
        lines.append(f"| 继续训练起点 | Epoch {results['continued_from']} |")
    lines.append(f"| 训练总时长 | {results.get('training_time_sec', 0)/3600:.1f} 小时 |")
    lines.append("")

    # Key metrics summary
    lines.append("## 关键指标\n")
    lines.append(f"| 指标 | Val | Test |")
    lines.append(f"|------|-----|------|")
    lines.append(f"| mAP (bbox) | {val_metrics.get('mAP', 0):.4f} | {test_metrics.get('mAP', 0):.4f} |")
    lines.append(f"| mAP50 (bbox) | {val_metrics.get('mAP50', 0):.4f} | {test_metrics.get('mAP50', 0):.4f} |")
    lines.append(f"| mAP75 (bbox) | {val_metrics.get('mAP75', 0):.4f} | {test_metrics.get('mAP75', 0):.4f} |")
    lines.append(f"| mAP (segm) | {val_segm.get('mAP', 0):.4f} | {test_segm.get('mAP', 0):.4f} |")
    lines.append(f"| mAP50 (segm) | {val_segm.get('mAP50', 0):.4f} | {test_segm.get('mAP50', 0):.4f} |")
    lines.append(f"| mAP75 (segm) | {val_segm.get('mAP75', 0):.4f} | {test_segm.get('mAP75', 0):.4f} |")
    lines.append(f"| mIoU | {val_miou:.4f} | {test_miou:.4f} |")
    lines.append(f"| Best Val Loss | {best_epoch['val_loss']:.4f} (Epoch {best_epoch['epoch']}) | - |")
    lines.append("")

    # Training history
    lines.append("## 训练过程\n")
    lines.append(f"| Epoch | Train Loss | Val Loss |")
    lines.append(f"|-------|-----------|----------|")
    for h in history:
        marker = " **best**" if h["epoch"] == best_epoch["epoch"] else ""
        lines.append(f"| {h['epoch']} | {h['train_loss']:.4f} | {h['val_loss']:.4f}{marker} |")
    lines.append("")

    md_path = os.path.join(save_dir, "report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Report saved to {md_path}")
    return md_path


# ── Continue Training ───────────────────────────────────────
def continue_training(backbone="resnet50", total_epochs=50, lr=0.0005):
    """Continue training from existing checkpoint up to total_epochs."""
    save_dir = SAVE_DIR.format(backbone=backbone)
    checkpoint_path = os.path.join(save_dir, "best_model.pth")

    if not os.path.exists(checkpoint_path):
        print(f"No checkpoint found at {checkpoint_path}")
        return

    # Load previous results
    results_path = os.path.join(save_dir, "results.json")
    prev_results = {}
    if os.path.exists(results_path):
        with open(results_path, 'r') as f:
            prev_results = json.load(f)

    prev_epochs = prev_results.get("epochs", 20)
    start_epoch = prev_epochs + 1
    prev_history = prev_results.get("history", [])

    print(f"\n{'='*60}")
    print(f"Continue Training Mask R-CNN ({backbone}-FPN)")
    print(f"Epoch {start_epoch} -> {total_epochs}  (lr={lr})")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"{'='*60}")

    # Data
    train_ds = CocoLitchiDataset("train", get_transform(train=True))
    val_ds = CocoLitchiDataset("val", get_transform(train=False))
    test_ds = CocoLitchiDataset("test", get_transform(train=False))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, collate_fn=lambda x: tuple(zip(*x)),
                              pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, collate_fn=lambda x: tuple(zip(*x)),
                            pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, collate_fn=lambda x: tuple(zip(*x)),
                             pin_memory=True)

    # Model
    model = get_model(backbone)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    model.to(DEVICE)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)

    best_val_loss = prev_results.get("best_val_loss", float('inf'))
    history = list(prev_history)

    # ── Training loop ──
    start_time = time.time()
    for epoch in range(start_epoch, total_epochs + 1):
        train_loss = train_one_epoch(model, optimizer, train_loader, DEVICE, epoch)
        val_loss = evaluate_loss(model, val_loader, DEVICE)
        scheduler.step()

        print(f"Epoch {epoch}/{total_epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  -> Best model saved (Val Loss: {best_val_loss:.4f})")

    elapsed = time.time() - start_time
    print(f"\nTraining done in {elapsed/60:.1f} min")

    # ── Final evaluation ──
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))

    print("\n[Val] COCO bbox mAP ...")
    val_bbox = evaluate_coco(model, val_loader, device=DEVICE, iou_type="bbox")
    print("\n[Val] COCO segm mAP ...")
    val_segm = evaluate_coco(model, val_loader, device=DEVICE, iou_type="segm")
    print("\n[Val] mIoU ...")
    val_miou = evaluate_miou(model, val_loader, device=DEVICE)

    print("\n[Test] COCO bbox mAP ...")
    test_bbox = evaluate_coco(model, test_loader, device=DEVICE, iou_type="bbox")
    print("\n[Test] COCO segm mAP ...")
    test_segm = evaluate_coco(model, test_loader, device=DEVICE, iou_type="segm")
    print("\n[Test] mIoU ...")
    test_miou = evaluate_miou(model, test_loader, device=DEVICE)

    # ── Save results ──
    results = {
        "model": f"Mask R-CNN ({backbone}-FPN)",
        "backbone": backbone,
        "epochs": total_epochs,
        "batch_size": BATCH_SIZE,
        "lr": lr,
        "continued_from": prev_epochs,
        "training_time_sec": prev_results.get("training_time_sec", 0) + elapsed,
        "continued_time_sec": elapsed,
        "best_val_loss": best_val_loss,
        "train_images": len(train_ds),
        "val_images": len(val_ds),
        "test_images": len(test_ds),
        "val_coco_metrics_bbox": val_bbox,
        "val_coco_metrics_segm": val_segm,
        "val_mIoU": val_miou,
        "test_coco_metrics_bbox": test_bbox,
        "test_coco_metrics_segm": test_segm,
        "test_mIoU": test_miou,
        "history": history,
    }
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    generate_report(results, save_dir)
    return results


# ── Entry ───────────────────────────────────────────────────
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "train"
    backbone = sys.argv[2] if len(sys.argv) > 2 else "resnet50"
    if mode == "continue":
        total = int(sys.argv[3]) if len(sys.argv) > 3 else 50
        continue_training(backbone, total_epochs=total)
    else:
        print("Use: python train_maskrcnn.py continue [backbone] [total_epochs]")
