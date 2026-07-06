"""
Analyze all training results and generate markdown report.
"""
import os
import json
import glob

RESULTS_DIR = r"E:\Myprojects\Litchi\experiments\results"
OUTPUT_MD = r"E:\Myprojects\Litchi\experiments\experiment_report.md"


def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)


def find_results():
    """Find all results.json files."""
    results = {}
    for d in sorted(os.listdir(RESULTS_DIR)):
        rpath = os.path.join(RESULTS_DIR, d, "results.json")
        if os.path.exists(rpath):
            results[d] = load_json(rpath)
    return results


def format_time(seconds):
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}min"
    else:
        return f"{seconds/3600:.1f}h"


def generate_report(results):
    lines = []
    lines.append("# Litchi Detection & Segmentation Experiment Report\n")
    lines.append(f"**Dataset**: merged_dataset_with_neg")
    lines.append(f"**Train/Val/Test**: 5338 / 668 / 667 images")
    lines.append(f"**Class**: litchi (single class)")
    lines.append(f"**Negative samples**: 701 images (no litchi)")
    lines.append(f"**Total annotations**: 146,750 polygon masks\n")

    # ========== Summary Table ==========
    lines.append("## Summary\n")

    # Segmentation models
    seg_models = {k: v for k, v in results.items() if "unet" in k or "maskrcnn" in k}
    det_models = {k: v for k, v in results.items() if "yolo" in k}

    if seg_models:
        lines.append("### Segmentation Models (50 epochs)\n")
        lines.append("| Model | Backbone | Val IoU | Val Dice | Test IoU | Test Dice | Time |")
        lines.append("|-------|----------|---------|----------|----------|-----------|------|")
        for name, r in seg_models.items():
            if "unet" in name:
                test = r.get("test_metrics", {})
                lines.append(
                    f"| U-Net | ResNet-34 | {r.get('best_val_iou', 0):.4f} | "
                    f"{test.get('dice', 0):.4f} | {test.get('iou', 0):.4f} | "
                    f"{test.get('dice', 0):.4f} | {format_time(r.get('training_time_sec', 0))} |"
                )
            elif "maskrcnn" in name:
                backbone = r.get("backbone", "?")
                val_coco = r.get("val_coco_metrics", {})
                test_coco = r.get("test_coco_metrics", {})
                lines.append(
                    f"| Mask R-CNN | {backbone}-FPN | - | - | "
                    f"mAP: {test_coco.get('mAP', 0):.4f} | "
                    f"mAP50: {test_coco.get('mAP50', 0):.4f} | "
                    f"{format_time(r.get('training_time_sec', 0))} |"
                )
        lines.append("")

    if det_models:
        lines.append("### Detection Models (200 epochs)\n")
        lines.append("| Model | Size | mAP50 | mAP50-95 | Precision | Recall | Time |")
        lines.append("|-------|------|-------|----------|-----------|--------|------|")
        for name, r in sorted(det_models.items()):
            test = r.get("test_metrics", {})
            size = "S" if "s" in name.split("v")[-1] else "M"
            model_family = name.replace("s", "").replace("m", "")
            lines.append(
                f"| {name.upper()} | {size} | "
                f"{test.get('mAP50', 0):.4f} | {test.get('mAP50-95', 0):.4f} | "
                f"{test.get('precision', 0):.4f} | {test.get('recall', 0):.4f} | "
                f"{format_time(r.get('training_time_sec', 0))} |"
            )
        lines.append("")

    # ========== Detailed Results ==========
    lines.append("## Detailed Results\n")

    for name, r in results.items():
        lines.append(f"### {name}\n")
        lines.append(f"- **Model**: {r.get('model', name)}")
        lines.append(f"- **Epochs**: {r.get('epochs', '?')}")
        lines.append(f"- **Batch size**: {r.get('batch_size', '?')}")
        lines.append(f"- **Image size**: {r.get('img_size', '?')}")
        lines.append(f"- **Training time**: {format_time(r.get('training_time_sec', 0))}")

        if "unet" in name:
            test = r.get("test_metrics", {})
            lines.append(f"- **Test IoU**: {test.get('iou', 0):.4f}")
            lines.append(f"- **Test Dice**: {test.get('dice', 0):.4f}")
            lines.append(f"- **Test Precision**: {test.get('precision', 0):.4f}")
            lines.append(f"- **Test Recall**: {test.get('recall', 0):.4f}")

            # Training curve summary
            history = r.get("history", [])
            if history:
                lines.append(f"- **Final train loss**: {history[-1].get('loss', 0):.4f}")
                lines.append(f"- **Best val IoU epoch**: {max(history, key=lambda x: x.get('val_iou', 0))['epoch']}")

        elif "maskrcnn" in name:
            val_coco = r.get("val_coco_metrics", {})
            test_coco = r.get("test_coco_metrics", {})
            lines.append(f"- **Val mAP**: {val_coco.get('mAP', 0):.4f}")
            lines.append(f"- **Val mAP50**: {val_coco.get('mAP50', 0):.4f}")
            lines.append(f"- **Test mAP**: {test_coco.get('mAP', 0):.4f}")
            lines.append(f"- **Test mAP50**: {test_coco.get('mAP50', 0):.4f}")

        elif "yolo" in name:
            test = r.get("test_metrics", {})
            lines.append(f"- **Test mAP50**: {test.get('mAP50', 0):.4f}")
            lines.append(f"- **Test mAP50-95**: {test.get('mAP50-95', 0):.4f}")
            lines.append(f"- **Test Precision**: {test.get('precision', 0):.4f}")
            lines.append(f"- **Test Recall**: {test.get('recall', 0):.4f}")

        lines.append("")

    # ========== Analysis ==========
    lines.append("## Analysis\n")

    # Find best models
    best_seg = None
    best_seg_iou = 0
    best_det = None
    best_det_map = 0

    for name, r in results.items():
        if "unet" in name:
            iou = r.get("test_metrics", {}).get("iou", 0)
            if iou > best_seg_iou:
                best_seg_iou = iou
                best_seg = name
        elif "maskrcnn" in name:
            ap = r.get("test_coco_metrics", {}).get("mAP50", 0)
            if ap > best_seg_iou:
                best_seg_iou = ap
                best_seg = name
        elif "yolo" in name:
            m = r.get("test_metrics", {}).get("mAP50", 0)
            if m > best_det_map:
                best_det_map = m
                best_det = name

    if best_seg:
        lines.append(f"**Best segmentation model**: {best_seg} (score: {best_seg_iou:.4f})\n")
    if best_det:
        lines.append(f"**Best detection model**: {best_det} (mAP50: {best_det_map:.4f})\n")

    # Speed comparison
    lines.append("### Training Speed Comparison\n")
    lines.append("| Model | Time | Epochs | Time/Epoch |")
    lines.append("|-------|------|--------|------------|")
    for name, r in results.items():
        t = r.get("training_time_sec", 0)
        ep = r.get("epochs", 1)
        lines.append(f"| {name} | {format_time(t)} | {ep} | {format_time(t/ep)} |")
    lines.append("")

    # Conclusions
    lines.append("### Key Findings\n")
    lines.append("1. [To be filled based on results]")
    lines.append("2. [To be filled based on results]")
    lines.append("3. [To be filled based on results]\n")

    lines.append("---\n*Report generated automatically*\n")

    report = "\n".join(lines)
    with open(OUTPUT_MD, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"Report saved to {OUTPUT_MD}")
    return report


if __name__ == "__main__":
    results = find_results()
    print(f"Found results for: {list(results.keys())}")
    if results:
        report = generate_report(results)
        print(report[:2000])
    else:
        print("No results found yet.")
