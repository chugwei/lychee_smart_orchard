"""
YOLO detection training script.
Trains YOLOv8/v11/v12 in s and m variants.
200 epochs, 640px input, detection mode.
"""
import os
import sys
import time
import json
from ultralytics import YOLO

# Config
DATA_YAML = r"E:\Myprojects\Litchi\experiments\data\yolo_det\data.yaml"
SAVE_DIR = r"E:\Myprojects\Litchi\experiments\results"
EPOCHS = 200
IMG_SIZE = 640
DEVICE = 0  # GPU 0
WORKERS = 4

# Model configs: (name, model_file, batch_size)
MODELS = [
    ("yolov8s", "yolov8s.pt", 8),
    ("yolov8m", "yolov8m.pt", 4),
    ("yolo11s", "yolo11s.pt", 8),
    ("yolo11m", "yolo11m.pt", 4),
    ("yolo12s", "yolo12s.pt", 8),
    ("yolo12m", "yolo12m.pt", 4),
    ("yolo26s", "yolo26s.pt", 8),
    ("yolo26m", "yolo26m.pt", 4),
]


def train_model(name, model_file, batch_size):
    result_dir = os.path.join(SAVE_DIR, name)
    os.makedirs(result_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Training {name} ({model_file})")
    print(f"Batch: {batch_size}, Epochs: {EPOCHS}, IMG: {IMG_SIZE}")
    print(f"{'='*60}")

    model = YOLO(model_file)

    start_time = time.time()
    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=batch_size,
        device=DEVICE,
        workers=WORKERS,
        project=result_dir,
        name="train",
        exist_ok=True,
        patience=30,
        save=True,
        save_period=25,
        verbose=True,
    )
    elapsed = time.time() - start_time

    # Validate on test set
    best_weights = os.path.join(result_dir, "train", "weights", "best.pt")
    if os.path.exists(best_weights):
        model = YOLO(best_weights)
        test_results = model.val(data=DATA_YAML, split="test", device=DEVICE)
        test_metrics = {
            "mAP50": float(test_results.box.map50),
            "mAP50-95": float(test_results.box.map),
            "precision": float(test_results.box.mp),
            "recall": float(test_results.box.mr),
        }
    else:
        test_metrics = {}

    summary = {
        "model": name,
        "epochs": EPOCHS,
        "batch_size": batch_size,
        "img_size": IMG_SIZE,
        "training_time_sec": elapsed,
        "test_metrics": test_metrics,
    }
    with open(os.path.join(result_dir, "results.json"), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n{name} complete in {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"Test: {test_metrics}")
    return summary


def main():
    # Parse which model to train (from command line arg)
    if len(sys.argv) > 1:
        target = sys.argv[1]
        models_to_train = [m for m in MODELS if m[0] == target]
        if not models_to_train:
            print(f"Unknown model: {target}. Available: {[m[0] for m in MODELS]}")
            return
    else:
        models_to_train = MODELS

    all_results = []
    for name, model_file, batch_size in models_to_train:
        try:
            result = train_model(name, model_file, batch_size)
            all_results.append(result)
        except Exception as e:
            print(f"Error training {name}: {e}")
            import traceback
            traceback.print_exc()
            all_results.append({"model": name, "error": str(e)})

    # Save summary
    with open(os.path.join(SAVE_DIR, "yolo_summary.json"), 'w') as f:
        json.dump(all_results, f, indent=2)


if __name__ == "__main__":
    main()
