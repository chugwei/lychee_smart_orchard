"""
U-Net training for litchi segmentation.
Uses segmentation_models_pytorch with ResNet-34 encoder.
50 epochs, 512x512 input, binary segmentation.
"""
import os
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import segmentation_models_pytorch as smp
from torchvision import transforms

# Config
DATA_DIR = r"E:\Myprojects\Litchi\experiments\data\unet"
SAVE_DIR = r"E:\Myprojects\Litchi\experiments\results\unet"
BATCH_SIZE = 4
EPOCHS = 50
LR = 1e-4
IMG_SIZE = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 0

os.makedirs(SAVE_DIR, exist_ok=True)


class LitchiSegDataset(Dataset):
    def __init__(self, split, img_size=512):
        self.img_dir = os.path.join(DATA_DIR, split, "images")
        self.msk_dir = os.path.join(DATA_DIR, split, "masks")
        self.img_size = img_size
        self.files = [f for f in os.listdir(self.img_dir) if f.endswith('.jpg')]

        self.img_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        img = Image.open(os.path.join(self.img_dir, fname)).convert("RGB")
        stem = os.path.splitext(fname)[0]
        mask = Image.open(os.path.join(self.msk_dir, stem + ".png"))

        img_t = self.img_transform(img)
        mask_t = transforms.Resize((self.img_size, self.img_size), interpolation=Image.NEAREST)(mask)
        mask_t = torch.from_numpy(np.array(mask_t)).float() / 255.0
        mask_t = mask_t.unsqueeze(0)  # (1, H, W)

        return img_t, mask_t


def compute_metrics(pred, target, threshold=0.5):
    """Compute IoU, Dice, Precision, Recall for binary segmentation."""
    pred_bin = (pred > threshold).float()
    tp = (pred_bin * target).sum().item()
    fp = (pred_bin * (1 - target)).sum().item()
    fn = ((1 - pred_bin) * target).sum().item()
    tn = ((1 - pred_bin) * (1 - target)).sum().item()

    iou = tp / (tp + fp + fn + 1e-8)
    dice = 2 * tp / (2 * tp + fp + fn + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    return {"iou": iou, "dice": dice, "precision": precision, "recall": recall}


def evaluate(model, loader, device):
    model.eval()
    all_metrics = {"iou": 0, "dice": 0, "precision": 0, "recall": 0}
    count = 0
    with torch.no_grad():
        for imgs, masks in loader:
            imgs, masks = imgs.to(device), masks.to(device)
            preds = torch.sigmoid(model(imgs))
            for i in range(imgs.size(0)):
                m = compute_metrics(preds[i], masks[i])
                for k in all_metrics:
                    all_metrics[k] += m[k]
                count += 1
    return {k: v / count for k, v in all_metrics.items()}


def main():
    print(f"Device: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}, Epochs: {EPOCHS}, LR: {LR}, IMG_SIZE: {IMG_SIZE}")

    train_ds = LitchiSegDataset("train", IMG_SIZE)
    val_ds = LitchiSegDataset("val", IMG_SIZE)
    test_ds = LitchiSegDataset("test", IMG_SIZE)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True)

    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    )
    model = model.to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    dice_loss = smp.losses.DiceLoss(mode='binary')
    bce_loss = smp.losses.SoftBCEWithLogitsLoss()

    def criterion(pred, target):
        return dice_loss(pred, target) + bce_loss(pred, target)

    best_val_iou = 0
    history = []

    start_time = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0
        batch_count = 0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            preds = model(imgs)
            loss = criterion(preds, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            batch_count += 1

        scheduler.step()
        avg_loss = epoch_loss / batch_count

        # Validate
        val_metrics = evaluate(model, val_loader, DEVICE)
        print(f"Epoch {epoch}/{EPOCHS} | Loss: {avg_loss:.4f} | "
              f"Val IoU: {val_metrics['iou']:.4f} | Val Dice: {val_metrics['dice']:.4f} | "
              f"Val P: {val_metrics['precision']:.4f} | Val R: {val_metrics['recall']:.4f}")

        record = {
            "epoch": epoch, "loss": avg_loss,
            "val_iou": val_metrics["iou"], "val_dice": val_metrics["dice"],
            "val_precision": val_metrics["precision"], "val_recall": val_metrics["recall"],
        }
        history.append(record)

        if val_metrics["iou"] > best_val_iou:
            best_val_iou = val_metrics["iou"]
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_model.pth"))
            print(f"  -> Best model saved (IoU: {best_val_iou:.4f})")

    elapsed = time.time() - start_time
    print(f"\nTraining complete in {elapsed:.0f}s ({elapsed/60:.1f}min)")

    # Load best and evaluate on test set
    model.load_state_dict(torch.load(os.path.join(SAVE_DIR, "best_model.pth")))
    test_metrics = evaluate(model, test_loader, DEVICE)
    print(f"Test | IoU: {test_metrics['iou']:.4f} | Dice: {test_metrics['dice']:.4f} | "
          f"P: {test_metrics['precision']:.4f} | R: {test_metrics['recall']:.4f}")

    # Save results
    results = {
        "model": "U-Net (ResNet34)",
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "img_size": IMG_SIZE,
        "lr": LR,
        "training_time_sec": elapsed,
        "best_val_iou": best_val_iou,
        "test_metrics": test_metrics,
        "history": history,
    }
    with open(os.path.join(SAVE_DIR, "results.json"), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {SAVE_DIR}/results.json")


if __name__ == "__main__":
    main()
