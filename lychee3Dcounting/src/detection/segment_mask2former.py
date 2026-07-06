import os
import glob
import torch
import numpy as np
import cv2
from transformers import Mask2FormerModel, Mask2FormerImageProcessor
import torch.nn as nn
import torch.nn.functional as F

# Paths
model_path = "E:/Myprojects/Litchi/best_mask2former.pth"
image_dir = "E:/Myprojects/Litchi/recordings/litchi_A_030/rgb/data"
output_dir = "E:/Myprojects/Litchi/segmentation_mask2former_litchi_A_030"

# Create output directory
os.makedirs(output_dir, exist_ok=True)

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load processor
processor = Mask2FormerImageProcessor.from_pretrained("facebook/mask2former-swin-small-coco-instance")

# Load base model
base_model = Mask2FormerModel.from_pretrained("facebook/mask2former-swin-small-coco-instance")

# Create wrapper model with class predictor
class Mask2FormerInstanceSeg(nn.Module):
    def __init__(self, base_model, num_classes=3):
        super().__init__()
        self.base_model = base_model
        self.class_predictor = nn.Linear(256, num_classes)

    def forward(self, pixel_values, pixel_mask=None):
        outputs = self.base_model(pixel_values=pixel_values, pixel_mask=pixel_mask)
        return outputs

model = Mask2FormerInstanceSeg(base_model, num_classes=3)

# Load custom weights
checkpoint = torch.load(model_path, map_location=device)
model.load_state_dict(checkpoint, strict=False)
model.to(device)
model.eval()

# Get all images
images = sorted(glob.glob(os.path.join(image_dir, "*.png")))
total = len(images)

# Select 100 evenly spaced images
n = 100
indices = [int(i * (total - 1) / (n - 1)) for i in range(n)]
selected_images = [images[i] for i in indices]

print(f"Total images: {total}")
print(f"Selected {len(selected_images)} images for segmentation")

# Colors for masks
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(100, 3), dtype=np.uint8)

def visualize_instances(image, masks, boxes):
    """Draw instance masks and boxes on image, no labels."""
    overlay = image.copy()
    h, w = image.shape[:2]

    for i, (mask, box) in enumerate(zip(masks, boxes)):
        color = COLORS[i % len(COLORS)].tolist()

        # Resize mask to image size if needed
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)

        # Apply mask with transparency
        mask_binary = mask > 0.5
        colored_mask = np.zeros_like(image)
        colored_mask[mask_binary] = color
        overlay = cv2.addWeighted(overlay, 1, colored_mask, 0.4, 0)

        # Draw bounding box only (no label)
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)

    return overlay

# Run segmentation
for idx, img_path in enumerate(selected_images):
    # Load image
    image = cv2.imread(img_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]

    # Prepare input
    inputs = processor(images=image_rgb, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Run inference
    with torch.no_grad():
        outputs = model(**inputs)

    # Get masks from the last decoder layer
    masks_queries_logits = outputs.masks_queries_logits  # tuple of (1, 100, H, W)
    pred_masks = masks_queries_logits[-1][0].cpu()  # (100, H, W) - last layer

    # Get class predictions from transformer decoder
    transformer_decoder_last = outputs.transformer_decoder_last_hidden_state[0].cpu()  # (100, 256)
    class_logits = model.class_predictor(transformer_decoder_last)  # (100, num_classes)
    pred_scores = F.softmax(class_logits, dim=-1)
    pred_labels = pred_scores.argmax(dim=-1)

    # Filter out background (class 0) and get foreground predictions
    fg_mask = pred_labels > 0
    fg_masks = pred_masks[fg_mask]
    fg_scores = pred_scores[fg_mask].max(dim=-1).values
    fg_labels = pred_labels[fg_mask]

    # Apply threshold
    keep = fg_scores > 0.5
    fg_masks = fg_masks[keep]
    fg_labels = fg_labels[keep]

    # Convert masks to binary and resize
    masks = []
    boxes = []
    for i in range(len(fg_masks)):
        mask = fg_masks[i].numpy()
        # Resize mask to image size
        mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        mask_binary = mask_resized > 0.5
        masks.append(mask_binary)

        # Get bounding box from mask
        y_indices, x_indices = np.where(mask_binary)
        if len(y_indices) > 0 and len(x_indices) > 0:
            x1, x2 = x_indices.min(), x_indices.max()
            y1, y2 = y_indices.min(), y_indices.max()
            boxes.append([x1, y1, x2, y2])

    # Visualize
    if masks:
        result_vis = visualize_instances(image, masks, np.array(boxes))
    else:
        result_vis = image

    # Save result
    save_path = os.path.join(output_dir, os.path.basename(img_path).replace('.png', '.jpg'))
    cv2.imwrite(save_path, result_vis)

    if (idx + 1) % 10 == 0:
        print(f"Processed {idx + 1}/{len(selected_images)} images")

print(f"\nDone! Results saved to: {output_dir}")
