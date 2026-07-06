import os
import glob
import numpy as np
import cv2
from ultralytics import YOLO

# Paths
model_path = "E:/Myprojects/Litchi/best_yolo12.pt"
image_dir = "E:/Myprojects/Litchi/recordings/litchi_A_030/rgb/data"
output_dir = "E:/Myprojects/Litchi/segmentation_yolo12_litchi_A_030"

# Create output directory
os.makedirs(output_dir, exist_ok=True)

# Load model
model = YOLO(model_path)
print(f"Model type: {model.task}")
print(f"Classes: {model.names}")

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

        # Resize mask to image size
        mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)

        # Apply mask with transparency
        mask_binary = mask_resized > 0.5
        colored_mask = np.zeros_like(image)
        colored_mask[mask_binary] = color
        overlay = cv2.addWeighted(overlay, 1, colored_mask, 0.4, 0)

        # Draw bounding box only (no label)
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)

    return overlay

# Run segmentation
for idx, img_path in enumerate(selected_images):
    # Run inference
    results = model(img_path, conf=0.5)

    # Get results
    result = results[0]

    # Extract masks and boxes
    masks = []
    boxes = []

    if result.masks is not None:
        for mask, box in zip(result.masks.data, result.boxes.xyxy):
            masks.append(mask.cpu().numpy())
            boxes.append(box.cpu().numpy())

    # Visualize
    image = cv2.imread(img_path)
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
