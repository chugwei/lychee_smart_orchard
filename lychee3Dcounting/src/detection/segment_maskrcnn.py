import os
import glob
import torch
import numpy as np
import cv2
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.transforms import functional as F

# Paths
model_path = "E:/Myprojects/Litchi/best_maskrcnn.pth"
image_dir = "E:/Myprojects/Litchi/recordings/litchi_A_030/rgb/data"
output_dir = "E:/Myprojects/Litchi/segmentation_results_litchi_A_030"

# Create output directory
os.makedirs(output_dir, exist_ok=True)

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

model = maskrcnn_resnet50_fpn(num_classes=2)  # background + litchi
checkpoint = torch.load(model_path, map_location=device)
model.load_state_dict(checkpoint)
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

# Bright, saturated colors for masks
COLORS = [
    (255, 56, 56),   # red
    (56, 255, 56),   # green
    (56, 56, 255),   # blue
    (255, 180, 56),  # orange
    (180, 56, 255),  # purple
    (56, 255, 255),  # cyan
    (255, 56, 180),  # pink
    (255, 255, 56),  # yellow
    (56, 180, 255),  # sky blue
    (255, 128, 128), # salmon
]

def visualize_instances(image, masks, boxes, threshold=0.5):
    """Draw instance masks and boxes on image, no labels."""
    overlay = image.copy()

    for i, (mask, box) in enumerate(zip(masks, boxes)):
        color = np.array(COLORS[i % len(COLORS)], dtype=np.uint8)
        mask_binary = mask > threshold

        # Blend only inside the mask region, keep original image elsewhere
        overlay[mask_binary] = (overlay[mask_binary] * 0.5 + color * 0.5).astype(np.uint8)

        # Draw contour outline for clear boundary
        mask_uint8 = (mask_binary * 255).astype(np.uint8)
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color.tolist(), 3)

        # Draw bounding box
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color.tolist(), 2)

    return overlay

# Run segmentation
for idx, img_path in enumerate(selected_images):
    # Load image
    image = cv2.imread(img_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Prepare input
    image_tensor = F.to_tensor(image_rgb).to(device)

    # Run inference
    with torch.no_grad():
        outputs = model([image_tensor])

    # Get results
    output = outputs[0]
    masks = output['masks'].cpu().numpy()  # (N, 1, H, W)
    boxes = output['boxes'].cpu().numpy()
    scores = output['scores'].cpu().numpy()

    # Filter by confidence
    keep = scores > 0.5
    masks = masks[keep, 0]  # (N, H, W)
    boxes = boxes[keep]

    # Visualize
    result = visualize_instances(image, masks, boxes)

    # Save result
    save_path = os.path.join(output_dir, os.path.basename(img_path).replace('.png', '.jpg'))
    cv2.imwrite(save_path, result)

    if (idx + 1) % 10 == 0:
        print(f"Processed {idx + 1}/{len(selected_images)} images")

print(f"\nDone! Results saved to: {output_dir}")
