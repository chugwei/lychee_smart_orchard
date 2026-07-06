import os
import glob
from ultralytics import YOLO

# Paths
model_path = "E:/Myprojects/Litchi/lychee-yolov8m2.pt"
image_dir = "E:/Myprojects/Litchi/recordings/litchi_A_030/rgb/data"
output_dir = "E:/Myprojects/Litchi/detection_results_litchi_A_030"

# Create output directory
os.makedirs(output_dir, exist_ok=True)

# Load model
model = YOLO(model_path)

# Get all images
images = sorted(glob.glob(os.path.join(image_dir, "*.png")))
total = len(images)

# Select 100 evenly spaced images
n = 100
indices = [int(i * (total - 1) / (n - 1)) for i in range(n)]
selected_images = [images[i] for i in indices]

print(f"Total images: {total}")
print(f"Selected {len(selected_images)} images for detection")

# Run detection
for idx, img_path in enumerate(selected_images):
    results = model(img_path)
    # Save with boxes only, no labels
    for r in results:
        im_bgr = r.plot(labels=False, conf=False)
        save_path = os.path.join(output_dir, os.path.basename(img_path).replace('.png', '.jpg'))
        import cv2
        cv2.imwrite(save_path, im_bgr)
    if (idx + 1) % 10 == 0:
        print(f"Processed {idx + 1}/{len(selected_images)} images")

print(f"\nDone! Results saved to: {output_dir}")
