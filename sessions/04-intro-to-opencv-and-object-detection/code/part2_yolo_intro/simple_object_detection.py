"""Step 4 - Object detection on a single image with a pretrained YOLOv8 model.

yolov8n.pt is downloaded automatically the first time you run this.
"""
from pathlib import Path

import cv2
from ultralytics import YOLO

img_path = Path(__file__).parent.parent / "part1_opencv" / "images" / "img1.jpg"

model = YOLO("yolov8n.pt")  # n = nano (fastest). Try yolov8s.pt / yolov8m.pt too.

image = cv2.imread(str(img_path))
if image is None:
    raise FileNotFoundError(f"Could not read image: {img_path}")

results = model(image)
result = results[0]

# Inspect what the model found
for box in result.boxes:
    class_id = int(box.cls)
    print(f"{result.names[class_id]:<12} conf={float(box.conf):.2f}  xyxy={box.xyxy[0].tolist()}")

annotated_image = result.plot()  # draws boxes + labels (like annotation.py)

cv2.imshow("Annotated image", annotated_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
