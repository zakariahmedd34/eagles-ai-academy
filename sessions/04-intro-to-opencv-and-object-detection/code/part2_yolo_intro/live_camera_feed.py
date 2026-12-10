"""Step 5 - Real-time detection from your webcam. Press 'q' to quit."""
import cv2
from ultralytics import YOLO

cap = cv2.VideoCapture(0)  # 0 = default camera
if not cap.isOpened():
    raise RuntimeError("Could not open the camera (try index 1 instead of 0)")

model = YOLO("yolov8n.pt")

first_frame = True
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    results = model(frame, verbose=False)
    boxes = results[0].boxes

    # Print the different box formats once, so we can compare them
    if first_frame:
        print("xyxy  (x1, y1, x2, y2) pixels:\n", boxes.xyxy)
        print("xywh  (center x, center y, w, h) pixels:\n", boxes.xywh)
        print("xyxyn (x1, y1, x2, y2) normalized 0-1:\n", boxes.xyxyn)
        print("xywhn (cx, cy, w, h) normalized 0-1 (YOLO label format):\n", boxes.xywhn)
        first_frame = False

    cv2.imshow("Live Camera Feed", results[0].plot())

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
