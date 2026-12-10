"""Step 6 - Run the fine-tuned football model on a video.

Usage (from the project root):
    uv run part3_fine_tuning/yolo_inference.py                       # uses input_videos/full.mp4
    uv run part3_fine_tuning/yolo_inference.py input_videos/my.mp4

The annotated video is saved under runs/detect/predict*/
"""
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).parent.parent
MODEL_PATH = ROOT / "models" / "best.pt"
video = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "input_videos" / "full.mp4"

if not MODEL_PATH.exists():
    sys.exit(f"Model not found: {MODEL_PATH}\nDownload best.pt and put it in the models/ folder (see README).")
if not video.exists():
    sys.exit(f"Video not found: {video}\nPut a football video in input_videos/ (see README).")

# Compare with the general model: it only knows "person" and "sports ball",
# it cannot tell players, goalkeepers and referees apart.
# model = YOLO("yolov8x.pt")
model = YOLO(str(MODEL_PATH))  # fine-tuned: ball, goalkeeper, player, referee

print("Classes:", model.names)
print("=" * 80)

# stream=True yields one result per frame instead of keeping every frame
# in memory (long videos would otherwise run out of RAM).
results = model.predict(str(video), save=True, stream=True)

# The generator must be fully consumed for every frame to be processed and saved.
for frame_idx, result in enumerate(results):
    if frame_idx == 0:
        print(f"First frame:\n{result}")
        print("=" * 80)
        for box in result.boxes:
            print(f"{model.names[int(box.cls)]:<12} conf={float(box.conf):.2f}  xyxy={box.xyxy[0].tolist()}")
