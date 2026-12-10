# Session 5 — Custom Model Training & UAV Target Localization

**Eagles AI Academy — Computer Vision Track**

The final session connects everything into one real mission. A pretrained YOLO knows 80 everyday classes, but it has never seen a **2 m × 1 m flag on desert sand from 75 m**. And even a perfect box is not what the competition scores: it scores a **GPS coordinate**.

The session has two halves:

1. **Teach a model to see our target:** collect data, label it carefully, train a custom YOLO, and evaluate it honestly.
2. **Turn a pixel into a place on Earth:** camera geometry, GoPro telemetry, and a little trigonometry give one GPS coordinate per flag.

---

## Materials

| Type | File | Description |
|---|---|---|
| Slides | [`slides/Eagles_Session5.pptx.pdf`](slides/Eagles_Session5.pptx.pdf) | Full lecture deck (48 slides) |

---

## The Mission Pipeline

```
Before the mission (done once)
  Collect ──► Annotate ──► Prepare ──► Train
  film flags   box every     split, resize,   fine-tune YOLOv8s
               flag          augment, export  → best.pt

After every flight
  Detect ──► Sync ──► Geolocate ──► Export
  run model   match each    pixel → ray →   targets.csv +
  on video    detection to  ground → GPS    cropped images
              drone state
```

### Competition constraints (ICMTC 2026 UAVC-9 Fixed-Wing Challenge)

| Item | Value |
|---|---|
| Full-credit error | ≤ 20 m |
| Partial-credit limit | 60 m |
| Altitude | 50–100 m AGL (designed for 75–80 m) |
| Targets | 3 (2 in area + 1 bonus), 2 m × 1 m flags lying flat |
| Sensor | GoPro Hero 13, Linear lens, EIS off, 4K |
| Processing | Offline, on the ground-station laptop after landing |

**Design principle:** build something robust, not something perfect.

---

## Part I — From Images to Detection

### Data collection
- Camera settings matter: Linear lens mode, EIS off, 4K, fast shutter, GPS lock, 60 s stationary window before takeoff
- Ground sampling distance: GSD = h / fx ≈ 4.5 cm/pixel at 77.5 m, so a 2 m flag is ≈ 44 px wide in the full frame
- Why we infer at `imgsz=1920`: at 640 px the flag shrinks to ≈ 7 px
- Motion blur and shutter speed
- Three datasets (v1 miniature, v2 full-scale from a roof, v3 pending) and the domain gap
- Four rules: match the mission, vary what will vary, include negatives, don't save every frame

### Annotation & label quality
- The box centre becomes the GPS anchor, so tight boxes matter
- Annotation rules: one class, tight boxes, label every flag, one box per flag, keep empty images
- Checking label quality: calibrate together, audit 10%, trust model disagreements, review auto-labels
- Roboflow workflow: upload → annotate → dataset → generate version → export (YOLOv8)

### Splitting, augmentation & export
- **Split by recording, never by frame:** near-identical frames leak across splits
- Split first, then augment
- Augmentation recipe: flips, 90° rotations, crop, rotation, colour, blur, noise, motion blur
- YOLO label format: `class x_center y_center width height`, all normalized

### Training & evaluation
- Fine-tuning YOLOv8s from COCO weights; checkpoints `best.pt` / `last.pt`
- Best epoch vs total epochs; inference speed on a T4 GPU, and frame skipping
- Results on held-out recordings (Run 1: mAP@0.5 ≈ 0.97; Run 2: ≈ 0.90) and why they are not directly comparable
- What a proper evaluation looks like; sequential fine-tuning v1 → v2 → v3

## Part II — From Pixel to Place

- Pinhole camera model, intrinsic matrix **K**, and back-projection
- Checkerboard calibration with `cv2.calibrateCamera` (2.10 px RMS reprojection error)
- Our camera: GoPro Hero 13, Linear, 4K: fx ≈ 1703.5, HFOV 96.8°, VFOV 64.8°
- Lens distortion and `cv2.undistortPoints`
- Coordinate frames: pixel → camera (OpenCV) → body (FRD) → world (NED)
- Roll and pitch from gravity; yaw from GPS course (the weakest input)
- Altitude references (ellipsoid, MSL, AGL) and the flat-ground assumption
- Ray–ground intersection and metres → latitude/longitude

## Part III — Telemetry, Aggregation & Error

- GoPro GPMF telemetry streams: GPS9, GRAV, GYRO
- Synchronizing video frames, detections, and telemetry (interpolation, heading unwrap)
- Many frames → one coordinate: off-nadir gate, DBSCAN clustering, geometric median, top-K
- Exporting `targets.csv` and cropped flag images
- Validating against surveyed ground truth: median error, worst case, % within 20 m / 60 m, bias vs noise

---

## Guided Integration (Hands-on)

1. Load calibration
2. Load telemetry
3. Load detections
4. Sync
5. Undistort a point
6. Pixel → ground
7. To GPS
8. Process all frames
9. Gate + cluster
10. Compare with ground truth

Pipeline scripts: `gpmf_extract.py` → `detect.py` → `sync.py` → `localization.py` → `run_pipeline.py`

---

## Five Lessons

> Lens mode is part of the model · Split by recording · Label tightly · A pixel is a ray · Averaging never fixes bias

---

**Previous:** [Session 4 — OpenCV & Object Detection](../04-intro-to-opencv-and-object-detection/) · **Next:** [Final Project](../../final-project/)
