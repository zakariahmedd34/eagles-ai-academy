# Session 04 - Introduction to OpenCV and Object Detection

**Eagles AI Academy - Computer Vision Track**

This session prepares students to move from raw pixels to labeled bounding boxes. Students first use OpenCV to read, process, display, and annotate images and video. After that, they run a pretrained YOLO model and inspect the outputs: boxes, classes, confidence scores, thresholds, NMS, and common detector errors. A simple classical motion detector can be used as an optional contrast with learned detection, but it is not essential.

**Scope:** this session uses YOLO for inference only. Students load pretrained weights and use predictions. YOLO training and fine-tuning are not essential here; they are reserved for Session 05.

**Key message:** an object detector does not simply "see objects." It produces many candidate boxes with scores, then confidence thresholds and non-maximum suppression decide which boxes remain.

---

## 1. Teaching Plan

### Recommended Flow

Use a split practical flow:

```text
Hook demo
-> OpenCV basics
-> Optional classical motion detector
-> Detection concepts
-> Detection architectures
-> Confidence and NMS
-> YOLO walkthrough
-> Evaluation and error analysis
-> Optional tracking/counting extension
```

This works better than putting all theory first or all practical work at the end. The hook gives students the final goal, OpenCV gives them the tools to handle frames and draw boxes, and the later YOLO walkthrough becomes understandable because students already know boxes, IoU, confidence, and NMS.

### Running Teaching Idea

Use one running clip throughout the whole session, such as a street, traffic, or classroom scene:

- Opening YOLO demo
- Optional motion detector demo
- YOLO image/video walkthrough
- Confidence and NMS experiments
- Error analysis

Using the same clip makes each section answer a question raised earlier.

### Session Scope

In scope:

- OpenCV image and video I/O
- Basic image processing and annotation
- Optional classical frame-difference motion detection
- Bounding-box formats
- IoU, confidence threshold, and NMS
- Pretrained YOLO inference on image, video, and camera
- YOLO result object inspection
- Precision, recall, mAP, and visual error analysis
- Brief tracking/counting extension

Out of scope:

- YOLO training
- Custom fine-tuning
- Loss functions in detail
- Anchor matching and focal loss
- Data augmentation
- Full segmentation workflows

---

## 2. Learning Objectives

By the end of the session, students should be able to:

1. Read, display, process, and save images and videos with OpenCV.
2. Explain BGR channel order, image shape `H x W x 3`, and the OpenCV coordinate system.
3. Optionally build or inspect a simple motion detector using frame differencing, thresholding, contours, and bounding boxes.
4. Explain what an object detector outputs: class, confidence, and bounding box.
5. Convert between `xyxy`, `xywh`, and normalized box formats.
6. Compute IoU and explain how it is used in NMS and evaluation.
7. Describe the progression from sliding windows to R-CNN, Fast R-CNN, Faster R-CNN, and YOLO.
8. Run a pretrained YOLO model on an image, video file, and camera stream.
9. Inspect YOLO outputs such as `boxes.xyxy`, `boxes.conf`, `boxes.cls`, `names`, and `speed`.
10. Identify common detector errors: false positives, false negatives, localization errors, duplicate boxes, and class-vocabulary limits.

---

## 3. Session Agenda

Assumption: 3-hour session with one 10-minute break.

| # | Section | Type | Time | Priority |
|---|---|---:|---:|---|
| 0 | Hook: finished YOLO demo | Demo | 5 min | Core |
| 1 | Framing and setup | Talk | 5 min | Core |
| 2 | OpenCV essentials | Code | 20 min | Core |
| 3 | Classical CV motion detector | Code | 10 min | Optional |
| 4 | What a detector outputs | Slides | 15 min | Core |
| 5 | Sliding windows to two-stage detectors | Slides | 20 min | Core |
| 6 | One-stage detectors and YOLO | Slides | 15 min | Core |
| 7 | Confidence and NMS | Slides + demo | 10 min | Core |
| - | Break | - | 10 min | - |
| 8 | YOLO walkthrough: image, video, camera | Code | 30 min | Core |
| 9 | Evaluation and error analysis | Slides + discussion | 15 min | Core |
| 10 | Tracking and counting | Code | 10 min | Optional |
| 11 | Wrap-up and bridge to Session 05 | Talk | 5 min | Core |
| | **Total** | | **about 170 min** | |

### 2-Hour Version

- Drop tracking and counting.
- Drop the motion detector or show only the output image as a quick contrast.
- Use one slide each for R-CNN, Fast R-CNN, Faster R-CNN, and YOLO.
- Merge evaluation into the final YOLO walkthrough.

---

## 4. Lecture Preparation

### 0. Hook: What We Will Build

Run YOLO on the running clip. If the local setup supports it, also run the webcam demo.

Do not show code yet. Ask:

- How does the model know where the object is, not just that the object exists?
- Why does a box flicker, duplicate, or disappear?

Tell students that by the end of the session they will build this and understand every number on the screen.

Code:

- `code/deep learning cv/live_camera_feed.py`
- `code/deep learning cv/multi_object_from_video.py`

Instructor note: `multi_object_from_video.py` filters to people only with `classes=[0]`. Remove this filter for the hook if you want all objects shown.

Fallback: keep a pre-rendered annotated MP4 ready. Webcams and projectors fail often enough that this is worth preparing.

---

### 1. Framing and Setup

Connect to Session 03:

- Classification gives one label per image.
- Detection gives labels plus locations for many objects.

Use this pipeline as the session map:

```text
frames
-> detector
-> boxes + classes + confidences
-> confidence filter + NMS
-> draw / save / count
```

Setup decision:

- Local machine: webcam and `cv2.imshow` work.
- Colab: GPU is useful, but webcam streaming and `cv2.imshow` do not work normally.

Weights in this repo:

- `code/models/yolov8n.pt`
- `code/models/yolov8s.pt`
- `code/models/yolov8m.pt`
- `code/models/yolov8n-seg.pt`

These are pretrained COCO models with 80 classes.

---

### 2. OpenCV Essentials

Keep this practical. Students already know images are arrays, so show that idea in code instead of re-teaching it.

#### 2.1 What OpenCV Does

OpenCV is the input/output and drawing layer around the detector.

Teach:

- `cv2.imread` returns a NumPy array.
- Image shape is `height x width x channels`.
- The usual image type is `uint8`.
- OpenCV uses BGR, not RGB.
- Image origin is the top-left corner.
- Drawing coordinates are `(x, y)`, but array indexing is `img[y, x]`.

New slide needed: OpenCV arrays, BGR order, and coordinate origin.

#### 2.2 Images: Read, Show, Save

Code:

- `code/classical cv/read_image.py`

Teach:

- `cv2.imread`
- `cv2.imshow`
- `cv2.waitKey`
- `cv2.imwrite`
- `img is None` checks, because `imread` fails silently on bad paths.

#### 2.3 Basic Processing

Code:

- `code/classical cv/image_processing.py`

Teach:

- Resize
- Grayscale
- Gaussian blur
- Canny edges
- Optional crop: `crop = img[y1:y2, x1:x2]`

Connection: blur and Canny are hand-designed filters; CNNs learn useful filters from data.

#### 2.4 Drawing Detection Results

Code:

- `code/classical cv/annotation.py`

Teach:

- `cv2.line`
- `cv2.rectangle`
- `cv2.putText`

Key idea: drawing a detection is just drawing a rectangle and label from box coordinates.

Discussion prompt:

- Which two points define a rectangle?
- Is that the only way to represent a box?

#### 2.5 Video as a Frame Loop

Teach this loop once and reuse it everywhere:

```text
open source
-> read frame
-> process frame
-> show or write frame
-> wait for key
-> release resources
```

Code:

- `code/deep learning cv/live_camera_feed.py`
- `code/deep learning cv/object_counting.py`

Important details:

- `source = 0` means webcam.
- `source = "video.mp4"` means video file.
- `VideoWriter` needs codec, FPS, and frame size.

Transition: now we can read frames and draw boxes. Can we decide where to draw boxes without deep learning?

---

### 3. Classical CV: Motion Detector

Optional section. Use it only if there is enough time or if students need a concrete example of rule-based computer vision before YOLO.

Code:

- `code/classical cv/burgler_presence.py`

Pipeline:

```text
frame
-> grayscale
-> compare with older frame
-> threshold
-> find contours
-> filter by area
-> draw bounding boxes
```

Use `code/classical cv/motion_frame_668.jpg` as a real output image.

What it gets right:

- Fast
- Needs no training data
- Easy to explain

What it gets wrong:

- It detects change, not object identity.
- Static objects disappear.
- Lighting changes and camera shake cause false detections.
- Thresholds depend on resolution, scene, and camera.
- Nearby moving objects can merge into one box.

New slide: classical vs learned detection.

| Question | Motion detector | Learned detector |
|---|---|---|
| What does it find? | Change between frames | Known object classes |
| Does it know the class? | No | Yes |
| Can it detect static objects? | Usually no | Yes |
| How is it configured? | Hand-tuned thresholds | Learned from labeled data |

Transition: to get both "what" and "where," we need a model whose output includes both.

---

### 4. What a Detector Outputs

#### 4.1 Classification vs Detection vs Segmentation

Suggested slides:

- `lecture_9.pdf`, page 30
- `lec12-object.pdf`, page 24

Use these to contrast:

- Classification: one label for the image
- Detection: class plus box for each object
- Segmentation: pixel-level regions

#### 4.2 One Object: Class and Box

Suggested slide:

- `lecture_9.pdf`, page 67

Explain that one head predicts class scores and another predicts box numbers.

Optional:

- `lecture_9.pdf`, page 69, for multitask loss. Mention briefly only.

#### 4.3 Many Objects: Variable Output

Suggested slide:

- `lecture_9.pdf`, page 71

The challenge: each image can contain a different number of objects. This motivates the architecture story.

#### 4.4 Bounding-Box Formats

New slide needed because the decks use mixed notation while the code uses `xyxy`.

| Format | Meaning | Ultralytics attribute |
|---|---|---|
| `xyxy` | top-left and bottom-right corners, pixels | `boxes.xyxy` |
| `xywh` | center x, center y, width, height, pixels | `boxes.xywh` |
| normalized | coordinates divided by image width/height | `boxes.xyxyn`, `boxes.xywhn` |

Teaching convention:

- Use `xyxy` for drawing.
- Use `xywh` to mean center x, center y, width, height.

Mini-exercise: convert one box by hand between `xyxy`, `xywh`, and normalized coordinates. Then compare with YOLO's output.

#### 4.5 IoU

Suggested slides:

- `lec12-object.pdf`, page 69
- `in4310_2023_slides_object_detection.pdf`, page 35

Teach IoU before NMS and evaluation because both depend on it.

Notebook exercise: implement `iou(box_a, box_b)` in a few lines.

Transition: now we know what the output should look like. How did object detection architectures learn to produce these boxes efficiently?

---

### 5. From Sliding Windows to Two-Stage Detectors

Tell this as a speed story: each model removes the slowest part of the previous one.

#### 5.1 Sliding Window

Suggested slide:

- `lecture_9.pdf`, page 76

Idea: classify many crops at many positions, scales, and aspect ratios.

Problem: too many crops.

#### 5.2 Region Proposals

Suggested slide:

- `lecture_9.pdf`, page 77

Idea: only classify regions likely to contain objects.

#### 5.3 R-CNN

Suggested slide:

- `lecture_9.pdf`, page 85

Key point: about 2,000 CNN forward passes per image, so it is very slow.

#### 5.4 Fast R-CNN

Suggested slide:

- `lecture_9.pdf`, page 91

Key point: run the CNN once, then crop from the feature map.

#### 5.5 Faster R-CNN

Suggested slides:

- `lecture_9.pdf`, page 97
- `lecture_9.pdf`, page 113

Key point: learn the proposals too, using a Region Proposal Network.

Briefly introduce anchors as reference box shapes at feature-map locations.

#### 5.6 Why One-Stage Detectors Became Attractive

Suggested slide:

- `lecture-paola-object-detection.pdf`, page 23

Use it as a speed comparison, but fix the title if adapting it because the chart includes R-CNN, Fast R-CNN, and Faster R-CNN.

Transition:

- `lec12-object.pdf`, page 64

Even Faster R-CNN is not ideal for live video. Can detection happen in one shot?

---

### 6. One-Stage Detectors and YOLO

#### 6.1 Two-Stage vs One-Stage

Suggested slide:

- `in4310_2023_slides_object_detection.pdf`, page 14

Frame the old slogan carefully:

- Historically, one-stage detectors were faster.
- Historically, two-stage detectors were more accurate.
- Modern YOLO models narrowed that gap, so do not present it as a permanent rule.

#### 6.2 YOLO v1 Idea

Suggested slides:

- `lecture_9.pdf`, page 105
- `lec12-object.pdf`, page 66

Teach:

- Divide image into a grid.
- Predict boxes and class scores.
- Filter many predictions into final detections.

Optional:

- `YOLO - Recitation.pdf`, page 28, if students need to see where the `7 x 7 x 30` tensor comes from.

#### 6.3 What We Actually Run: YOLOv8

New slide needed because the decks do not properly cover YOLOv8.

Teach:

- Input is commonly resized to `640 x 640`.
- The model has a backbone, neck, and head.
- Predictions are made at three scales.
- For `640 x 640`, the grids are `80 x 80`, `40 x 40`, and `20 x 20`.
- That gives 8,400 candidate boxes.
- Candidates are filtered by confidence and NMS.
- `n`, `s`, and `m` are model-size choices: faster/smaller versus slower/stronger.

Recommended diagram:

```text
image
-> YOLOv8
-> 8,400 candidate boxes
-> confidence threshold
-> NMS
-> final boxes
```

#### 6.4 Mention Briefly

- SSD: multi-scale grids.
- DETR: transformer-based detection without NMS.
- YOLO family timeline: useful historically, but do not spend the session on version details.

Transition: YOLO produced thousands of candidates. We only saw a few boxes. Where did the rest go?

---

### 7. Confidence and NMS

#### 7.1 The Problem

Suggested slide:

- `in4310_2023_slides_object_detection.pdf`, page 32

Show overlapping boxes on the same object.

#### 7.2 Confidence Threshold

A confidence threshold removes boxes below a chosen score.

Demo idea: run the same frame with:

- `conf=0.1`
- `conf=0.25`
- `conf=0.6`

Students should see the precision/recall trade-off before the terms are formally named.

#### 7.3 Non-Maximum Suppression

Suggested slides:

- `lec12-object.pdf`, page 73
- `lec12-object.pdf`, page 74

Teach:

- NMS runs during inference.
- NMS usually runs per class.
- NMS uses IoU.
- A lower NMS IoU threshold removes more overlapping boxes.
- A higher NMS IoU threshold keeps more overlapping boxes.

Demo: change Ultralytics `iou=` on a crowded frame and watch duplicates appear or disappear.

Transition: now the arguments in `model(frame, conf=..., iou=..., classes=...)` have meaning. Time to rebuild the opening demo properly.

---

### 8. YOLO Walkthrough: Image, Video, Camera

This is the detailed version of the opening hook. Keep code in scripts or notebook cells, not on slides.

#### 8.1 One Image

Code:

- `code/deep learning cv/simple_object_detection.py`

Teach:

- Load model.
- Run prediction.
- Plot results.
- Save or display annotated image.

Instructor note: the script reads `saved_original_image.jpg`, which only exists if `read_image.py` ran first in the same working directory. Prefer pointing it directly to `code/classical cv/images/download.jpg`.

#### 8.2 Inspect the Results Object

Add this as a notebook section because the current scripts do not show it clearly.

Teach:

- `boxes.xyxy`
- `boxes.conf`
- `boxes.cls`
- `results[0].names`
- `results[0].speed`

Exercise:

1. Print a small table with class name, confidence, and box.
2. Draw boxes manually with `cv2.rectangle` and `cv2.putText`.
3. Crop detections with `img[y1:y2, x1:x2]`.

This proves students understand the output instead of only trusting `.plot()`.

#### 8.3 Video File

Code:

- `code/deep learning cv/multi_object_from_video.py`

Teach:

- Same OpenCV video loop.
- Inference goes inside the loop.
- `classes=[0]` filters to people.
- Add timestamps with `cap.get(cv2.CAP_PROP_POS_MSEC)`.
- Save annotated output with `VideoWriter`.
- Optional: log detections to CSV for later analysis.

#### 8.4 Live Camera

Code:

- `code/deep learning cv/live_camera_feed.py`

Run this locally. Colab does not provide a normal live webcam stream from `cv2.VideoCapture(0)`.

#### 8.5 Knobs Students Can Change

Let students drive a short experiment:

- `conf`
- `iou`
- `classes`
- `imgsz`
- model size: `yolov8n`, `yolov8s`, `yolov8m`

Compare FPS, missed small objects, false positives, and duplicate boxes.

Optional: run `yolov8n-seg.pt` for a short bridge to segmentation.

Transition: it looks good, but "looks good" is not a metric. How do we score it?

---

### 9. Evaluation and Error Analysis

#### 9.1 Is a Detection Correct?

Suggested slides:

- `lec12-object.pdf`, page 68
- `in4310_2023_slides_object_detection.pdf`, page 44

Teach:

- True positive: correct class and enough overlap with the ground-truth box.
- False positive: predicted object that should not be there.
- False negative: missed object.
- Localization error: right class, poor box.

#### 9.2 Precision and Recall

Suggested slide:

- `in4310_2023_slides_object_detection.pdf`, page 45

Connect to the confidence demo:

- Lower confidence threshold usually raises recall and lowers precision.
- Higher confidence threshold usually raises precision and lowers recall.

#### 9.3 AP and mAP

Suggested slides:

- `in4310_2023_slides_object_detection.pdf`, pages 46-48

Explain at a high level:

- AP is area under the precision-recall curve for one class.
- mAP averages AP over classes.
- `mAP@0.5` and `mAP@0.5:0.95` differ by IoU thresholds.

Optional: `model.val(data="coco8.yaml")` shows real metric output on a tiny dataset.

#### 9.4 Visual Error Analysis

Pause 3-4 frames from the running clip and label each issue:

- False positive
- Missed object
- Loose or tight box
- Duplicate detection
- Object not in the COCO vocabulary

Important point: a pretrained model can only predict its known classes. If the class is not in COCO, the model cannot output it.

---

### 10. Beyond Detection: Tracking and Counting

Optional section.

Code:

- `code/deep learning cv/object_counting.py`
- `code/deep learning cv/vehicle_with_train.py`

Teach:

- A detector works frame by frame.
- Counting unique objects needs tracking.
- `model.track()` adds a tracker on top of YOLO.
- IDs come from the tracker, not YOLO itself.
- ID switches can cause over-counting.

Instructor note: `vehicle_with_train.py` appears to mean "trail", not "train". Rename before class if possible because the current name conflicts with the inference-only scope.

---

### 11. Wrap-Up and Bridge to Session 05

Key takeaways:

- OpenCV handles frames in, boxes drawn, and video out.
- Classical CV can find change, but not object identity.
- Learned detectors predict classes, boxes, and confidences.
- Confidence threshold and NMS decide which boxes are shown.
- Architecture progress is mostly about sharing computation and removing slow stages.
- Evaluation requires IoU, precision, recall, and visual error analysis.
- Pretrained models are limited to their training vocabulary.

Bridge question:

> Our model has never seen our custom target. What would we need to change?

Expected answer: collect labeled data and train or fine-tune a detector. That is useful, but not essential for this session; it belongs in Session 05.

Suggested bridge slides:

- `lec12-object.pdf`, page 87
- `lec12-object.pdf`, page 88

---

## 5. Code Map

| Topic | File |
|---|---|
| Read/show/save image | `code/classical cv/read_image.py` |
| Basic image processing | `code/classical cv/image_processing.py` |
| Drawing annotations | `code/classical cv/annotation.py` |
| Optional motion detector | `code/classical cv/burgler_presence.py` |
| Optional motion detector output image | `code/classical cv/motion_frame_668.jpg` |
| YOLO on one image | `code/deep learning cv/simple_object_detection.py` |
| YOLO on video | `code/deep learning cv/multi_object_from_video.py` |
| YOLO on live camera | `code/deep learning cv/live_camera_feed.py` |
| Tracking/counting example | `code/deep learning cv/object_counting.py` |
| Tracking trails example | `code/deep learning cv/vehicle_with_train.py` |
| Local YOLO weights | `code/models/` |

---

## 6. Proposed Notebook Flow

The notebook does not exist yet. If you create one, structure it to follow the lecture:

| Notebook section | Content | Existing code to adapt |
|---|---|---|
| N0 Setup | imports, GPU check, model path, choose media | new |
| N1 Images | read, show, crop, resize, gray, blur, Canny | `read_image.py`, `image_processing.py` |
| N2 Drawing | rectangles, text, drawing boxes | `annotation.py` |
| N3 Video loop | read/process/write frames | `live_camera_feed.py`, `object_counting.py` |
| N4 Motion detector | optional frame differencing and contours | `burgler_presence.py` |
| N5 Box formats | `xyxy`, `xywh`, normalized boxes, IoU | new |
| N6 Confidence and NMS | same frame with different thresholds | new |
| N7 YOLO image | predict, inspect result object, draw manually, crop | `simple_object_detection.py` |
| N8 YOLO video | inference loop, class filter, timestamps, CSV, save MP4 | `multi_object_from_video.py` |
| N9 Error analysis | FP, FN, duplicate, localization error | new |
| N10 Tracking | optional counting/tracking | `object_counting.py`, `vehicle_with_train.py` |

---

## 7. Slide Reuse Guide

Page numbers refer to PDF pages.

### Core Slides

| Deck | Pages | Use |
|---|---:|---|
| `lecture_9.pdf` | 30 | CV tasks overview |
| `lec12-object.pdf` | 24 | Detection as variable number of boxes |
| `lecture_9.pdf` | 67 | Class head + box head |
| `lecture_9.pdf` | 71 | Variable output problem |
| `lec12-object.pdf` | 69 | IoU formula |
| `in4310_2023_slides_object_detection.pdf` | 35 | IoU intuition |
| `lecture_9.pdf` | 76 | Sliding window problem |
| `lecture_9.pdf` | 77 | Region proposals |
| `lecture_9.pdf` | 85 | R-CNN |
| `lecture_9.pdf` | 91 | Fast R-CNN |
| `lecture_9.pdf` | 97, 113 | Faster R-CNN |
| `lecture-paola-object-detection.pdf` | 23 | Speed comparison; adapt title |
| `lec12-object.pdf` | 64 | Transition to one-shot detection |
| `in4310_2023_slides_object_detection.pdf` | 14 | Two-stage vs one-stage |
| `lecture_9.pdf` | 105 | YOLO grid to detections |
| `lec12-object.pdf` | 66 | YOLO `7 x 7 x 30` |
| `in4310_2023_slides_object_detection.pdf` | 32 | Overlapping predictions |
| `lec12-object.pdf` | 73-74 | NMS |
| `lec12-object.pdf` | 68 | TP/FP by IoU |
| `in4310_2023_slides_object_detection.pdf` | 44-48 | FP/FN, precision, recall, AP, mAP |

### Optional Slides

| Deck | Pages | Use |
|---|---:|---|
| `lec12-object.pdf` | 29-31 | HOG pedestrian detector |
| `lecture_9.pdf` | 69 | Multitask loss |
| `in4310_2023_slides_object_detection.pdf` | 22-25 | Anchors and multi-scale features |
| `lec12-object.pdf` | 63 | mAP before/after CNNs |
| `YOLO - Recitation.pdf` | 28 | YOLOv1 output tensor |
| `YOLO - Recitation.pdf` | 55 | Decoupled head idea |
| `YOLO - Recitation.pdf` | 24 | YOLO timeline; adapt if used |
| `lecture-paola-object-detection.pdf` | 27 | SSD |
| `lecture_9.pdf` | 106 | DETR |
| `lec12-object.pdf` | 87-88 | Need for labeled data; bridge to Session 05 |

### New Slides Needed

| # | Topic | Why |
|---|---|---|
| N1 | OpenCV arrays, BGR, coordinate origin | No current deck covers OpenCV |
| N2 | Video frame loop | Makes all scripts easier to understand |
| N3 | Classical vs learned detector | Optional contrast between motion detection and YOLO |
| N4 | Box formats: `xyxy`, `xywh`, normalized | Existing decks use inconsistent notation |
| N5 | YOLOv8 inference pipeline | Existing decks do not properly cover YOLOv8 |
| N6 | Same frame at several `conf` values | Makes precision/recall visible |
| N7 | `yolov8n/s/m` speed and quality comparison | Lets students measure the trade-off |

### Slides to Avoid or Use Carefully

- Skip admin, transformer recap, semantic segmentation, Mask R-CNN, saliency, and pose slides from `lecture_9.pdf`.
- Skip detailed RoI pooling mechanics unless students ask.
- Avoid long YOLO v2-v7 internals from `YOLO - Recitation.pdf`; they are too detailed for this session.
- Do not use `YOLO - Recitation.pdf`, page 51, as a YOLOv5 architecture figure. The figure is misleading; use only the backbone/neck/head terminology.
- Be careful with box notation in `in4310_2023_slides_object_detection.pdf`, pages 4 and 7. It conflicts with the code's `xyxy` convention.
- `lecture_9.pdf` uses `224 x 224` for R-CNN warped input, while the original R-CNN paper uses `227 x 227`. This detail does not matter for this lecture; avoid showing conflicting versions.

---

## 8. Pre-Session Checklist

### Media and Demos

- [ ] Choose one licensed running clip for the whole session.
- [ ] Test the clip locally.
- [ ] Test the clip in Colab if Colab will be used.
- [ ] Prepare a pre-rendered annotated MP4 for the hook.
- [ ] Prepare 3-4 paused frames for error analysis.

### Environment

- [ ] Install `ultralytics`.
- [ ] Install `opencv-python`.
- [ ] Install `lap` if using `model.track()`.
- [ ] Confirm local weights load from `code/models/`.
- [ ] Confirm whether students use local machines or Colab.
- [ ] If using Colab, replace `cv2.imshow` with notebook-safe display code.

### Code Fixes Recommended Before Teaching

- [ ] Fix image paths in `read_image.py` and `image_processing.py`.
- [ ] Avoid paths like `lec_1\images\download.jpg`; use paths relative to the script.
- [ ] Make GPU-safe tensor conversion with `.cpu().numpy()` or `.int().tolist()`.
- [ ] Add `cap.isOpened()` checks in video scripts.
- [ ] Rename `vehicle_with_train.py` to something like `vehicle_tracking_trails.py`.
- [ ] Add `__pycache__/` to `.gitignore`.
- [ ] Avoid saving hundreds of motion frames from `burgler_presence.py` unless that is intentional.

### Known Missing or Fragile Assets

- `street2.mp4`, `bottle.mp4`, and `traffic.mp4` are referenced by scripts but are not in the repo.
- `people_with_train.py` exists only as a compiled `.pyc` file under `__pycache__`; the source file is missing.
- `exercises/notebook/` currently contains only `.gitkeep`.
- `exercises/session-03-quiz.docx` is empty and appears to have old numbering.

---

## 9. Colab Notes

Colab changes the practical flow:

- `cv2.imshow` does not work.
- Use `cv2_imshow` for still images.
- For video, write an MP4 and play it after processing.
- `cv2.VideoCapture(0)` does not access the student's real webcam as a normal live stream.
- Uploaded clips should be short, preferably 30 seconds or less and 720p or lower.
- `results[0].plot()` returns BGR; convert to RGB before displaying with matplotlib.
- Some output codecs do not play inline. Re-encode to H.264 if needed.

Recommended rule:

- Local machine: live camera demo.
- Colab: uploaded video demo.

---

## 10. Priority Guide

Never cut:

- OpenCV image/video I/O
- Drawing boxes and labels
- Detector outputs and box formats
- IoU
- Confidence threshold and NMS
- YOLO result object
- YOLO video inference
- Precision/recall and visual error analysis

Can be brief:

- Motion detector and its limitations
- Multitask loss
- Anchors
- AP/mAP math details
- SSD and DETR
- Model size comparison

Cut first:

1. Tracking and counting
2. HOG pedestrian detector
3. `model.val()`
4. Segmentation model
5. RPN details
6. YOLO version history

---

## 11. Resources

See `resources.md` for external course links and the Computer Vision Bootcamp reference repository.
