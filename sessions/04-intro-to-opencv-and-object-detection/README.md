# Session 04 — Introduction to OpenCV & Object Detection

**Eagles AI Academy — Computer Vision Track** · session outline

A session about getting from **pixels on a screen to boxes with labels**. Students first use OpenCV to read, process and annotate images and video. A classical, hand-built detector shows how far simple rules can go. Students then run a **pretrained YOLO model** on images, video and a camera feed, and finally open the black box: what a detector outputs, how the architectures evolved, and how to judge whether the boxes are any good.

**Scope:** YOLO is used for **inference only**. We load existing weights and use their predictions, with no training or fine-tuning. Custom training belongs to Session 05.

**Key message:** a detector does not "see objects". It scores thousands of candidate boxes, and **thresholds and NMS** decide which ones you see. Every box on screen is a choice you can inspect and control.

**Teaching idea:** use **one running clip** for the whole session, such as a street or traffic scene. It appears in the opening demo, the classical motion detector, the YOLO walkthrough and the error analysis. Each part then answers a question that the same footage raised.

**Legend:** ▶ live demo · 🖼 needs a figure · 💬 discussion point · ⭐ core · ○ optional

**Slide references:** `deck p.N` = **PDF page N**. For four of the five decks, the PDF page number equals the printed slide number. `lecture-paola-object-detection.pdf` has no printed numbers, so its references are PDF pages only. Full reuse table: [§13](#13-slide-reuse-map).

---

## Recommended teaching order — and why

**Recommendation: split the practical part.** Open with a 5-minute demo, cover OpenCV and classical CV early, then the theory, then a detailed YOLO walkthrough after the theory, and finish with evaluation.

```
▶ Hook (5 min, no code)  →  OpenCV + classical CV (hands-on)  →  detection concepts
→  architectures  →  NMS & confidence  →  ▶ YOLO walkthrough (detailed)  →  evaluation & error analysis
```

**Why not "demo first, then all the theory"?** The opening demo is right: students should see the end result first, and this matches the track's teaching approach in the root README. However, a *detailed* YOLO walkthrough at the start is premature. The things worth teaching in that code are `boxes.xyxy`, `conf`, `cls`, the `conf=` and `iou=` arguments, and "why are there two boxes on one car?". Each of these needs IoU and NMS to make sense. Shown first, the code is just "call `model(frame)` and it works", which is the opposite of the key message.

**Why not "all practical at the end"?** That would mean roughly 70 minutes of R-CNN diagrams with nothing concrete to hang them on. Students also have nothing of their own to point at when the theory asks "why did this happen?". The classical motion detector is the best *motivation* for learned detectors, so it belongs before the theory, not after it.

**Why the split works:** the hook gives a goal. OpenCV gives the tools to read and draw the results. The classical detector shows the limits of hand-made rules. The theory explains what replaced those rules. The walkthrough then turns each theoretical idea into a parameter students can change, and the evaluation closes the loop on the same clip.

---

## Learning objectives

By the end of the session, students can:

1. Read, display, process and save images and video with OpenCV. They understand BGR order, the array shape `H×W×3`, and the pixel coordinate system.
2. Explain what a classical pipeline (frame differencing → threshold → contours → boxes) can and cannot detect.
3. State what an object detector outputs (box, class, confidence) and convert between `xyxy`, `xywh` and normalized box formats.
4. Compute IoU and explain how NMS and a confidence threshold turn many candidates into a few final boxes.
5. Describe the path sliding window → R-CNN → Fast R-CNN → Faster R-CNN → one-stage detectors (YOLO), and the bottleneck each step removed.
6. Run a pretrained YOLO model on an image, a video file and a camera stream, and extract boxes, classes and confidences from the results object.
7. Interpret detector errors (false positives, missed objects, localization errors) and relate them to precision, recall and mAP.

---

## Session flow

| # | Section | Type | Time | Priority |
|---|---|---|---|---|
| 0 | [Hook: what we'll build](#0-hook-what-well-build-) | ▶ demo | 5 | ⭐ |
| 1 | [Framing and setup](#1-framing-and-setup) | talk | 5 | ⭐ |
| 2 | [OpenCV essentials](#2-opencv-essentials-) | ▶ code | 20 | ⭐ |
| 3 | [Classical CV: a motion detector](#3-classical-cv-a-motion-detector-) | ▶ code | 15 | ⭐ |
| 4 | [What a detector outputs](#4-what-a-detector-outputs) | slides | 15 | ⭐ |
| 5 | [From sliding windows to two-stage detectors](#5-from-sliding-windows-to-two-stage-detectors) | slides | 20 | ⭐ |
| 6 | [One-stage detectors and YOLO](#6-one-stage-detectors-and-yolo) | slides | 15 | ⭐ |
| 7 | [Too many boxes: confidence and NMS](#7-too-many-boxes-confidence-and-nms) | slides + ▶ | 10 | ⭐ |
| — | Break | | 10 | |
| 8 | [YOLO walkthrough: image → video → camera](#8-yolo-walkthrough-image--video--camera-) | ▶ code | 30 | ⭐ |
| 9 | [Is it any good? Evaluation and error analysis](#9-is-it-any-good-evaluation-and-error-analysis) | slides + ▶ | 15 | ⭐ |
| 10 | [Beyond detection: tracking and counting](#10-beyond-detection-tracking-and-counting--) | ▶ code | 10 | ○ |
| 11 | [Wrap-up and bridge to Session 05](#11-wrap-up-and-bridge-to-session-05) | talk | 5 | ⭐ |
| | **Total** | | **≈ 175** | |

**Assumption:** a **3-hour session with one 10-minute break**. For a **2-hour session**, apply these cuts:
- Drop §10.
- Reduce §3 to a 5-minute live run with no code reading.
- Show only the two-stage slides marked ⭐ in §5.
- Merge §9 into the final 10 minutes of §8.

[§12](#12-priorities-and-timing) lists what to cut first.

---

## 0. Hook: what we'll build ▶

- Run the YOLO model on the running clip and, if possible, on the room's webcam. Show the finished result only: boxes, labels and confidences moving with the objects.
- **Don't show code.** Ask two questions and leave them open:
  - 💬 *"How does it know where the car is, not just that there is a car?"*
  - 💬 *"Why does that box flicker, or why is that person missed?"*
- Tell students: *"By the end of today you'll have built this yourself and you'll be able to explain every number on the screen."*
- **Fallback:** keep a pre-rendered annotated MP4 ready. Webcams fail in classrooms, and Colab cannot do live video (see [Appendix A](#appendix-a--practical-issues-to-fix-before-teaching)).

**Code:** `code/deep learning cv/live_camera_feed.py` (local webcam) or the video version in `multi_object_from_video.py`. Note that the latter filters to `classes=[0]` (people only) at L19; remove the filter for the hook so everything is shown.

**Transition:** *"Before we can build that, we need to read video and draw boxes ourselves. That is OpenCV's job."*

---

## 1. Framing and setup

- **Where we are:** the previous session (03) covered classification: one label per image. Today we add **where**, for **many** objects.
- **The detection pipeline:** show this once and return to it in every section.

```
frames (OpenCV) → detector (YOLO) → boxes + classes + confidences → filter (conf, NMS) → draw / save / count (OpenCV)
```

- **Setup:** decide in advance whether students run **locally** (webcam works, `cv2.imshow` works) or in **Colab** (GPU, no webcam stream, no `imshow`). [Appendix A](#appendix-a--practical-issues-to-fix-before-teaching) lists what changes between the two.
- **Weights:** `code/models/` holds `yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt` and `yolov8n-seg.pt`. They are pretrained on **COCO, 80 classes**.

---

## 2. OpenCV essentials ▶

Keep this practical. Students already know that "images are arrays" from Session 03, so show it in code rather than re-teaching it.

### 2.1 What OpenCV is 🖼 (new slide — no existing deck covers OpenCV)
- A library for image and video I/O, classical processing and drawing. In this session it is the **input and output layer around the detector**.
- `cv2.imread` returns a NumPy array of shape `H × W × 3` with type `uint8`.
- ⚠ **Channel order is BGR, not RGB.** This causes swapped colours when you display with matplotlib, which is relevant in Colab.
- ⚠ **Coordinates:** origin top-left, `x` to the right, `y` downward. Drawing functions take `(x, y)`, but array indexing is `img[y, x]`.

### 2.2 Images: read, show, save
- Read, display, wait for a key, save.
- Check `img is None`: `imread` fails **silently** on a bad path. Hitting this in the provided code is a useful teaching moment (see Appendix A).
- **Code:** `classical cv/read_image.py`, L3 (`imread`), L6 (`imshow`), L13 (`imwrite`).

### 2.3 Basic processing 🖼
- Resize, grayscale, Gaussian blur, Canny edges. Show all four windows side by side.
- Connect to Session 03: blur and Canny are **hand-designed filters**, the same convolution idea that CNNs *learn*.
- **Code:** `classical cv/image_processing.py`, L6 (resize), L8 (gray), L10 (blur), L12 (Canny).
- ○ Cropping is in the topic list but not in the code. Add one line to the notebook: `crop = img[y1:y2, x1:x2]`. It foreshadows extracting detection crops in §8.

### 2.4 Drawing: the language of detection results
- Lines, rectangles and text on a blank canvas. A bounding box is literally `cv2.rectangle(img, (x1, y1), (x2, y2), ...)`.
- **Code:** `classical cv/annotation.py`, L6 (canvas), L8–10 (line, rectangle, text).
- 💬 *"Which two points define a rectangle? Is that the only way to describe a box?"* This sets up box formats in §4.

### 2.5 Video = a loop over frames 🖼
- `VideoCapture(source)` → `read()` → process → show/write → `waitKey` → `release()`.
- `source = 0` is a webcam and `source = "file.mp4"` is a file. **The loop is the same for both.**
- Saving video: `VideoWriter` needs a codec, the FPS and the frame size.
- **Code:** the loop skeleton in `deep learning cv/live_camera_feed.py`, L9–28. The `VideoWriter` setup is in `object_counting.py`, L16–25.

**Transition:** *"We can now read frames and draw boxes. Can we decide where to draw them without any deep learning?"*

---

## 3. Classical CV: a motion detector ▶

### 3.1 The pipeline 🖼
```
frame → grayscale → |frame_t − frame_(t−5)| → threshold → contours → filter by area → bounding boxes
```
- **Code:** `classical cv/burgler_presence.py`:
  - L25: grayscale
  - L28–29: rolling buffer of 6 frames
  - L35: `absdiff`
  - L39: threshold at 30
  - L41–42: `findContours`
  - L45: area filter at 20,000 px²
  - L48–50: `boundingRect` and draw
  - L57–58: save frame
- **Visual:** `classical cv/motion_frame_668.jpg` is a real output of this script. Use it as a slide image.

### 3.2 What it gets right and wrong 💬
- ✅ Fast, needs no training data, and is easy to explain.
- ❌ It knows that something **changed**, not **what** it is. A swaying tree, a lighting change or camera shake all count as "motion".
- ❌ A person standing still is invisible to it.
- ❌ The magic numbers (`gap=5`, threshold `30`, area `20000`) depend on resolution, scene and camera.
- ❌ Two people walking together merge into one box.

### 3.3 Classical vs learned 🖼 (new slide: one comparison table)
| | Motion detector | Learned detector (YOLO) |
|---|---|---|
| Finds | change between frames | objects of known classes |
| Knows *what* it is | no | yes (80 COCO classes) |
| Static objects | missed | detected |
| Rules | hand-tuned thresholds | learned from labelled data |

- ○ Optional: classical detection **with** a class does exist. HOG + linear classifier for pedestrians, shown in `lec12-object.pdf` p.29–31, is the honest "before deep learning" baseline.

**Transition:** *"To get 'what' as well as 'where', we need a model that outputs both. What does that output look like?"*

---

## 4. What a detector outputs

### 4.1 Classification vs detection vs segmentation 🖼
- Reuse `lecture_9.pdf` p.30: the four task panels.
- Detection = **class + box, for an unknown number of objects**. Reuse `lec12-object.pdf` p.24.

### 4.2 One object: classification + box regression 🖼
- Reuse `lecture_9.pdf` p.67: one head for class scores and one head that outputs 4 numbers.
- ○ p.69 adds the multitask loss. Mention it in one sentence only, because we are not training.

### 4.3 Many objects: the variable-output problem 🖼
- Reuse `lecture_9.pdf` p.71: "4 numbers, 12 numbers, many numbers!". A fixed network cannot output a variable-length list directly.
- This one problem drives every architecture in §5–6.

### 4.4 Bounding-box formats ⭐ 🖼 (new slide — a real gap)
- The same box written three ways, with the matching Ultralytics attribute:

| Format | Meaning | Ultralytics |
|---|---|---|
| `xyxy` | top-left and bottom-right corners, in pixels | `boxes.xyxy` |
| `xywh` | **centre** x, y plus width and height, in pixels | `boxes.xywh` |
| normalized | divided by image width and height, range 0–1 | `boxes.xyxyn`, `boxes.xywhn` |

- ⚠ The decks disagree on notation:
  - `lecture_9` and `lec12` write `(x, y, w, h)` without saying whether `x, y` is a corner or the centre.
  - `in4310` p.4/p.7 uses centre **row/column** `(b_r, b_c, b_h, b_w)`.
  - The code uses `xyxy`.
- Say once which convention you use: **`xyxy` for drawing, `xywh` = centre**.
- ▶ Mini-exercise in the notebook: convert `xyxy ↔ xywh ↔ normalized` by hand for one box, then check against `boxes.xywhn`. Normalized format is also YOLO's label format, which matters in Session 05.

### 4.5 IoU: comparing two boxes ⭐ 🖼
- Reuse `lec12-object.pdf` p.69 (formula) and `in4310_2023_slides_object_detection.pdf` p.35 (poor / good / excellent).
- IoU is needed for **NMS** (§7) and for **evaluation** (§9), so introduce it here and reuse it twice.
- ▶ Implement `iou(box_a, box_b)` in about 6 lines in the notebook.

**Transition:** *"We know what the output should look like. How do we get a network to produce a different number of boxes for every image?"*

---

## 5. From sliding windows to two-stage detectors

Tell this as a story of **removing the slowest part, one step at a time**. Use `lecture_9.pdf` (CS231n) as the primary deck and the final "build" slide of each animation sequence. Skip the intermediate builds.

### 5.1 Idea: classify every crop (sliding window) 🖼
- Reuse `lecture_9.pdf` p.76: crops classified as dog/cat/background, with "huge number of locations, scales, aspect ratios" in red.
- ○ `lec12-object.pdf` p.27 shows the same idea, with "need multiple scales and aspect ratios".
- Link to §3: the motion detector also produced candidate regions, just with a cheap rule.

### 5.2 Idea: only look where objects are likely (region proposals) 🖼
- Reuse `lecture_9.pdf` p.77 (selective search, about 2,000 proposals).

### 5.3 R-CNN ⭐ 🖼
- Reuse `lecture_9.pdf` p.85: the final build, which shows the whole pipeline, "Problem: very slow", and the idea that leads to Fast R-CNN.
- Key point: **about 2,000 CNN forward passes per image**.

### 5.4 Fast R-CNN ⭐ 🖼
- Reuse `lecture_9.pdf` p.91: run the CNN **once** and crop the **feature map**, not the image.
- ○ RoI pooling mechanics (`lec12-object.pdf` p.45–48): skip unless asked.

### 5.5 Faster R-CNN: learn the proposals too ⭐ 🖼
- Reuse `lecture_9.pdf` p.97 (Region Proposal Network: anchors, objectness, box corrections).
- Then `lecture_9.pdf` p.113, the clean Faster R-CNN overview. It sits in the instance-segmentation part of the deck, so move it here.
- Introduce **anchors** here: "a set of reference box shapes at each feature-map location". ○ `in4310` p.24 shows anchors clearly.

### 5.6 The payoff in one chart 🖼
- Adapt `lecture-paola-object-detection.pdf` p.23 (test time: 49 s → 2.3 s → 0.2 s per image). **Fix the title**: it says "RCNN vs Fast-RCNN" but shows all three models.
- ○ `lec12-object.pdf` p.63: mAP on PASCAL VOC jumps once CNNs arrive.

**Transition:** reuse `lec12-object.pdf` p.64, "Is it possible to do detection in one shot?". At 0.2 s per image, Faster R-CNN reaches about 5 FPS, which is still not live video.

---

## 6. One-stage detectors and YOLO

### 6.1 Two-stage vs one-stage ⭐ 🖼
- Reuse `in4310` p.14 (two clean block diagrams).
- ⚠ The slogan "one-stage = fast, two-stage = accurate" (`YOLO - Recitation.pdf` p.5) was true around 2016. Modern YOLO models close most of the accuracy gap, so present it as history, not as a rule.

### 6.2 The YOLO idea (v1) ⭐ 🖼
- Reuse `lecture_9.pdf` p.105: grid → many boxes with confidences → final detections. This is the best single YOLO slide across the decks.
- Reuse `lec12-object.pdf` p.66: 7×7 grid, 2 boxes per cell, output `7×7×30`, about 45 FPS vs about 7 FPS.
- ○ `YOLO - Recitation.pdf` p.28 (the `7×7×30` tensor, colour-coded) suits students who want to see where the 30 numbers come from.

### 6.3 What we actually run: YOLOv8 ⭐ 🖼 (new slide — the biggest gap)
None of the decks reaches YOLOv8. The recitation stops at v7/YOLOX, and `in4310` p.15 calls v8 "latest (2023)". Students need a bridge from v1 to the model in their code:
- Input resized to **640×640**. Backbone → neck → head (the terms in `YOLO - Recitation.pdf` p.51 are fine, but **not its figure**; see §13).
- Predictions at **3 scales** (strides 8/16/32 → 80×80 + 40×40 + 20×20 = **8,400 candidate boxes**).
- Each candidate = 4 box numbers + 80 class scores. **Anchor-free**, with a **decoupled head** (○ `YOLO - Recitation.pdf` p.55 shows a decoupled head, from YOLOX).
- 8,400 candidates → confidence filter → NMS → the handful of boxes you see. **This is the key message as a diagram.**
- n / s / m = the same design at different widths and depths: a speed vs accuracy dial (see the §8 demo).

### 6.4 ○ Named only
- SSD: multi-scale grids (`lecture-paola-object-detection.pdf` p.27).
- DETR: transformers, no NMS (`lecture_9.pdf` p.106).
- The YOLO family timeline (`YOLO - Recitation.pdf` p.24): adapt by adding v8 and later.

**Transition:** *"YOLO just produced 8,400 boxes. We saw about five. Where did the rest go?"*

---

## 7. Too many boxes: confidence and NMS

### 7.1 The problem 🖼
- Reuse `in4310` p.32 (three overlapping boxes on one dog).

### 7.2 Confidence threshold
- Drop boxes below a score, for example 0.25, which is the Ultralytics default.
- ▶ The same frame at `conf=0.1 / 0.25 / 0.6` (new visual, generated in the notebook). Students see the precision vs recall trade-off **before** it has a name.

### 7.3 Non-maximum suppression ⭐ 🖼
- Reuse `lec12-object.pdf` p.73 (two horse boxes, 0.9 and 0.8) and p.74 (greedy algorithm, about 6 lines).
- NMS runs **per class**, uses **IoU** from §4.5, and is part of **inference**. ⚠ `lec12` presents NMS *after* mAP, which reverses the real pipeline order.
- ▶ Ultralytics `iou=` (default 0.7): raise or lower it on a crowded frame and watch duplicates appear or disappear.

**Transition:** *"Now every argument in `model(frame, conf=..., iou=..., classes=...)` has a meaning. Let's build the demo properly."*

---

## 8. YOLO walkthrough: image → video → camera ▶

This is the detailed version of the opening hook. Code and notebook carry the implementation details, so **don't put code on slides**.

### 8.1 One image ⭐
- Load model → predict → `results[0].plot()` → show.
- **Code:** `deep learning cv/simple_object_detection.py`, L4 (load), L8 (predict), L10 (plot).
- ⚠ L6 reads `saved_original_image.jpg`, which only exists if `read_image.py` ran first in the same working directory. Point it at `classical cv/images/download.jpg` instead.

### 8.2 Open the results object ⭐ (new notebook cell — no current code does this)
- `boxes.xyxy`, `boxes.conf`, `boxes.cls`, `results[0].names`, `results[0].speed`.
- Print a small table: class name, confidence, box. Then draw it **yourself** with `cv2.rectangle` / `cv2.putText` from §2.4 instead of `.plot()`. This proves students understand the output.
- Crop each detection (`img[y1:y2, x1:x2]`) and save it. This covers the topic list's "extraction of detections and crops", which no current script does.

### 8.3 Video file ⭐
- The same loop as §2.5, with inference inside it.
- **Code:** `deep learning cv/multi_object_from_video.py`:
  - L7: source
  - L19: `classes=[0]`, class filtering (people only, despite the file name)
  - L22–27: resize for display
- Add per-frame **timestamps** (`cap.get(cv2.CAP_PROP_POS_MSEC)`) and log detections to a CSV. This was in the topic list and is not yet in the code. Session 05 needs it for telemetry sync.
- Save the annotated output with `VideoWriter` (as in `object_counting.py`, L16–25).

### 8.4 Live camera
- **Code:** `deep learning cv/live_camera_feed.py`. It is the same code with `source = 0`.
- Run it **locally**. In Colab there is no direct webcam stream, only single snapshots through JavaScript (Appendix A).

### 8.5 ▶ Knobs to play with (5 min, students drive)
- `conf`, `iou`, `classes`, `imgsz`.
- `yolov8n` vs `yolov8s` vs `yolov8m` on the same clip: compare FPS and missed small objects. This is the one-stage speed/accuracy trade-off from §6, measured by students.
- ○ `yolov8n-seg.pt`: the same call gives masks, a one-minute link back to the task slide in §4.1.

**Transition:** *"It looks good. But 'looks good' isn't a measurement. How would we score this detector?"*

---

## 9. Is it any good? Evaluation and error analysis

### 9.1 Is a detection right? ⭐ 🖼
- Reuse `lec12-object.pdf` p.68: TP if IoU with ground truth > 0.5.
- Then `in4310` p.44: the sheep picture labelled with FP, FN and TP.

### 9.2 Precision and recall ⭐ 🖼
- Reuse `in4310` p.45.
- Tie it back to the §7.2 demo: a **lower `conf` raises recall and lowers precision**.

### 9.3 AP and mAP 🖼
- Reuse `in4310` p.46 → p.47 → p.48 (PR curve → area → mean over classes).
- Explain that "mAP@0.5" vs "mAP@0.5:0.95" (COCO) is about the IoU threshold.
- ○ `model.val(data="coco8.yaml")` prints real mAP numbers from a tiny dataset. It is still inference, and it shows where the numbers on model cards come from.

### 9.4 Visual error analysis on our clip ⭐ 💬
Pause the running clip on 3–4 frames and classify each error:
- **False positive:** for example, a poster or reflection labelled as a person.
- **Missed object:** small, distant, occluded or unusual viewpoint.
- **Localization error:** right class, box too loose or tight (IoU < 0.5 counts as wrong).
- **Duplicate:** NMS `iou` set too high.
- **Not in the vocabulary:** an object that isn't one of the 80 COCO classes can **never** be detected, however good the model is. This leads straight into Session 05.

---

## 10. Beyond detection: tracking and counting ▶ ○

- A detector works frame by frame and has no memory. Counting unique objects needs a **tracker** that links boxes across frames and assigns IDs. `model.track()` adds a tracker (ByteTrack/BoT-SORT) **on top of** YOLO, so the IDs do not come from YOLO itself.
- **Code:** `deep learning cv/object_counting.py`, L34 (`track`, `classes=[39]` bottles) and L37–45 (count unique IDs).
- 💬 Why does the count go up when a bottle is briefly hidden? ID switches. Raw unique-ID counting **over-counts**.
- **Code:** `deep learning cv/vehicle_with_train.py`:
  - L63: accept an ID only after 5 sightings, a simple fix for flicker
  - L69–80: motion trails
  - ⚠ The file name says "train", but it means *trail*. Rename it before class (Appendix A), because "train" contradicts the no-training scope.

---

## 11. Wrap-up and bridge to Session 05

### 11.1 Key takeaways
- OpenCV is the input/output layer: frames in, boxes drawn, video out.
- Classical CV finds *change*. Learned detectors find *objects of known classes*.
- A detector outputs many scored boxes. **Confidence + NMS** pick the final ones, and you control both.
- The architecture history is one idea repeated: **share computation and remove the slow stage** (R-CNN → Fast → Faster → one-stage).
- Evaluation needs IoU + precision/recall. Look at the errors, not just the number.
- A pretrained model can only answer with **its own classes**.

### 11.2 Bridge 💬
*"Our model has never seen a drone's-eye view and knows nothing about our targets. What would we need to change?"* The answer is labelled data and custom training, which is Session 05.
- ○ Reuse `lec12-object.pdf` p.87 ("we still need lots of labeled examples") and p.88 (long tail of categories).

---

## 12. Priorities and timing

**Core (never cut):**
- OpenCV I/O and the video loop
- Motion detector run and its limits
- Detector output and box formats
- IoU
- The R-CNN → one-stage story at the level of one slide per step
- YOLOv8 bridge slide
- Confidence + NMS
- Results object, video inference, saving
- Precision/recall + visual error analysis

**Brief (one or two minutes, a slide or a sentence):**
- Multitask loss
- Anchors
- AP/mAP formula details
- SSD and DETR
- Model sizes n/s/m

**Optional (cut first, in this order):**
1. §10 tracking and counting
2. HOG baseline
3. `model.val()`
4. Segmentation model
5. RPN detail slides
6. YOLO v2–v7 history

**Explicitly out of scope today:** training, loss functions, anchor matching, focal loss, data augmentation. All of these belong to Session 05 or are not needed.

---

## 13. Slide reuse map

Page numbers are **PDF pages**. They equal the printed slide numbers except in `lecture-paola-object-detection.pdf`, which has none.

### Reuse — core

| Deck | PDF page(s) | Topic | Lecture § | Action | Why |
|---|---|---|---|---|---|
| `lecture_9.pdf` | 30 | CV tasks: classification / semantic seg. / detection / instance seg. | 4.1 | Reuse as-is | Clearest task comparison. `YOLO - Recitation.pdf` p.4 duplicates it, so skip that one. |
| `lec12-object.pdf` | 24 | Detection: unbounded number of boxes | 4.1 | Reuse as-is | States the core challenge in one picture |
| `lecture_9.pdf` | 67 | Single object: class head + box head | 4.2 | Reuse as-is | Simple two-head diagram |
| `lecture_9.pdf` | 71 | Multiple objects, variable output size | 4.3 | Reuse as-is | Motivates every architecture that follows |
| `lec12-object.pdf` | 69 | IoU formula | 4.5 | Reuse as-is | Clean colour-coded formula |
| `in4310_2023_slides_object_detection.pdf` | 35 | IoU: poor / good / excellent | 4.5 | Reuse as-is | Builds intuition for thresholds |
| `lecture_9.pdf` | 76 | Sliding window + "very expensive" | 5.1 | Reuse as-is | Final build of p.72–76; skip p.72–75 |
| `lecture_9.pdf` | 77 | Region proposals (selective search) | 5.2 | Reuse as-is | Correct and concise |
| `lecture_9.pdf` | 85 | "Slow" R-CNN with problem + idea | 5.3 | Reuse as-is | Final build of p.78–85; one slide tells the whole step |
| `lecture_9.pdf` | 91 | Fast R-CNN | 5.4 | Reuse as-is | Final build of p.86–91 |
| `lecture_9.pdf` | 97 | Region Proposal Network | 5.5 | Reuse as-is | Final build of p.92–97 |
| `lecture_9.pdf` | 113 | Faster R-CNN overview | 5.5 | Reuse, move | Sits in the instance-seg. part of the deck but is the best overview |
| `lecture-paola-object-detection.pdf` | 23 | Test-time speed R-CNN / Fast / Faster | 5.6 | **Adapt** | Title says "RCNN vs Fast-RCNN" but the chart has three models; fix the title |
| `lec12-object.pdf` | 64 | "Is it possible to do detection in one shot?" | 5→6 | Reuse as-is | A ready-made transition slide |
| `in4310_2023_slides_object_detection.pdf` | 14 | Two-stage vs one-stage block diagrams | 6.1 | Reuse as-is | Simplest comparison |
| `lecture_9.pdf` | 105 | YOLO: grid → boxes → final detections | 6.2 | Reuse as-is | Best YOLO visual; p.100–104 are its builds. `in4310` p.34 and the YOLO paper figure duplicate it |
| `lec12-object.pdf` | 66 | YOLO detector: 7×7×30, speed vs accuracy | 6.2 | Reuse as-is | Gives concrete numbers |
| `in4310_2023_slides_object_detection.pdf` | 32 | Multiple overlapping predictions | 7.1 | Reuse as-is | The NMS hook |
| `lec12-object.pdf` | 73–74 | NMS idea + greedy algorithm | 7.3 | Reuse as-is | Show **before** evaluation (the deck has them after) |
| `lec12-object.pdf` | 68 | TP/FP decided by IoU > 0.5 | 9.1 | Reuse as-is | Links IoU to evaluation |
| `in4310_2023_slides_object_detection.pdf` | 44–48 | TP/FP/FN → precision/recall → PR curve → AP → mAP | 9.1–9.3 | Reuse as-is | A clean consecutive sequence |

### Reuse — optional

| Deck | PDF page(s) | Topic | Lecture § | Action | Why |
|---|---|---|---|---|---|
| `lec12-object.pdf` | 29–31 | HOG pedestrian detector | 3.3 | Reuse as-is | Classical-detection baseline |
| `lecture_9.pdf` | 69 | Multitask loss | 4.2 | Reuse as-is | Only if students ask how it learns |
| `lec12-object.pdf` | 27 | Sliding window, multiple scales | 5.1 | Reuse as-is | Alternative to `lecture_9` p.76 |
| `in4310_2023_slides_object_detection.pdf` | 22–25 | Anchors on the feature map, multi-scale | 5.5 / 6.3 | Reuse as-is | Explains anchors and why scale matters; note YOLOv8 is anchor-free |
| `lec12-object.pdf` | 63 | mAP before/after CNNs | 5.6 | Reuse as-is | Motivation chart |
| `YOLO - Recitation.pdf` | 28 | YOLOv1 output tensor 7×7×30 | 6.2 | Reuse as-is | For the curious |
| `YOLO - Recitation.pdf` | 55 | Decoupled head (YOLOX) | 6.3 | Adapt | The idea YOLOv8 inherits; caption it as such |
| `YOLO - Recitation.pdf` | 24 | YOLO family timeline | 6.4 | Adapt | Ends at YOLOX/v5; add v8 and later |
| `lecture-paola-object-detection.pdf` | 27 | SSD multi-scale grids | 6.4 | Reuse as-is | Named only |
| `lecture_9.pdf` | 106 | DETR | 6.4 | Reuse as-is | One slide on "beyond YOLO" |
| `lec12-object.pdf` | 87–88 | Need for labelled data; long tail | 11.2 | Reuse as-is | Bridge to Session 05 |

### Skip

| Deck | PDF page(s) | Reason |
|---|---|---|
| `lecture_9.pdf` | 1–29 | Admin, transformer recap, ViT: off-topic |
| `lecture_9.pdf` | 32–63 | Semantic segmentation and upsampling: off-topic today |
| `lecture_9.pdf` | 114–147 | Mask R-CNN, saliency, CAM/Grad-CAM: off-topic |
| `lec12-object.pdf` | 1–23 | Scene-understanding discussion: interesting but long, and p.2 is course admin |
| `lec12-object.pdf` | 33, 35 | Present **Edge Boxes** under a "Selective search" heading (they are different methods); also duplicates |
| `lec12-object.pdf` | 45–48 | RoI pooling mechanics: too detailed for the goal |
| `lec12-object.pdf` | 70–72 | p.70 duplicates `in4310` p.46–48; p.71 is an empty animation build |
| `lec12-object.pdf` | 76–86 | Instance segmentation and pose |
| `in4310_2023_slides_object_detection.pdf` | 4, 6–7 | Centre-row/column box notation `(b_r, b_c, b_h, b_w)` conflicts with the code's `xyxy`; use the new box-format slide |
| `in4310_2023_slides_object_detection.pdf` | 15 | Lists **Swin Transformer** as a one-stage detector (it is a backbone) and calls YOLOv8 "latest" |
| `in4310_2023_slides_object_detection.pdf` | 26–31, 37–42 | FPN, anchor matching, hard negatives, focal loss: training detail |
| `lecture-paola-object-detection.pdf` | 1–22, 24–26, 28 | Duplicates the CS231n sequence (several figures are adapted from CS231n 2017) |
| `YOLO - Recitation.pdf` | 2–3 | Two conflicting agendas, titled "Intro to Image Segmentation" / "Image Processing" |
| `YOLO - Recitation.pdf` | 7 | Lists CIFAR and STL-10 as usable for detection; they are classification datasets with no boxes |
| `YOLO - Recitation.pdf` | 22, 66 | Blank grey placeholder slides |
| `YOLO - Recitation.pdf` | 29 | YOLOv1 loss: training only |
| `YOLO - Recitation.pdf` | 31–50, 52–65 | v2–v7 internals: far too much detail; v7 also appears before v6 |
| `YOLO - Recitation.pdf` | 50 | Says YOLOv5 used "int16 training"; it is FP16 mixed precision |
| `YOLO - Recitation.pdf` | 51 | **Misleading figure:** labelled YOLOv5 architecture, but the image is EfficientDet's BiFPN ("EfficientNet backbone"). Reuse only the backbone/neck/head bullet text |
| `YOLO - Recitation.pdf` | 67–82 | Lists MobileNet/SqueezeNet/SIFT as "detection" SOTA; segmentation losses: off-topic |

Minor inconsistency to be aware of: R-CNN's warped input size is 224×224 in `lecture_9.pdf` p.80 but 227×227 in `lecture-paola-object-detection.pdf` p.14. The original paper uses 227. It doesn't matter for this session; just don't show both.

### New slides or visuals needed (real gaps only)

| # | Topic | § | Why it's needed |
|---|---|---|---|
| N1 | OpenCV in one slide: arrays, BGR, coordinate origin | 2.1 | No deck covers OpenCV |
| N2 | Video as a frame loop (read → process → show/write → release) | 2.5 | Structures every practical script |
| N3 | Classical vs learned detector comparison table | 3.3 | Turns the motion demo into the motivation for §4 |
| N4 | One box in three formats (`xyxy` / `xywh` / normalized) | 4.4 | Decks use conflicting notation; the code uses `xyxy` |
| N5 | **"What we actually run: YOLOv8"**: 640 input, 3 scales, 8,400 candidates → conf → NMS | 6.3 | Decks stop at v7/YOLOX; this connects theory to the code |
| N6 | The same frame at `conf` 0.1 / 0.25 / 0.6 | 7.2 | Shows the precision/recall trade-off visually; generate it from the notebook |
| N7 | n / s / m FPS vs detections on the same frame | 8.5 | A measured speed/accuracy trade-off, using local weights |

---

## Appendix A — Practical issues to fix before teaching

### Files that are missing or referenced but unavailable
- **Video files are not in the repo:** `street2.mp4` (`multi_object_from_video.py` L7), `bottle.mp4` (`object_counting.py` L15) and `traffic.mp4` (`vehicle_with_train.py` L10). Their contents are unknown. Choose and commit one licensed running clip, or document where to download it.
- `people_with_train.py` exists only as a stale `__pycache__/people_with_train.cpython-313.pyc`. The source file is **not available**, so it isn't reviewed here.
- **No notebook exists yet.** `exercises/notebook/` contains only `.gitkeep`. Appendix B proposes notebook sections.
- `exercises/session-03-quiz.docx` is an **empty 0-byte file**, and its name refers to the old session numbering.
- `__pycache__/` folders are present in `code/`. Add them to `.gitignore`.

### Path and dependency bugs
- `read_image.py` L3 and `image_processing.py` L3 use `'lec_1\images\download.jpg'`. The `lec_1` folder doesn't exist (the image is at `classical cv/images/download.jpg`), and backslashes break on Linux/Colab. Because `imread` returns `None` silently, `resize` then crashes. Fix: build the path from `__file__` with `os.path.join` or `pathlib`.
- `simple_object_detection.py` L6 depends on `saved_original_image.jpg` written by `read_image.py` into the current directory.
- `YOLO("yolov8n.pt")` downloads weights into the working directory and ignores `code/models/`. Offline classrooms need the path `code/models/yolov8n.pt`. Also consider not committing the ~88 MB of `.pt` files (git LFS, or a download step).
- `model.track()` needs the `lap` package. It is **not installed locally** (checked: ultralytics 8.4.84 and OpenCV 4.13 are present; `lap` is missing). Ultralytics tries to auto-install it on first use, which fails without internet. Run `pip install lap` beforehand.

### GPU / Colab breakages
- `object_counting.py` L40 and `vehicle_with_train.py` L54 call `.numpy()` on tensors. On a **GPU (Colab)** these are CUDA tensors and the call raises an error. Use `.cpu().numpy()` or `.int().tolist()`.
- `cv2.imshow` does not work in Colab. Use `from google.colab.patches import cv2_imshow` for still images. For video, **don't display frame by frame**: write an MP4 and play it at the end.
- `results[0].plot()` returns **BGR**. Displaying it with matplotlib gives blue faces, so convert with `cv2.cvtColor(..., cv2.COLOR_BGR2RGB)`.
- **Webcam:** `cv2.VideoCapture(0)` has no camera in Colab (it runs on a remote VM). The JavaScript snapshot workaround grabs single frames, not a live stream. **Plan: live camera = local machine only. Colab = uploaded video.**
- **Uploaded video in Colab:** use `files.upload()` or mount Drive, and keep clips short (≤30 s, ≤720p) so CPU fallback stays usable. Check `cap.isOpened()` after opening.
- **Output codecs:** `XVID`/`.avi` (`object_counting.py` L22) and `mp4v` (`vehicle_with_train.py` L20) usually won't play inline in a browser or Colab. Re-encode to H.264 with `ffmpeg -vcodec libx264` before showing, or use Ultralytics `save=True`.

### Logic and teaching risks
- `burgler_presence.py`:
  - L57–58 saves a JPG for **every** frame with motion, which means hundreds of files in a minute.
  - The area threshold (L45) depends on resolution.
  - There is no blur before differencing, so the output is noisy.
  - Mention these points or fix them; they are themselves good discussion points.
- `multi_object_from_video.py` filters to people only (L19), despite its name.
- `object_counting.py`: the unique-ID count over-counts on ID switches. The `import numpy` inside the loop (L38) is unused. `FONT_HERSHEY_SCRIPT_SIMPLEX` is a cursive font, which is hard to read on a projector.
- `vehicle_with_train.py`: rename it, for example to `vehicle_tracking_trails.py`. "train" here means *trail*, and with an inference-only scope the name will confuse students.
- No `cap.isOpened()` check in `live_camera_feed.py` or `multi_object_from_video.py`. A missing camera or file exits silently.
- Naming: this folder is `04-…`, but the root `README.md` still calls this session "Session 3", and the `03-…` README is headed "Session 2". Align the numbering across the repo.

### Pre-session checklist
- [ ] One running clip committed or downloadable; tested locally and in Colab
- [ ] Pre-rendered annotated MP4 for the hook (webcam fallback)
- [ ] `pip install ultralytics opencv-python lap` done on the teaching machine; weights loaded from `code/models/`
- [ ] Image paths fixed; `.numpy()` calls made GPU-safe
- [ ] Colab notebook uses `cv2_imshow`, writes video instead of streaming, and has an upload cell

---

## Appendix B — Map to code and (proposed) notebook

The notebook doesn't exist yet. The proposed sections below follow the session flow so slides and notebook complement each other: slides carry the ideas, the notebook carries the implementation.

| Lecture § | Proposed notebook section | Existing code |
|---|---|---|
| 1 | N0 Setup: install, GPU check, load weights from `models/`, upload/choose clip | — |
| 2.2–2.3 | N1 Images: read, show, crop, resize, gray, blur, Canny | `classical cv/read_image.py`, `image_processing.py` |
| 2.4 | N2 Drawing on images | `classical cv/annotation.py` |
| 2.5 | N3 Video loop: read, process, write | `deep learning cv/live_camera_feed.py` L9–28; `object_counting.py` L16–25 |
| 3 | N4 Motion detector | `classical cv/burgler_presence.py` |
| 4.4–4.5 | N5 Box formats + `iou()` by hand | — (new) |
| 7 | N6 Confidence and NMS knobs on one frame | — (new) |
| 8.1–8.2 | N7 YOLO on an image; read the results object; draw yourself; save crops | `deep learning cv/simple_object_detection.py` + new cells |
| 8.3–8.5 | N8 YOLO on video: class filter, timestamps, CSV log, save MP4; model-size comparison | `deep learning cv/multi_object_from_video.py` + new cells |
| 8.4 | (local only) live camera | `deep learning cv/live_camera_feed.py` |
| 9.4 | N9 Error analysis: pause frames, label FP/FN/localization errors | — (new) |
| 10 | N10 ○ Tracking and counting | `deep learning cv/object_counting.py`, `vehicle_with_train.py` |

**Theory-only, so slides or whiteboard material:** 4.1–4.3, 5.1–5.6, 6.1–6.4, 9.1–9.3, 11.

**Further reading:** see `resources.md`, which includes the Computer Vision Bootcamp and its OpenCV / pretrained-YOLO code repository.
