# Session 4 — Introduction to OpenCV and Object Detection

**Eagles AI Academy — Computer Vision Track**

This session covers the path from images and video frames to labeled bounding boxes: handling visual data with OpenCV, understanding object detection architectures, running pretrained YOLOv8 models, and interpreting their predictions.

**Scope:** pretrained model inference. Custom dataset preparation, training, and fine-tuning belong to Session 05.

## Materials

| Type | File | Description |
|---|---|---|
| Slides | [`slides/session_04_openCV_and_object_detection.pdf`](slides/session_04_openCV_and_object_detection.pdf) | Lecture slides (PDF) |
| Code | [`code/`](code/) | Runnable scripts. Setup and run instructions: [`code/README.md`](code/README.md) |
| Code · Part 1 | [`code/part1_opencv/`](code/part1_opencv/) | Read, process, and annotate images with OpenCV |
| Code · Part 2 | [`code/part2_yolo_intro/`](code/part2_yolo_intro/) | Pretrained YOLOv8 on an image and a live webcam |
| Code · Part 3 | [`code/part3_fine_tuning/`](code/part3_fine_tuning/) | Fine-tune YOLO on a football dataset (Colab) and run it on video |
| Reading | [`resources.md`](resources.md) | Videos, courses, and websites |

Quick start:

```bash
cd code
uv sync
uv run part1_opencv/read_image.py
```

---

## 1. Object Detection Overview

- Object detection in images, recorded video, and live camera feeds.
- Classification: predicting an image-level class.
- Detection: predicting the locations and classes of multiple objects.
- Segmentation: identifying pixel-level regions.
- Detection outputs: bounding boxes, class labels, and confidence scores.
- The inference pipeline: input frames → model predictions → confidence filtering and NMS → annotated output.

## 2. OpenCV Fundamentals

### Image Representation

- Images as NumPy arrays.
- Image dimensions: height, width, and channels.
- Typical image data type: `uint8`.
- BGR and RGB channel order.
- The top-left image origin and horizontal/vertical coordinates.
- Drawing coordinates `(x, y)` versus array indexing `img[y, x]`.

### Reading, Displaying, and Saving Images

- Reading images with `cv2.imread`.
- Checking whether an image loaded successfully.
- Displaying images with `cv2.imshow` and handling keyboard input with `cv2.waitKey`.
- Saving images with `cv2.imwrite`.

### Basic Image Processing

- Resizing images.
- Converting color images to grayscale.
- Gaussian blur and smoothing.
- Canny edge detection.
- Cropping regions using `img[y1:y2, x1:x2]`.
- Hand-designed image operations and learned CNN features.

### Image Annotation

- Drawing lines, rectangles, and text.
- `cv2.line`, `cv2.rectangle`, and `cv2.putText`.
- Displaying bounding boxes, class names, and confidence scores.

### Video and Camera Input

- Video as a sequence of image frames.
- Opening a video file or camera with `cv2.VideoCapture`.
- Reading, processing, and displaying frames in a loop.
- Handling the end of a video or a failed frame read.
- Saving processed frames with `cv2.VideoWriter`.
- Frame rate, frame size, and video codecs.
- Releasing video and display resources.

## 3. Classical Motion Detection — Optional

### Frame-Difference Pipeline

- Grayscale conversion.
- Comparing a frame with an earlier frame.
- Thresholding the difference image.
- Finding contours and filtering small regions by area.
- Drawing bounding boxes around changing regions.

### Capabilities and Limitations

- Detecting visual change without training data.
- Motion regions do not provide semantic object classes.
- Stationary objects may not appear in the difference image.
- Lighting changes and camera movement can produce false detections.
- Nearby moving objects can merge into one region.
- Thresholds depend on the scene, resolution, and camera.

| Aspect | Frame-difference motion detector | Learned object detector |
|---|---|---|
| Output | Regions of visual change | Object boxes, classes, and scores |
| Object identity | Not identified | Predicted from known classes |
| Stationary objects | Usually missed | Can be detected |
| Basis | Hand-designed operations and thresholds | Features learned from training data |

## 4. Detection Outputs and Bounding Boxes

### Class and Location

- Predicting both what an object is and where it is.
- Classification and box-regression outputs.
- Multiple objects and a variable number of final detections per image.

### Bounding-Box Formats

| Format | Representation | YOLO result attribute |
|---|---|---|
| `xyxy` | Left, top, right, bottom coordinates | `boxes.xyxy` |
| `xywh` | Center x, center y, width, height | `boxes.xywh` |
| Normalized `xyxy` | Corner coordinates divided by image width and height | `boxes.xyxyn` |
| Normalized `xywh` | Center and size divided by image width and height | `boxes.xywhn` |

- Converting corner coordinates into center coordinates and dimensions.
- Normalizing x coordinates and widths by image width.
- Normalizing y coordinates and heights by image height.
- Using corner coordinates for drawing and cropping.

### Intersection over Union (IoU)

- Measuring the overlap between two bounding boxes.
- `IoU = intersection area / union area`.
- Interpreting low and high overlap.
- IoU in duplicate suppression and detection evaluation.

## 5. From Sliding Windows to Two-Stage Detectors

### Sliding Windows

- Classifying image crops at multiple positions, scales, and aspect ratios.
- Computational cost of processing many overlapping crops.

### Region Proposals

- Selecting regions likely to contain objects.
- Reducing the number of regions passed to a classifier.

### R-CNN

- Generating region proposals.
- Running a CNN separately on each proposed region.
- Classifying regions and refining their bounding boxes.
- High computation cost from repeated CNN processing.

### Fast R-CNN

- Computing a shared feature map for the image.
- Extracting region features from that feature map.
- Predicting classes and refining boxes from region features.
- External region proposal generation remains a separate step.

### Faster R-CNN

- Using a Region Proposal Network (RPN) to generate proposals.
- Sharing image features between proposal generation and detection.
- Anchors as reference box shapes at feature-map locations.
- Two stages: proposing regions, then classifying and refining them.

## 6. One-Stage Detectors and YOLO

### One-Stage vs Two-Stage Detection

- Predicting boxes and classes directly from image features versus using a separate proposal stage.
- Computation sharing and inference speed.
- Speed–accuracy trade-offs depend on the model, input size, hardware, and dataset.

### Original YOLO Idea

- Dividing an image into a grid.
- Predicting bounding boxes and class information in one network pass.
- Converting multiple predictions into final detections.
- The original YOLOv1 `7 × 7 × 30` output representation.

### YOLOv8 Overview

- Backbone: extracting image features.
- Neck: combining features across scales.
- Detection head: predicting locations and class scores.
- Multi-scale prediction for objects of different sizes.
- For a square `640 × 640` input, prediction maps of `80 × 80`, `40 × 40`, and `20 × 20` yield 8,400 candidate locations.
- Confidence filtering and NMS produce the final detections.
- Model-size variants: `yolov8n`, `yolov8s`, and `yolov8m`.
- Comparing model size, inference speed, and detection quality.

### Other Detection Approaches — Brief Overview

- SSD and predictions at multiple feature-map scales.
- DETR and transformer-based set prediction without conventional NMS.

## 7. Confidence Filtering and Non-Maximum Suppression

### Confidence Scores

- Scores associated with predicted object classes.
- Removing predictions below a confidence threshold.
- Effects of lower and higher confidence thresholds on retained detections.
- The relationship between confidence thresholds, missed objects, and false positives.

### Non-Maximum Suppression (NMS)

- Multiple candidate boxes covering the same object.
- Keeping a high-scoring box and suppressing sufficiently overlapping alternatives.
- Using IoU to determine overlap.
- Class-aware suppression.
- Lower NMS IoU thresholds produce more aggressive suppression.
- Higher NMS IoU thresholds allow more overlapping boxes to remain.
- Distinguishing the NMS IoU threshold from the IoU threshold used for evaluation.

## 8. Pretrained YOLO Inference

### Image Inference

- Loading pretrained YOLO weights.
- Passing an image to the model.
- Displaying and saving annotated predictions.
- COCO-trained models and their 80-class vocabulary.

### Inspecting Predictions

| Output | Meaning |
|---|---|
| `boxes.xyxy` | Bounding-box corner coordinates |
| `boxes.conf` | Detection confidence scores |
| `boxes.cls` | Predicted class IDs |
| `results[0].names` | Class ID-to-name mapping |
| `results[0].speed` | Reported processing timings |

- Converting predictions into readable class, score, and coordinate records.
- Drawing boxes and labels manually.
- Cropping detected regions from an image.

### Video and Live Camera Inference

- Running inference on individual frames in the OpenCV loop.
- Filtering predictions by class, such as people in a COCO-trained model.
- Associating video detections with timestamps.
- Saving annotated video.
- Exporting detection records to CSV.

### Inference Parameters

- `conf`: minimum confidence for retained detections.
- `iou`: overlap threshold for NMS.
- `classes`: selected class IDs.
- `imgsz`: inference image size.
- Model variant: balancing computation and detection quality.
- Effects on processing speed, small-object detection, missed detections, and duplicate boxes.

### Local and Notebook Execution

- Local camera capture and display windows.
- Notebook image display and color conversion.
- Processing uploaded videos and playing saved results in Colab.
- Differences between a local webcam and a remote notebook runtime.

## 9. Evaluation and Error Analysis

### Matching Predictions to Ground Truth

- Correct class and sufficient IoU for a valid match.
- One-to-one matching between predictions and ground-truth objects.
- True positives: correctly matched detections.
- False positives: unmatched predictions, including wrong classes and duplicates.
- False negatives: ground-truth objects without a valid matched prediction.
- Localization errors: boxes that poorly overlap the target.

### Precision and Recall

- `Precision = TP / (TP + FP)`.
- `Recall = TP / (TP + FN)`.
- Precision measures how many predicted detections are correct.
- Recall measures how many ground-truth objects are detected.
- How confidence thresholds affect the precision–recall trade-off.

### AP and mAP

- Precision–recall curves across confidence thresholds.
- Average precision (AP) summarizes the precision–recall curve for a class.
- Mean average precision (mAP) averages AP across classes.
- `mAP@0.5`: evaluation at an IoU threshold of 0.5.
- `mAP@0.5:0.95`: averaging across IoU thresholds from 0.5 to 0.95 in steps of 0.05.

### Visual Error Analysis

- False detections and missed objects.
- Loose, tight, or displaced bounding boxes.
- Duplicate detections.
- Difficult examples involving small objects, occlusion, or crowded scenes.
- Objects outside the pretrained model's class vocabulary.
- The difference between visually convincing output and measured performance.

## 10. Tracking and Counting — Optional

- Detection within one frame versus tracking across frames.
- Associating detections over time.
- Track IDs and object trajectories.
- Adding a tracker through `model.track()`.
- Counting unique tracked objects rather than summing detections across frames.
- ID switches and their effect on counts.

## 11. Custom Detection: Connection to Session 05

- Limits of a fixed pretrained class vocabulary.
- Defining custom target classes.
- Collecting and labeling task-specific images.
- Training or fine-tuning a detector for those targets.

## Resources

Source presentations named in the supplied material:

- `https://cs231n.stanford.edu/slides/2025/lecture_9.pdf`
- `https://web.eecs.umich.edu/~ahowens/eecs504/w20/slides/lec11-object.pdf`
- `https://www.uio.no/studier/emner/matnat/ifi/IN3310/v23/lecture-materials/in4310_2023_slides_object_detection.pdf`
- `https://www.cs.rice.edu/~vo9/deeplearning/2019/`

Additional course links and the Computer Vision Bootcamp reference repository are listed in `resources.md`.

---

**Previous:** [Session 3 — Intro to Computer Vision & CNNs](../03-intro-to-computer-vision-and-cnns/) · **Next:** [Session 5 — Custom Training & UAV Target Localization](../05-uav-target-localization-workflow/)
