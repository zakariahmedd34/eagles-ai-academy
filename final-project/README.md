# Final Project — Computer Vision Track

**Eagles AI Academy**

The course ends with a four-week team project. Teams combine what they learned (images as tensors, CNNs, transfer learning, OpenCV, and object detection) to build a **complete system that solves a real problem**, not just a demo.

📄 **Full guide:** [`CV_Final_Projects_Guide.pdf`](CV_Final_Projects_Guide.pdf)

---

## What Every Project Must Include

| Requirement | What it means |
|---|---|
| Data analysis | Look at the data first: image counts, classes, box sizes, hard examples |
| Clean split | Separate train / validation / test sets with no data leakage |
| Baseline | A simple first model with measured results |
| 2+ experiments | Change one thing at a time and compare the results in a table |
| Error analysis | Show failure cases and explain them |
| Application | A script or app that turns raw images or video into a useful output |
| Speed | Report FPS or ms per image, and your hardware |

Teams of 2–3 · free GPUs (Google Colab / Kaggle) · do not commit datasets to Git.

---

## The Eight Projects

| # | Project | Level | Task | Dataset | Key question |
|---|---|---|---|---|---|
| 1 | **SafeSite:** Helmet Safety Monitor | L1 | Detection on video | Hard Hat Workers | How do we turn detections into reliable alerts? |
| 2 | **Lab to Field:** Plant Disease Classifier | L1 | Classification | PlantVillage → PlantDoc | Why does a lab model fail on real photos? |
| 3 | **Smart Parking:** Free Space Counter | L1 | Patch classification | PKLot | Does it still work in rain or in a new parking lot? |
| 4 | **Zero-Defect Inspector:** Factory Defect Detection | L2 | Anomaly detection | MVTec AD | How do we find defects we have never seen? |
| 5 | **Seeing in the Dark:** Night Object Detection | L2 | Detection | ExDark | Should we brighten the image or train on dark images? |
| 6 | **Eyes in the Sky:** Tiny Objects from Drones | L2 | Small-object detection | VisDrone | How do we find objects only a few pixels wide? |
| 7 | **CrowdFlow:** People Tracking and Counting | L3 | Detection + tracking | MOT17 | How do we keep the same ID for each person? |
| 8 | **How Far Is That Car?** Distance from One Camera | L3 | Detection + camera geometry | KITTI 3D Object | How do we turn pixels into metres? |

**Levels:** L1 Intermediate (lowest risk) · L2 Advanced (harder problem, new tool) · L3 Challenging (tracking or camera geometry).
A finished Level 1 project is better than an unfinished Level 3 project.

---

## Four-Week Timeline

| Week | Focus | Deliverable at the weekly check-in |
|---|---|---|
| 1 | Understand the problem, download and explore the data, build splits, run a baseline | Data notebook + baseline result |
| 2 | Train the main model, write evaluation code, look at errors | First results table |
| 3 | Run experiments, build the application | Experiment table + working prototype |
| 4 | Final test, speed test, report, demo video, slides | Final submission + presentation |

> **Golden rule:** get the whole pipeline working end to end with a simple model first (weeks 1–2), then improve it.

---

## Evaluation Rubric (100 points)

| Criterion | Points |
|---|---|
| Problem understanding | 10 |
| Dataset preparation & analysis | 15 |
| Technical implementation | 25 |
| Model performance & evaluation | 15 |
| Experiments & problem solving | 20 |
| Final application & presentation | 15 |
| **Bonus:** optional improvements or real-world testing | up to +5 |

---

## Final Submission

| Item | Requirements |
|---|---|
| Git repository | All code, a README (install, train, run), `requirements.txt`, no datasets |
| Trained model | Final weights shared by link (Google Drive or GitHub Release) |
| Report | PDF, 5–8 pages: problem, dataset, method, experiments, results, errors, limits, references |
| Demo video | 2–3 minutes showing the system working |
| Presentation | 10 minutes + 5 minutes of questions; every member explains part of the project |

**Before you submit:** the code runs from the README · the test set was used only at the end · the report's numbers match the code · datasets and code sources are credited.

---

**Previous:** [Session 5 — Custom Training & UAV Target Localization](../sessions/05-uav-target-localization-workflow/) · **Back to:** [Course overview](../README.md)
