# Eagles AI Academy — Computer Vision Track

Course materials for the **Eagles 27 AI Academy**: a five-session course that goes from machine-learning basics to a complete UAV target-localization pipeline, followed by a four-week final project.

Each session has slides, teaching notes, notebooks or code, exercises, and a reading list.

---

## Course Map

| # | Session | Main topics | Hands-on |
|---|---|---|---|
| 1 | [Machine Learning Foundations](sessions/01-intro-to-machine-learning/) | ML pipeline, train/val/test, leakage, linear regression, loss, gradient descent, over/underfitting | NumPy/pandas, baseline pipeline, gradient descent, churn assignment |
| 2 | [Neural Networks with PyTorch](sessions/02-neural-networks/) | Tensors, perceptron → MLP, activations, backprop, training loop, classification | PyTorch tensors, NN classifier, MAGIC Gamma Telescope exercise |
| 3 | [Intro to Computer Vision & CNNs](sessions/03-intro-to-computer-vision-and-cnns/) | Images as tensors, convolution, pooling, CNN architectures, augmentation, transfer learning | Build and train a CNN, EuroSAT exercise |
| 4 | [OpenCV & Object Detection](sessions/04-intro-to-opencv-and-object-detection/) | OpenCV basics, box formats, IoU, R-CNN family, YOLO, NMS, precision/recall/mAP | OpenCV scripts, YOLOv8 on images and webcam, fine-tuning YOLO on football video |
| 5 | [Custom Training & UAV Target Localization](sessions/05-uav-target-localization-workflow/) | Data collection, annotation, Roboflow, leakage-free splits, custom YOLO, camera geometry, GoPro telemetry, geolocation | End-to-end mission pipeline: video → GPS coordinates |
| — | [Final Project](final-project/) | 8 projects across 3 difficulty levels, 4 weeks | Build a complete CV system |

```
Session 1 ──► Session 2 ──► Session 3 ──► Session 4 ──► Session 5 ──► Final Project
ML basics     Neural nets    CNNs & CV     Detection     UAV mission    Your own system
```

---

## Repository Structure

```
eagles-ai-academy/
├── README.md                     ← you are here
├── LICENSE
├── docs/
│   └── AI_Academy_Training_Plan.docx
├── sessions/
│   ├── 01-intro-to-machine-learning/
│   ├── 02-neural-networks/
│   ├── 03-intro-to-computer-vision-and-cnns/
│   ├── 04-intro-to-opencv-and-object-detection/
│   └── 05-uav-target-localization-workflow/
└── final-project/
    ├── README.md
    └── CV_Final_Projects_Guide.pdf
```

A session folder usually contains:

| Folder / file | Contents |
|---|---|
| `README.md` | Session overview, topics, and how to use the materials |
| `slides/` | Lecture slides (PDF / PPTX) |
| `notebook/` | Lecture notebooks used live in class |
| `exercises/` | Practice notebooks and datasets for students |
| `code/` | Runnable scripts (Session 4) |
| `resources.md` | Videos, courses, and websites for further reading |

---

## Getting Started

**Option 1 — Google Colab (recommended for notebooks).** Open any `.ipynb` file on GitHub and click *Open in Colab*, or upload it to [colab.research.google.com](https://colab.research.google.com). Switch the runtime to GPU (*Runtime → Change runtime type → T4 GPU*) for Sessions 2–5.

**Option 2 — run locally.**

```bash
git clone https://github.com/zakariahmedd34/eagles-ai-academy.git
cd eagles-ai-academy
```

- Sessions 1–3: Python 3.10+ with `numpy pandas matplotlib scikit-learn torch torchvision jupyter`.
- Session 4: has its own [uv](https://docs.astral.sh/uv/) project. See [`sessions/04-intro-to-opencv-and-object-detection/code/README.md`](sessions/04-intro-to-opencv-and-object-detection/code/README.md).

## Final Project

After Session 5, students form teams of 2–3 and spend four weeks building a complete computer-vision system. The [Final Projects Guide](final-project/CV_Final_Projects_Guide.pdf) describes eight projects, their datasets, the timeline, the grading rubric, and what to submit. Summary: [`final-project/README.md`](final-project/README.md).

---

## License

Released under the [MIT License](LICENSE). Third-party datasets, papers, and course materials linked from this repository keep their own licenses.
