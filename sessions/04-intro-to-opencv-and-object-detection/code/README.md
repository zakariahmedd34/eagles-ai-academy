# Object Detection Session: OpenCV → YOLO → Fine-tuning

| Part | Folder | What you learn |
|---|---|---|
| 1. Intro to OpenCV | `part1_opencv/` | Reading, processing and drawing on images |
| 2. Intro to YOLO | `part2_yolo_intro/` | Detecting objects in an image and from a webcam |
| 3. Fine-tuning | `part3_fine_tuning/` | Training YOLO on a football dataset, then running it on a match video |

```
code/
├── part1_opencv/
│   ├── read_image.py            # read / show / save an image
│   ├── image_processing.py      # resize, grayscale, blur, Canny edges
│   ├── annotation.py            # draw lines, rectangles, text
│   └── images/img1.jpg
├── part2_yolo_intro/
│   ├── simple_object_detection.py   # YOLOv8 on one image
│   └── live_camera_feed.py          # YOLOv8 on your webcam
├── part3_fine_tuning/
│   ├── football_yolo_finetune.ipynb # fine-tune on Google Colab
│   └── yolo_inference.py            # run the fine-tuned model on a video
├── models/          # put best.pt here
├── input_videos/    # put a football video here
└── pyproject.toml
```

---

## 1. Setup with uv

[uv](https://docs.astral.sh/uv/) is a fast Python package manager. It installs Python itself,
creates the virtual environment and installs the libraries in one command.

### Install uv

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS / Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Close the terminal, open a new one, and check it works: `uv --version`

### Install the project

```bash
cd sessions/04-intro-to-opencv-and-object-detection/code
uv sync
```

This creates a `.venv/` folder with Python 3.12 and installs `ultralytics` (YOLO + PyTorch), `opencv-python` and `numpy`.

> **NVIDIA GPU (optional):** the default PyTorch install on Windows runs on the CPU, which is fine for this session.
> For GPU speed, also run:
> `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 --reinstall`

### Run any script

```bash
uv run part1_opencv/read_image.py
```

`uv run` uses the project environment automatically, so you don't need to activate it.
(You can also activate it yourself: `.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on macOS/Linux, then use `python ...`.)

---

## 2. Part 1: Intro to OpenCV

```bash
uv run part1_opencv/read_image.py
uv run part1_opencv/image_processing.py
uv run part1_opencv/annotation.py
```

Press any key to close the image windows.

## 3. Part 2: Intro to YOLO

```bash
uv run part2_yolo_intro/simple_object_detection.py
uv run part2_yolo_intro/live_camera_feed.py      # press q to quit
```

The first run downloads `yolov8n.pt` (about 6 MB) automatically. This model was trained on the COCO dataset (80 classes such as person, car, dog and sports ball).

---

## 4. Part 3: Fine-tuning a football detector

A general YOLO model only sees "person" and "sports ball". It **can't** tell a player from a
goalkeeper or a referee. Fine-tuning teaches it our own 4 classes:
`ball`, `goalkeeper`, `player`, `referee`.

### Option A: just try the trained model (simplest)

1. Download **`best.pt`** (link shared by the instructor) and put it in `models/best.pt`.
2. Put a football video in `input_videos/` and name it `full.mp4`. A good source is the
   [DFL Bundesliga clips on Kaggle](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout/data).
3. Run:
   ```bash
   uv run part3_fine_tuning/yolo_inference.py
   # or with another video:
   uv run part3_fine_tuning/yolo_inference.py input_videos/my_video.mp4
   ```
4. The annotated video is saved in `runs/detect/predict*/`.

### Option B: train it yourself on Google Colab

Training needs a GPU, so we use the free GPU on Google Colab.

#### Step 1: Create a Roboflow account and get your API key

The datasets are hosted on [Roboflow Universe](https://universe.roboflow.com). The notebook downloads them with your personal API key.

1. Sign up for free at <https://app.roboflow.com>.
2. Open **Settings** (top-right menu) → **API Keys** (under your workspace).
3. Copy your **Private API Key**.

> ⚠️ **Never paste the API key into the notebook or code.** Anyone who sees the file could use your account.
> Use Colab Secrets instead (next step).

#### Step 2: The datasets

The notebook merges two public football datasets:

| Name in notebook | Roboflow Universe project |
|---|---|
| `original` | [roboflow-jvuqo / football-players-detection-3zvbc](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc) |
| `label3k`  | [label-gdoal / soccer-oilql](https://universe.roboflow.com/label-gdoal/soccer-oilql) |

On each page you can browse the labelled images. The notebook downloads them in **YOLOv8 format**:
an `images/` folder, plus a `labels/` folder with one `.txt` per image, where each line is
`class_id x_center y_center width height` (normalized 0 to 1, the same as `boxes.xywhn` in `live_camera_feed.py`).

**Making your own dataset:** create a project on Roboflow → upload images → draw boxes
with the *Annotate* tool → *Generate* a version (with a train/valid/test split) → *Download Dataset* →
format **YOLOv8** → it shows a code snippet with the `workspace`, `project` and `version` you can put in the `DATASETS` dictionary of the notebook.

#### Step 3: Run the notebook

1. Open <https://colab.research.google.com> → **Upload** → `part3_fine_tuning/football_yolo_finetune.ipynb`.
2. **Runtime → Change runtime type → T4 GPU**.
3. Click the **🔑 (Secrets)** icon in the left sidebar → **Add new secret**:
   - Name: `ROBOFLOW_API_KEY`
   - Value: your key from Step 1
   - Turn on **Notebook access**.
4. (Optional) Put starting weights in Google Drive at `MyDrive/football-finetune/best.pt`.
   If none are there, training starts from the pretrained `yolov8x.pt`.
5. Run the cells in order. The notebook:
   - downloads both datasets,
   - remaps their class names to `ball / goalkeeper / player / referee` and merges them,
   - fine-tunes the model (checkpoints are saved to your Drive, so a disconnect won't lose them),
   - compares the old and new models on the test split (mAP).
6. Download `runs/finetune_label3k/weights/best.pt` from your Drive into `models/best.pt`, then run Option A.

To run the notebook locally instead (needs a good GPU and changes to the Colab/Drive paths):
`uv sync --group notebook` then `uv run jupyter notebook`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `uv` not found | Open a new terminal after installing uv |
| `Could not open the camera` | Close other apps using the camera, or change `VideoCapture(0)` to `1` |
| Image window doesn't show / freezes | Click the window and press any key; don't close it with the X button |
| `Model not found: models/best.pt` | Download `best.pt` into the `models/` folder |
| Very slow on video | Normal on CPU. Try a short clip, or install the GPU version of PyTorch (see Setup) |
