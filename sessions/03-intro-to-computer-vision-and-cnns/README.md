# Session 3 — Intro to Computer Vision and CNNs

**Eagles AI Academy — Computer Vision Track** · session document

A topic guide: headings only. Each heading is a thing to explain; the detail, the examples and the figures come later. Ordered the way it should be taught — the notebook mapping is in the last table.

**Legend** — 🖼 needs a figure to work · ▶ live demo · 🧮 has a formula to derive · 💬 discussion point

**Depth sources** — tagged per part: `[CS231n]` cs231n.github.io · `[MIT]` 6.S191 Lecture 3 · `[d2l]` d2l.ai ch. 7–8 · `[LP]` learnpytorch.io 03/04/06

## Materials

| Type | File | Description |
|---|---|---|
| Slides | [`slides/eagles-session-03.pdf`](slides/eagles-session-03.pdf) | Lecture slides (PDF) |
| Slides | [`slides/intro-cnn__slides_p1.pdf`](slides/intro-cnn__slides_p1.pdf), [`slides/intro-cnn_slides_p2.pdf`](slides/intro-cnn_slides_p2.pdf) | CNN deep-dive slides, parts 1 and 2 |
| Slides | [`slides/mit-deep-learning.pdf`](slides/mit-deep-learning.pdf) | MIT 6.S191 reference slides |
| Document | [`Intro_to_computer_vision_doc.pdf`](Intro_to_computer_vision_doc.pdf) | Written companion to the session |
| Notebook | [`notebook/02_computer_vision_and_cnns_v2.ipynb`](notebook/02_computer_vision_and_cnns_v2.ipynb) | Main lecture notebook (latest version) |
| Notebook | [`notebook/02_computer_vision_and_cnns.ipynb`](notebook/02_computer_vision_and_cnns.ipynb) | Earlier version of the notebook |
| Exercise | [`exercises/03_cnn_eurosat_exercises.ipynb`](exercises/03_cnn_eurosat_exercises.ipynb) | Satellite land-use classification with CNNs (EuroSAT) |
| Figures | [`images/`](images/) | Figures used in this guide |
| Reading | [`resources.md`](resources.md) | Videos, courses, and websites |

---

# Part 0 — Framing

## 0.1 Where we are
- From Session 1: tables of numbers → today: images
- What carries over unchanged
- What images break

## 0.2 What we build today ▶
- The end state, shown first

## 0.3 Setup
- Colab, GPU runtime, library versions

---
# Part 1 — Computer Vision: From Tasks to Pixels `[MIT] [CS231n]`

## 1.1 What computer vision is
- Definition: from pixels to meaning
- Vision as an inverse problem 🖼
- Why it was considered impossibly hard until recently

## 1.2 The task landscape 🖼
- Classification — one label per image
- Classification + localization
- Object detection — labels and boxes
- Semantic segmentation — a label per pixel
- Tracking across frames
- Pose estimation
- Which one today, which one in Sessions 3–4

![alt text](images/computer_vision_tasks_explained.png)

# What Computers 'See'


## 1.3 (Images are Numbers) What a pixel is
- An image is a grid of pixels
- Each pixel stores a value representing its brightness or color
- Image resolution: width × height in pixels
- What happens when we shrink an image 🖼️

![alt text](images/image-3.png)

## 1.4 Colour
- Grayscale: one value per pixel
- RGB: three channels 🖼
- Channels as stacked planes
- Other colour spaces and when they matter (HSV, BGR in OpenCV — Session 3)

<!-- ## 2.3 Images as arrays, matrices and tensors (in code )
- An image is a 3D array 🖼
- Rank, shape, axes
- Layout conventions: `H×W×C` vs. `C×H×W`
- The batch axis: `N×C×H×W`
- Row-major memory and why `permute` is cheap -->

<!-- ## 2.4 Data types and value ranges (in code )
- `uint8` 0–255 vs. `float32` 0–1
- Where silent bugs come from -->

<!-- ## 2.6 Images as points in a very high-dimensional space 🖼
- One image = one vector of 150,528 numbers
- The curse of dimensionality
- Why natural images occupy a tiny manifold of that space
- 💬 How many possible 224×224 images are there? -->

## 1.5 From pixels to meaningful features 🖼

- We see objects; the computer receives pixel values.
- What visual patterns help us recognize an object?
- Examples: eyes and nose in faces; wheels and headlights in cars.
- Introduce features as useful patterns for recognition.

## 1.6 Hand-crafted features 🖼

- Traditional pipeline: image → feature extraction → classifier.
- Humans choose which features to extract.
- Examples: edges, corners, textures.
- Briefly mention HOG and SIFT without going into their details.

## 1.7 Why vision is hard 🖼
- Viewpoint variation
- Scale variation
- Deformation
- Occlusion
- Illumination
- Background clutter
- Intra-class variation
- The semantic gap: pixels carry no meaning

![alt text](images/image-2.png)

## 1.8 Learning features from data 🖼

- Can the model learn useful features instead of us designing them?
- Hand-crafted feature extraction vs. learned feature extraction.
- Learning a hierarchy: edges → patterns → object parts.
- End-to-end learning: learn the features and the prediction together.

<!-- ## 1.9 Two eras of solving it 🖼
- Hand-engineered features: edges, corners, HOG, SIFT
- Why hand-engineering stalls
- The data-driven approach: show examples, let the model find the features
- End-to-end learning as the shift `[MIT]`

## 1.10 A baseline before any network `[CS231n]`
- Nearest-neighbour classification on raw pixels
- Why pixel distance is a bad similarity measure 🖼
- The number to beat, and random chance as the floor
- Linear classifier as template matching 🖼

## 1.11 Methodology, stated once 🧮
- Train / validation / test, and what each is for
- **The test set is touched once, at the very end** `[CS231n]`
- Cross-validation when data is scarce
- Hyperparameters vs. parameters -->

---

# Part 2 — Preparing Image Data

## 2.1 Images as arrays and tensors — in code

- Inspect an image’s shape, pixel values, and channels.
- Grayscale: `H × W`; RGB: `H × W × C`.
- PyTorch layout: `C × H × W`.
- Reorder dimensions using `permute`.
- The batch axis: `N × C × H × W`.
- `uint8` in 0–255 vs. floating-point values scaled to 0–1.

2.2 Building and splitting an image dataset**

- Images, labels, and clear class definitions.
- Collect examples covering the visual variations discussed earlier.
- Label noise and class balance.
- Train / validation / test: what each is used for.
- Keep related frames from the same recording / session / flight in one split.
- 💬 Where would leakage hide in UAV footage?
- Use validation for model choices; reserve the test set for final evaluation.

## 2.3 Preprocessing
- Resize and preserve aspect ratio where appropriate.
- Resize-and-crop.
- Random crop during training vs. a consistent crop during evaluation.
- Scaling values vs. per-channel normalization.
- Compute normalization statistics from training data only.
- For pretrained models, follow their expected preprocessing.
---

# Part 3 — Why Not a Fully Connected Network `[MIT] [d2l]`

## 3.1 The naive approach 🖼
- Flatten the image, feed it to `nn.Linear`
- It does work — establish the number

## 3.2 Failure 1: parameter explosion 🧮
- One weight per pixel per hidden unit
- The count at 28×28, 224×224, 1080p
- Memory and compute consequences

## 3.3 Failure 2: no spatial structure 🖼
- Flattening destroys adjacency
- The model cannot know which pixels were neighbours
- ▶ Experiment: shuffle pixel positions, retrain, compare 💬

## 3.4 Failure 3: no translation awareness 🖼
- The same object in a new position is a new input pattern
- Every position must be learned separately

## 3.5 What the right model must assume
- Locality
- Stationarity / weight sharing
- Compositionality
- The word for this: **inductive bias**

---

# Part 4 — Convolution `[d2l] [CS231n] [MIT]`

## 4.1 From dense connections to local patches 🖼
- Connect a neuron to a patch, not the whole image `[MIT]`
- Slide the same patch detector everywhere
- These two steps *are* a convolution

## 4.2 The operation 🖼🧮
- Kernel / filter as a small weight grid
- Element-wise multiply, sum, write one output number
- The feature map
- Worked example by hand on a small grid
- ▶ Interactive: Image Kernels, CNN Explainer
- Footnote: convolution vs. cross-correlation

## 4.3 What a filter detects 🖼
- Edge filters, Sobel, blur, sharpen
- A filter as a template matcher
- High response = the pattern is present here

## 4.4 Spatial arrangement 🧮 `[CS231n]`
- Kernel size
- Stride
- Padding: valid / same, and why zero-padding at all
- Output-size formula, and how to derive it
- 💬 What happens to information at the borders?

## 4.5 Depth: channels in, filters out 🖼
- One filter spans **all** input channels
- Weight shape `[out_channels, in_channels, kH, kW]`
- `out_channels` = number of independent feature detectors
- Parameter count of a conv layer 🧮
- Parameter count is independent of input resolution

## 4.6 Parameter sharing, stated properly `[CS231n]`
- The same weights at every location
- What it buys: fewer parameters, position-independent detection
- When it is the wrong assumption

## 4.7 Receptive field 🖼🧮
- The input region one unit can see
- Growth through stacking: 3×3 + 3×3 = 5×5
- Why deep stacks of small filters beat one big filter
- Effective receptive field vs. theoretical

## 4.8 Equivariance and invariance 🖼
- Convolution is translation **equivariant**
- Pooling and global pooling buy **invariance**
- What CNNs are *not* invariant to: rotation, scale
- 💬 Which does a UAV detector need?

## 4.9 Variants worth naming only `[CS231n]`
- 1×1 convolution: channel mixing and dimensionality reduction
- Dilated / atrous convolution: receptive field without cost
- Depthwise separable convolution: the efficiency trick behind mobile models
- Transposed convolution: upsampling (used in segmentation)

---

# Part 5 — The Rest of the Network

## 5.1 Non-linearity
- Why a stack of convolutions alone is still linear 🧮
- ReLU, and why it won
- Leaky ReLU, GELU — named, not derived
- Where activation sits in the block

## 5.2 Pooling `[d2l] [CS231n]`
- Max pooling 🖼
- Average pooling
- Downsampling: what survives, what is discarded
- Pooling has no parameters
- Global average pooling, and replacing the FC head with it
- Modern view: strided convolutions instead of pooling `[CS231n]`

## 5.3 Normalization inside the network
- Internal covariate shift, and the honest caveat about that explanation
- Batch Normalization: what it computes 🧮
- Train-time vs. inference-time behaviour 🖼
- Why `model.train()` / `model.eval()` is not optional
- LayerNorm / GroupNorm — named only

## 5.4 The classification head
- Flatten or global-pool the feature map
- Fully connected layers
- Logits
- FC → CONV equivalence `[CS231n]`

## 5.5 From logits to a decision 🧮
- Softmax 🖼
- Cross-entropy loss, and its shape
- Why the loss is huge when confident and wrong
- Sigmoid/binary vs. softmax/multi-class
- Confidence is not calibrated probability 💬

## 5.6 The anatomy of a CNN, assembled 🖼
- `[conv → activation → pool]` as the repeating block
- Feature extractor (backbone) vs. classification head
- The shape journey: spatially smaller, channel-wise deeper 🧮
- Walking one image through, layer by layer

## 5.7 Design rules of thumb `[CS231n]`
- Input sizes that divide cleanly by 2
- Small filters, stride 1, same-padding; pooling does the shrinking
- When to double the channel count
- Where the parameters and where the compute actually sit
- Memory accounting: activations, parameters, gradients — matters on a drone

---

# Part 6 — Architectures: A Visual History `[CS231n] [d2l]`

## 6.1 Reading an architecture diagram 🖼
- What the boxes and numbers mean

## 6.2 LeNet-5 (1998)
- The first working CNN; digits

## 6.3 AlexNet (2012) 🖼
- The ImageNet moment
- ReLU, dropout, GPUs, augmentation
- Why 2012 and not earlier: data + compute

## 6.4 ZFNet (2013)
- Won by *looking* at what the network learned — bridges to Part 8

## 6.5 VGG (2014) 🖼
- Depth from uniform 3×3 blocks
- Where its 138M parameters live

## 6.6 GoogLeNet / Inception (2014) 🖼
- Multi-branch blocks, 1×1 bottlenecks
- Fewer parameters than VGG

## 6.7 The degradation problem 🖼
- Deeper plain networks got worse **on the training set**
- Not overfitting — an optimization failure

## 6.8 ResNet (2015) 🖼🧮
- The residual block: learn a correction, add the input back
- Why the skip path helps gradients flow
- Stages, downsampling, bottleneck blocks
- The architecture we fine-tune later

## 6.9 Named for completeness
- DenseNet
- MobileNet / EfficientNet — the accuracy-per-FLOP line, relevant for onboard inference
- Vision Transformers — what changed, and why CNNs are still the default on small data

## 6.10 How to choose 💬
- Accuracy vs. latency vs. memory
- What runs on a drone's compute module

---

# Part 7 — Training a CNN in Practice `[LP]`

## 7.1 The loop, unchanged from Session 1
- Forward → loss → zero-grad → backward → step
- What changes: an inner loop over batches

## 7.2 Data loading
- `Dataset` and `DataLoader` as a division of labour
- Batching, shuffling, workers
- Transform pipelines, and that they run per sample
- Loading from folders of images: the folder name is the label
- **Plot a batch before training** 🖼

## 7.3 Batches and the optimizer
- Why batches at all: memory and gradient noise
- Batch size as a trade-off
- SGD, momentum, Adam — behaviour, not derivation
- Learning rate as the one hyperparameter that matters most 🖼
- Schedules, warmup — named

## 7.4 Initialization and seeds
- Why random init matters
- Reproducibility and its limits

## 7.5 Reading learning curves 🖼
- Underfitting
- Overfitting
- The ideal shape
- The gap between train and validation as the diagnostic
- 💬 Which curve are we looking at, and what is the next action?

## 7.6 Fighting overfitting: more data
- Data augmentation as free data 🖼
- Geometric: flip, rotate, crop, scale
- Photometric: brightness, contrast, colour
- Noise and erasing
- **Label-preserving is the only rule that matters** 🖼
- When an augmentation lies: mirrored left/right, rotated thumbs-up, colour when colour is the class
- Augment training only — never validation or test
- In detection, geometric augmentation must move the boxes too (Session 3)
- 💬 Which augmentations are illegal for *our* classes?

## 7.7 Fighting overfitting: regularization
- Weight decay / L2
- Dropout 🖼
- Early stopping
- Label smoothing — named
- The interaction between BatchNorm and dropout

## 7.8 Class imbalance
- Why accuracy lies
- Weighted loss, resampling

## 7.9 Experiment discipline
- Change one thing at a time
- Log everything; keep a results table
- Checkpointing and saving the best model
- Saving weights vs. saving the model

---

# Part 8 — Looking Inside the Network `[CS231n]`

## 8.1 Why interpretability is not optional
- "It got 94%" is not understanding
- Shortcut learning: the model may be reading the background 💬

## 8.2 First-layer filters 🖼
- Random noise before training
- Edges and colour blobs after
- Smooth filters = healthy training; noisy = something is wrong

## 8.3 Feature maps through depth 🖼
- What each block responds to
- Sparse, localized activations in a trained net
- Dead units

## 8.4 What a deep unit responds to 🖼
- Image patches that maximally activate a unit
- The hierarchy: edges → textures → parts → objects
- Zeiler & Fergus as the canonical figure

## 8.5 Which pixels drove the decision 🖼
- Occlusion sensitivity
- Saliency from the input gradient
- Grad-CAM as the practical tool
- Guided backprop — named

## 8.6 The feature space 🖼
- Embeddings / "CNN codes"
- t-SNE of the test set: semantic, not pixel, similarity
- This is exactly what transfer learning reuses — bridge to Part 9

---

# Part 9 — Transfer Learning `[CS231n] [LP]`

## 9.1 The idea 🖼
- Features learned on millions of images are generic
- Early layers = generic, late layers = dataset-specific
- Reuse the backbone, replace the head

## 9.2 ImageNet
- A **dataset**, not an architecture — the distinction, stated loudly
- ~1.2M images, 1,000 classes
- The ILSVRC error curve by year 🖼
- "Pretrained on ImageNet" = architecture + weights, two separate choices
- A pretrained model can only answer with its own classes 💬
- Pretrained input requirements: size, normalization, and matching them exactly

## 9.3 The three strategies `[CS231n]`
- Fixed feature extractor: freeze everything, train a new head
- Fine-tuning: unfreeze the last block(s) and continue training
- From scratch: when transfer does not apply
- Freezing mechanically: `requires_grad = False` 🖼

## 9.4 Choosing a strategy 🖼
- The decision table: dataset size × similarity to the source domain `[CS231n]`
  - small + similar → linear classifier on features
  - large + similar → fine-tune
  - small + different → features from an *earlier* layer
  - large + different → fine-tune deeply, or train from scratch
- Where UAV imagery sits on that table 💬

## 9.5 Fine-tuning practice
- A smaller learning rate for pretrained weights than for the new head 🧮
- Discriminative / layer-wise learning rates
- How many layers to unfreeze, and in what order
- BatchNorm statistics when fine-tuning on small batches
- Catastrophic forgetting

## 9.6 Domain gap
- Natural photos vs. aerial / thermal / grayscale imagery
- What transfers and what does not
- 💬 Would ImageNet features help on a top-down drone image?

## 9.7 This was the demo all along ▶
- Teachable Machine = frozen MobileNet + a tiny trained head
- Why it learned in seconds from 150 images

---

# Part 10 — Evaluation and Error Analysis

## 10.1 Accuracy and its limits
- When one number is enough, and when it hides everything

## 10.2 Per-class performance 🖼
- Precision, recall, F1 per class
- Macro vs. micro averaging

## 10.3 The confusion matrix 🖼
- Reading the diagonal and the off-diagonal
- Which pairs of classes get mixed up, and why

## 10.4 Confidence
- Softmax scores vs. real probability
- Threshold choice
- Over-confident wrong predictions 🖼

## 10.5 Looking at the mistakes 🖼
- The most confident errors first
- Model error vs. ambiguous image vs. wrong label
- 💬 Would a human get this one right?

## 10.6 Comparing models honestly
- Same splits, same preprocessing, same budget
- Parameters, training time, inference latency, accuracy — one table
- Is a 64×64 CNN vs. a 224×224 ResNet a fair comparison? 💬
- Small test sets: when a 3% difference is noise

---

# Part 11 — Beyond Classification

## 11.1 The backbone idea 🖼
- Everything else reuses the feature extractor we just built

## 11.2 Where the head changes `[MIT]`
- Detection: boxes + classes → Session 3
- Segmentation: a label per pixel, upsampling back to full resolution
- Keypoints, depth, control

## 11.3 Bridge to Session 3
- Classification vs. detection on the same image 🖼
- What OpenCV is for
- What YOLO adds

---

# Part 12 — Wrap-Up

## 12.1 Key takeaways
- The ten sentences a student must leave with

## 12.2 Common bugs checklist
- Wrong tensor layout
- Forgotten `model.eval()`
- Normalization mismatch between train and inference
- Augmenting the test set
- Leakage between splits
- Class-index / label-name mismatch

## 12.3 Glossary
- One line each, for the terms introduced today

## 12.4 Exercises

## 12.5 Reading map
- What to read for depth, per part — see `resources.md`

---

## Appendix A — Formulas in One Place 🧮

- Conv output size
- Conv parameter count
- Receptive field growth
- Softmax
- Cross-entropy
- Normalization

## Appendix B — Notation

- `N, C, H, W`
- Kernel, stride, padding symbols used throughout

---

## Appendix C — Map to the Notebook

| Part | Notebook section |
|---|---|
| 0 Framing | §0, §1 |
| 1 Tasks to pixels | §2, §3, §4, §5 |
| 2 Preparing image data | §4, §5 |
| 3 Why not FC | §6 |
| 4 Convolution | §7, §8 |
| 5 Rest of the network | §9, §10 |
| 6 Architectures | §16 |
| 7 Training in practice | §12, §14, §15 |
| 8 Looking inside | §11, §13.5 |
| 9 Transfer learning | §17, §18, §19 |
| 10 Evaluation | §13, §19 |
| 11 Beyond classification | §20.3 |
| 12 Wrap-up | §20, §21 |

Theory-only topics with no notebook counterpart — and so slide-or-whiteboard material: 1.4, 1.5, 2.5, 3.5, 4.6–4.9, 5.3, 5.7, 6.1–6.6, 6.9–6.10, 7.3–7.4, 7.8, 8.1, 8.4–8.6, 9.4–9.6, 10.2, 10.4, 12.2–12.3.

---

**Previous:** [Session 2 — Neural Networks with PyTorch](../02-neural-networks/) · **Next:** [Session 4 — OpenCV & Object Detection](../04-intro-to-opencv-and-object-detection/)
