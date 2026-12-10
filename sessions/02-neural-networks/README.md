# Session 2 — Neural Networks with PyTorch

**Eagles AI Academy — Computer Vision Track**

Session 1 ended with linear models and the question *why do we need neural networks?* This session answers it. Students build, train, and evaluate their first neural-network classifier in PyTorch.

**Key message:** a neural network is a stack of linear layers with nonlinear activations, trained by the same loop as in Session 1: forward pass → loss → backward pass → update.

---

## Materials

| Type | File | Description |
|---|---|---|
| Slides | [`slides/eagles-session-02.pdf`](slides/eagles-session-02.pdf) | Lecture slides (PDF) |
| Slides | [`slides/Eagles_Session2_Neural_Networks.pptx`](slides/Eagles_Session2_Neural_Networks.pptx) | Editable source |
| Notebook | [`notebook/01_pytorch_tensors.ipynb`](notebook/01_pytorch_tensors.ipynb) | PyTorch tensor essentials |
| Notebook | [`notebook/02_pytorch_neural_networks_classification.ipynb`](notebook/02_pytorch_neural_networks_classification.ipynb) | Building and training a classifier |
| Exercise | [`exercises/02_nn_magic_gamma_exercises.ipynb`](exercises/02_nn_magic_gamma_exercises.ipynb) | Classify gamma vs hadron events |
| Data | [`exercises/magic_gamma_telescope.csv`](exercises/magic_gamma_telescope.csv) | MAGIC Gamma Telescope dataset |
| Reading | [`resources.md`](resources.md) | Videos, courses, and websites |

---

## Session Flow

### 1. PyTorch Tensors — `01_pytorch_tensors.ipynb`

- Creating tensors: scalars, vectors, matrices, and higher-rank tensors
- Random tensors and reproducibility (random seeds)
- Shapes, dtypes, and devices: the three most common sources of errors
- Matrix multiplication and why shape errors happen
- How matrix multiplication sits inside a neural-network layer
- Aggregation: min, max, mean, sum, argmax
- Changing datatypes
- Reshaping, stacking, squeezing, and unsqueezing
- Indexing and selecting data
- Converting between NumPy and PyTorch
- Running tensors on the GPU

### 2. From Perceptron to Neural Network

- The perceptron: weighted sum + bias
- Why a stack of linear layers is still linear
- Activation functions: ReLU, sigmoid, tanh, softmax
- Multilayer networks and decision boundaries
- Forward propagation and backpropagation (intuition)

### 3. Neural-Network Classification — `02_pytorch_neural_networks_classification.ipynb`

- Classification network architecture: input, hidden, and output layers
- Making a toy classification dataset
- Input/output shapes, converting to tensors, train/test split
- Building a model with `nn.Module` and `nn.Sequential`
- Choosing a loss function (BCE / cross-entropy) and an optimizer
- The PyTorch training and evaluation loop
- Logits → probabilities → labels
- Visualizing decision boundaries
- Improving a model: more layers, more units, nonlinearity, learning rate, epochs

### 4. Exercise — MAGIC Gamma Telescope

Students apply the full workflow to a real tabular dataset: load and explore the CSV, preprocess and split, build an MLP, train it, evaluate it, and run small experiments.

---

## Learning Outcomes

By the end of the session, students can:

- Create and manipulate PyTorch tensors and debug shape, dtype, and device errors
- Explain why nonlinear activations are needed
- Build a classifier with `nn.Module`
- Write a training loop from scratch and evaluate the model
- Diagnose underfitting and overfitting from loss curves

---

**Previous:** [Session 1 — Machine Learning Foundations](../01-intro-to-machine-learning/) · **Next:** [Session 3 — Intro to Computer Vision & CNNs](../03-intro-to-computer-vision-and-cnns/)
