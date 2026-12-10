# Session 1 — Machine Learning Foundations

An introductory session on how machines learn from data: what ML is, how a model is trained and evaluated, why models fail, and a first hands-on model (linear regression) built by hand and then with PyTorch.

**Key message:** training a model and reducing its loss does **not** automatically mean you have built a good model.

**Teaching idea:** use a **single running example** (house-price prediction or fraud detection) to show multiple problems — missing values, outliers, scaling, leakage, overfitting — so the session feels connected rather than like a list of unrelated issues.

---

## Materials

| Type | File | Description |
|---|---|---|
| Slides | [`slides/ML_Foundations_Session1.pdf`](slides/ML_Foundations_Session1.pdf) | Lecture slides (PDF) |
| Slides | [`slides/Session1_ML_Foundations.pptx`](slides/Session1_ML_Foundations.pptx) | Editable source |
| Notebook | [`notebook/01_numpy_pandas_basics.ipynb`](notebook/01_numpy_pandas_basics.ipynb) | NumPy and pandas warm-up |
| Notebook | [`notebook/02_ml_baseline_pipeline.ipynb`](notebook/02_ml_baseline_pipeline.ipynb) | End-to-end baseline ML pipeline |
| Notebook | [`notebook/03_gradient_descent.ipynb`](notebook/03_gradient_descent.ipynb) | Gradient descent step by step |
| Notebook | [`notebook/04_overfitting_underfitting.ipynb`](notebook/04_overfitting_underfitting.ipynb) | Bias, variance, and learning curves |
| Notebook | [`notebook/05_why_neural_networks.ipynb`](notebook/05_why_neural_networks.ipynb) | Where linear models stop, and a bridge to Session 2 |
| Extra | [`notebook/extra_resources/`](notebook/extra_resources/) | Python/NumPy/Matplotlib refresher, data preprocessing |
| Exercise | [`exercises/ML_Session1_Assignment.ipynb`](exercises/ML_Session1_Assignment.ipynb) | Customer-churn assignment |
| Data | [`exercises/customer_churn.csv`](exercises/customer_churn.csv) | Dataset for the assignment |
| Reading | [`resources.md`](resources.md) | Videos, courses, and websites |

---

## Session Flow

1. [From Data to Learning](#1-from-data-to-learning)
2. [Types of ML](#2-types-of-ml)
3. [Regression vs Classification](#3-regression-vs-classification)
4. [What Goes Into a Model](#4-what-goes-into-a-model)
5. [The Complete ML Pipeline](#5-the-complete-ml-pipeline)
6. [Train / Validation / Test](#6-train--validation--test)
7. [Why Machine Learning Models Fail](#7-why-machine-learning-models-fail)
8. [Linear Regression — Our First Model](#8-linear-regression--our-first-model)
9. [Loss Function](#9-loss-function)
10. [Gradient Descent](#10-gradient-descent)
11. [Frameworks and PyTorch](#11-frameworks-and-pytorch)
12. [PyTorch Tensors](#12-pytorch-tensors)
13. [Priorities and Timing](#13-priorities-and-timing)
14. [Resources](#14-resources)

---

## 1. From Data to Learning

### AI, ML and Deep Learning

The fields are nested: **Data Science ⊃ Artificial Intelligence ⊃ Machine Learning ⊃ Deep Learning**.

- **Artificial intelligence:** the set of all tasks in which a computer can make decisions.
- **Machine learning:** a part of AI — the set of all tasks in which a computer can make decisions **based on data**.
- **ML systems learn** how to combine input to produce useful predictions on **never-seen-before data**.
- **Model:** a set of rules that represent our data and can be used to make predictions.

### ML terminology

> ML optimizes **predictive performance**, while statistics emphasize **interpretability and parsimony/simplicity**.

| ML / Statistics Jargon | Definition |
|---|---|
| Feature / Input variable / "x" | Input data to help make predictions |
| Label / Target / Output variable / "y" | The results to predict |
| Feature engineering / Transformation | Reshaping raw input data to give more insights |
| Dimensionality | Number of features |
| Model weights / Parameters | A set of numbers embedded in a model to make predictions |
| Model training | Applying optimization techniques to find the "best" set of model weights |

### The ML lifecycle

Data sourcing & analysis → data labelling → data versioning → **model building** (architecture ⇄ training ⇄ evaluation) → model versioning → model development → monitoring.

### ML applications

Recommendation, classification, regression, clustering, anomaly detection.

### How models learn

Plant the core loop early — it comes back throughout the session:

```
Data → Prediction → Error → Update → Repeat
```

---

## 2. Types of ML

**Supervised** — learn from labelled examples
- House price prediction
- Spam classification
- Disease prediction

**Unsupervised** — find structure without labels
- Customer clustering
- Anomaly detection

---

## 3. Regression vs Classification

**Regression** — the model outputs a number.

```
Input → Model → Number
```

- Temperature → tomorrow's temperature
- House features → price
- Age → salary

**Classification** — the model outputs a class.

```
Input → Model → Class
```

- Email → spam / not spam
- Image → cat / dog
- Patient → disease / no disease

**Transition:** *"What exactly goes into a model?"*

---

## 4. What Goes Into a Model

### Inputs, targets and predictions

```
        MODEL
X ────────────────→ ŷ
                    ↓
                 compare
                    ↑
                    y
```

- **X** = features / input
- **y** = target / ground truth
- **ŷ** = prediction

```
X = [house size, bedrooms, location]
y = $300,000
ŷ = $280,000
```

### Evaluation metrics (keep it simple)

Classification metrics aren't the main focus yet, so don't explain them all deeply.

| Task | Metrics |
|---|---|
| Regression | MAE, MSE, RMSE |
| Classification | Accuracy, Precision, Recall, F1 |

---

## 5. The Complete ML Pipeline

This is the **backbone of the session**. Show it once, then tell students:

> **"We're going to unpack every box in this diagram."**

```
DATA
  ↓
Train / Val / Test
  ↓
MODEL
  ↓
Prediction
  ↓
LOSS
  ↓
Parameter Updates
  ↓
Validation
  ↓
Final Testing
```

---

## 6. Train / Validation / Test

### Why split the data?

```
             Dataset
                │
       ┌────────┼────────┐
       ↓        ↓        ↓
     Train  Validation  Test
      70%      15%      15%
```

| Split | Purpose |
|---|---|
| **Train** | Learn parameters |
| **Validation** | Make decisions / tune the model |
| **Test** | Final evaluation |

### Data leakage

This deserves its own focus. Example: predicting whether a patient has a disease. If information from the test set is used while training or tuning the model:

```
Test information → Model decisions → Test
```

The evaluation is **no longer truly unseen**. The correct flow:

```
Train      → learn
Validation → tune
Test       → final evaluation
```

---

## 7. Why Machine Learning Models Fail

Students shouldn't leave thinking that a trained model with low loss is automatically a good model. Rather than one long block, **distribute these topics through the pipeline**:

| Stage | Guiding question | Topics |
|---|---|---|
| **A. Before training** | Do we understand the data? | Insufficient data, missing values, noise and outliers, imbalanced datasets, biased data |
| **B. During training** | Is the model learning properly? | Underfitting vs overfitting, model complexity, learning curves |
| **C. Evaluating** | Can we trust the results? | Train/val/test splitting, data leakage, generalization, choosing suitable metrics |

### A. Data-related problems

Introduce these before or during the train/validation/test discussion.

**Insufficient data**
- The model doesn't have enough examples to learn the underlying patterns.
- It may memorize the few available examples.
- It may not generalize to new data.
- *Example:* training an image classifier to recognize cats using only 10 cat images.

**Imbalanced datasets**
- One class has significantly more examples than another.
- *Example:* 990 normal transactions vs 10 fraudulent ones. A model that predicts **every transaction as normal gets 99% accuracy but detects zero fraud!**
- Great opportunity to introduce accuracy, precision, recall, F1-score and the confusion matrix — and to show why accuracy alone can be misleading.

**Missing data**

| Age | Salary | Purchased |
|---|---|---|
| 22 | 5000 | Yes |
| 25 | Missing | No |
| Missing | 8000 | Yes |

Possible approaches:
- Remove rows or columns (when appropriate).
- Fill missing values (imputation).
- Investigate *why* data is missing.

**Noisy data and outliers**
- **Noise:** errors or irrelevant variations in the data.
- **Outliers:** observations significantly different from the others.
- *Example:* a house with an unusually high price compared with houses of similar size.
- Discuss how outliers affect **linear regression and MSE**.

**Biased or unrepresentative data**
- The training dataset doesn't represent the population the model will be used on.
- *Example:* training a face recognition system on images from only one demographic group — the model may perform differently on groups not adequately represented.

### B. Model-related problems

**Underfitting vs overfitting**

| | Underfitting | Good fit | Overfitting |
|---|---|---|---|
| **Model** | Too simple to capture the pattern | Learns useful patterns | Learns noise and specific details |
| **Training performance** | Poor | Good | Excellent |
| **Unseen-data performance** | Poor | Good generalization | Poor |

Explain the relationship between **model complexity and generalization**, and use learning curves (training vs validation loss over epochs) to show it.

**Data leakage (especially important!)**

Data leakage happens when information that would not legitimately be available during training or prediction accidentally influences the model.

- *Example:* normalizing the **entire** dataset *before* splitting it into train and test sets — test-set information has now influenced preprocessing.
- *Another example:* using a feature that directly reveals the target.

Correct approach:

```
Split data
    ↓
Fit preprocessing on training data
    ↓
Transform training data
    ↓
Transform validation/test using training parameters
```

**Poor generalization**

The model performs well on the training data but not on genuinely new data. This is the broader problem that overfitting, data leakage and unrepresentative data all contribute to.

### Other concepts to mention briefly

| Concept | What students should understand |
|---|---|
| Feature scaling | Features may have very different ranges |
| Feature selection | Not every feature is useful |
| Correlation vs causation | Correlation doesn't prove causation |
| Concept drift | Real-world data patterns can change over time |
| Class imbalance | Accuracy can be misleading |
| Reproducibility | Random seeds and consistent experiments matter |

---

## 8. Linear Regression — Our First Model

> This should be the **largest part** of the session.

```
x → [ MODEL ] → ŷ
```

$$\hat{y} = wx + b$$

- **w** = weight
- **b** = bias
- **ŷ** = prediction

### What does the model do?

Example: **hours studied → exam score**. For `x = 5 hours`, the model outputs `72`.

### Predictions aren't perfect

```
Actual    = 80
Predicted = 72
Error     = 8
```

Ask: **"How can we summarize the error for the entire dataset?"**

---

## 9. Loss Function

Introduce **MSE (Mean Squared Error):**

$$MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

Explain visually:

```
Actual
  ●
  │
  │ error
  │
  ● Prediction
```

**The goal: minimize the loss.**

> Emphasize this sentence — it leads directly into gradient descent.

---

## 10. Gradient Descent

### How does the model improve?

```
High loss
   ●
    \
     \
      ●
       \
        ●
     Low loss
```

*"We want to find parameters that give us a lower loss."*

### Intuition

```
Current parameters
        ↓
Calculate gradient
        ↓
Move parameters
        ↓
Calculate new loss
        ↓
Repeat
```

### Learning rate

- Small learning rate → slow learning
- Large learning rate → may overshoot

Don't spend too much time on the derivative mathematics.

---

## 11. Frameworks and PyTorch

Keep this **very short**. Students need to understand *why* PyTorch appears, not learn the whole ecosystem. Place it **right before the first PyTorch code**, after the conceptual explanation of learning.

### Suggested flow

1. **How does ML learn?** Data → prediction → error → update → repeat.
2. **Let's do it ourselves:** simple linear regression, calculate loss, gradient descent manually.
3. **But doing this manually gets complicated...** A real neural network must handle:
   - Thousands / millions of parameters
   - Gradients
   - Matrix / tensor operations
   - Backpropagation
   - GPU computation
   - Training loops

### What is a framework?

> A machine-learning framework is a collection of tools that helps us build, train, and evaluate ML/deep-learning models without implementing everything from scratch.

```
Python
 │
 ├── NumPy        → numerical computation
 ├── pandas       → data manipulation
 ├── scikit-learn → traditional ML
 └── PyTorch      → deep learning
```

### Why PyTorch?

Don't say "PyTorch is the best." Instead:

> PyTorch gives us the tools needed to build and train neural networks efficiently.

```
PyTorch
 │
 ├── Tensors
 ├── Automatic differentiation  →  gradients
 ├── Neural network modules
 ├── Optimizers
 └── GPU acceleration
```

### Connect it to what they just did

Students manually wrote:

```python
loss.backward()
with torch.no_grad():
    w -= learning_rate * w.grad
```

Then say:

> "We just saw what a learning algorithm needs to do. PyTorch provides the tools to perform these operations efficiently, especially when our model becomes much more complicated."

And start coding:

```python
import torch
import torch.nn as nn
```

### Other tools

Don't teach TensorFlow, Keras, JAX, etc. in this session — a single small table is enough:

| Tool | Main use |
|---|---|
| NumPy | Numerical computing |
| pandas | Data manipulation |
| scikit-learn | Traditional ML |
| PyTorch | Deep learning |
| TensorFlow / Keras | Deep learning (mention only) |

---

## 12. PyTorch Tensors

### What is a tensor?

Build from familiar concepts: **Scalar → Vector → Matrix → Tensor** (the building block of deep learning).

```python
x = torch.tensor([[1, 2],
                  [3, 4]])
# shape = (2, 2)
```

### A few tensor operations

Show only a few — don't overload with 20 functions.

```python
x.shape
x.dtype
x + 2
x * 2
x @ y
```

### CPU vs GPU

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
x = x.to(device)
```

- **CPU** = general-purpose processor
- **GPU** = highly parallel computation

That's enough for this session.

---

## 13. Priorities and Timing

Since Session 1 already covers linear regression, logistic regression, gradient descent and PyTorch:

**Core topics**
- Train / validation / test split
- Data leakage
- Underfitting vs overfitting
- Learning curves
- Imbalanced datasets
- Missing values and preprocessing
- Generalization

**Brief introduction**
- Noisy data and outliers
- Data bias
- Feature scaling
- Concept drift

**Time budget:** roughly **15–20 minutes** on "Why Models Fail", using visual examples and short questions rather than detailed math.

---

---

**Next:** [Session 2 — Neural Networks with PyTorch](../02-neural-networks/)
