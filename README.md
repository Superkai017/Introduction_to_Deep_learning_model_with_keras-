# 📘 Deep Learning with Keras — Lecture Notes & Self-Study Guide

> **Module Coverage:** Deep Learning Libraries · Regression with Keras · Classification with Keras
> **Prerequisites:** Basic Python, NumPy, and a conceptual understanding of neural networks (neurons, layers, weights, activation functions).
> **How to use these notes:** Read each section, run the code yourself, then attempt the Self-Study Review Checklist *without* looking back. Active recall beats re-reading every time. 💪

---

## Part 1 — Deep Learning Libraries: The Keras & TensorFlow Ecosystem

### 1.1 Why Do We Need Deep Learning Libraries?

In principle, you *could* build a neural network from scratch with NumPy: initialize weight matrices, write the forward pass, derive gradients by hand, and implement gradient descent. It's a fantastic learning exercise — and a terrible way to do real work. Deep learning libraries exist to handle three hard problems for you:

1. **Automatic differentiation (autodiff):** The library computes gradients of *any* loss with respect to *any* parameter automatically. No hand-derived calculus.
2. **Hardware acceleration:** The same code runs on CPU, GPU, or TPU without modification.
3. **Battle-tested building blocks:** Layers, optimizers, loss functions, and metrics that are numerically stable and heavily optimized.

### 1.2 The Landscape

| Library | Developed By | Key Idea |
|---|---|---|
| **TensorFlow** | Google | Production-grade computation engine; builds and executes dataflow graphs of tensors |
| **Keras** | François Chollet (now part of TensorFlow) | High-level, human-friendly API for building and training networks |
| **PyTorch** | Meta | Pythonic, dynamic computation graphs; dominant in research |

> [!info] The Relationship Between Keras and TensorFlow
> Think of **TensorFlow as the engine** and **Keras as the steering wheel and dashboard**. Since TensorFlow 2.x, Keras ships *inside* TensorFlow as `tf.keras` and is the officially recommended high-level API. When you write `model.fit(...)`, Keras orchestrates TensorFlow operations under the hood — tensor math, autodiff, GPU dispatch — so you can think in terms of *layers* and *models* instead of raw matrix operations.

### 1.3 The Keras Mental Model

Keras workflows follow a consistent **five-step recipe** you should internalize now, because it appears in *every* project in this course:

```
1. Prepare data      →  X (features), y (targets), train/validation split
2. Define model      →  Sequential([...layers...])
3. Compile model     →  model.compile(optimizer, loss, metrics)
4. Fit model         →  history = model.fit(X, y, epochs, validation_data)
5. Evaluate/Predict  →  model.evaluate(...) / model.predict(...)
```

### 1.4 The Sequential API

The **Sequential API** is the simplest way to define a model: a plain stack of layers where each layer has exactly one input and one output, feeding forward in order.

```python
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input

model = Sequential([
    Input(shape=(8,)),                    # 8 input features
    Dense(64, activation='relu'),         # hidden layer 1
    Dense(32, activation='relu'),         # hidden layer 2
    Dense(1)                              # output layer
])
```

Key vocabulary:

- **`Dense` layer:** A fully connected layer. Every neuron receives input from every neuron in the previous layer. Computes `output = activation(W·x + b)`.
- **`Input(shape=...)`:** Declares the number of features per sample. Note it's the *feature count*, not the sample count — Keras handles batching automatically.
- **`activation`:** The nonlinearity. `'relu'` (Rectified Linear Unit, `max(0, x)`) is the default workhorse for hidden layers. **Without activations, stacking layers collapses into a single linear transformation** — the network could never learn nonlinear patterns.

### 1.5 Compile, Fit, Evaluate — What Each Step Actually Does

**`model.compile(...)`** configures the *learning process* (nothing is trained yet):

- `optimizer` — the algorithm that updates weights using gradients. `'adam'` is an excellent default: it adapts the learning rate per-parameter.
- `loss` — the function training tries to **minimize**. This is the single most important choice you make, and it depends entirely on the *task type* (see Parts 2 and 3).
- `metrics` — human-readable scores tracked during training. **Metrics are for monitoring only; they do not influence weight updates.** Only the loss drives learning.

**`model.fit(...)`** runs the training loop:

- An **epoch** is one full pass over the training data.
- A **batch** is the subset of samples used for one gradient update (default `batch_size=32`).
- `validation_split=0.2` (or `validation_data=`) holds out data to monitor generalization. Watching validation loss is how you detect **overfitting**: training loss keeps falling while validation loss stalls or rises.
- `fit()` returns a **`History` object** whose `.history` dictionary stores the loss/metrics per epoch — this is what we plot later.

---

## Part 2 — Regression Models with Keras

### 2.1 What Is Regression?

**Regression predicts a continuous numeric value** — a house price, tomorrow's temperature, the compressive strength of concrete. The output can be any real number, which drives two design choices:

1. **Output layer:** `Dense(1)` with **no activation function** (i.e., linear). We must not squash the output into a fixed range.
2. **Loss function:** **Mean Squared Error (MSE)** — the average of squared differences between predictions and true values:

$$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

Squaring penalizes large errors heavily and makes the loss smooth and differentiable. A common companion *metric* is **Mean Absolute Error (MAE)**, which is in the same units as the target and easier to interpret ("on average, we're off by X").

> [!tip] Always scale your features for neural networks
> Features on wildly different scales (e.g., "age: 0–100" vs. "income: 0–1,000,000") make gradient descent unstable. Standardize inputs to mean 0, standard deviation 1 before training. This is not optional folklore — it materially affects convergence.

### 2.2 Complete Working Example — Regression

The script below generates a synthetic regression dataset (so it runs anywhere without downloads), builds a Sequential model, trains it, and plots the loss curves.

```python
"""
Regression with Keras — complete, runnable example.
Requires: tensorflow, scikit-learn, matplotlib, numpy
    pip install tensorflow scikit-learn matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input

# Reproducibility
np.random.seed(42)
keras.utils.set_random_seed(42)

# ----------------------------------------------------------------------
# STEP 1 — Prepare the data
# ----------------------------------------------------------------------
X, y = make_regression(
    n_samples=1000, n_features=8, noise=15.0, random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features: fit ONLY on training data to avoid data leakage
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ----------------------------------------------------------------------
# STEP 2 — Define the model (Sequential API)
# ----------------------------------------------------------------------
model = Sequential([
    Input(shape=(X_train.shape[1],)),   # 8 features
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(1)                            # linear output for regression
])

model.summary()   # prints architecture and parameter counts

# ----------------------------------------------------------------------
# STEP 3 — Compile: optimizer + loss + metrics
# ----------------------------------------------------------------------
model.compile(
    optimizer='adam',
    loss='mean_squared_error',          # MSE drives the training
    metrics=['mean_absolute_error']     # MAE is tracked for readability
)

# ----------------------------------------------------------------------
# STEP 4 — Fit (train) the model
# ----------------------------------------------------------------------
history = model.fit(
    X_train, y_train,
    validation_split=0.2,               # hold out 20% of training data
    epochs=100,
    batch_size=32,
    verbose=1
)

# ----------------------------------------------------------------------
# STEP 5 — Evaluate on unseen test data
# ----------------------------------------------------------------------
test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest MSE: {test_loss:.2f}")
print(f"Test MAE: {test_mae:.2f}")

# Make a few predictions
sample_preds = model.predict(X_test[:5], verbose=0).flatten()
for pred, actual in zip(sample_preds, y_test[:5]):
    print(f"Predicted: {pred:8.2f}   |   Actual: {actual:8.2f}")

# ----------------------------------------------------------------------
# VISUALIZATION — Training vs. Validation Loss Curves
# ----------------------------------------------------------------------
hist = history.history

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Loss (MSE)
axes[0].plot(hist['loss'], label='Training Loss (MSE)', linewidth=2)
axes[0].plot(hist['val_loss'], label='Validation Loss (MSE)',
             linewidth=2, linestyle='--')
axes[0].set_title('Regression: Loss over Epochs')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Mean Squared Error')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Metric (MAE)
axes[1].plot(hist['mean_absolute_error'],
             label='Training MAE', linewidth=2)
axes[1].plot(hist['val_mean_absolute_error'],
             label='Validation MAE', linewidth=2, linestyle='--')
axes[1].set_title('Regression: MAE over Epochs')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Mean Absolute Error')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('regression_training_curves.png', dpi=150)
plt.show()
```

### 2.3 How to Read the Loss Curves

- **Both curves falling together** → healthy learning. ✅
- **Training falls, validation flattens/rises** → **overfitting**. Remedies: more data, fewer parameters, `Dropout` layers, or **early stopping** (`keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)`).
- **Both curves stay high and flat** → **underfitting**. Remedies: bigger model, more epochs, better features, check that data is scaled.
- **Loss curve is very jagged** → learning rate may be too high, or batch size too small.

---

## Part 3 — Classification Models with Keras

### 3.1 What Is Classification?

**Classification predicts a discrete category** — spam vs. not spam, or which of ten digits an image shows. Instead of outputting a raw number, the network outputs **probabilities over classes**, and everything about the output layer and loss changes accordingly.

### 3.2 The Two Setups You Must Memorize

| | **Binary Classification** | **Multi-Class Classification** |
|---|---|---|
| Example task | Tumor: malignant vs. benign | Digit: 0–9 |
| Output layer | `Dense(1, activation='sigmoid')` | `Dense(K, activation='softmax')` (K = number of classes) |
| Output meaning | Probability of the *positive* class, in (0, 1) | Probability distribution over K classes (sums to 1) |
| Loss function | `binary_crossentropy` | `categorical_crossentropy` (one-hot labels) or `sparse_categorical_crossentropy` (integer labels) |
| Label format | 0 or 1 | One-hot vectors `[0,0,1,0]` **or** integers `2` |
| Decision rule | `prob > 0.5 → class 1` | `argmax` of the probability vector |

### 3.3 Understanding Cross-Entropy Loss

Cross-entropy measures **how surprised the model is by the true label**. If the true class is 1 and the model predicts probability $\hat{y}$ for class 1:

$$\text{Binary CE} = -\big[\,y\log(\hat{y}) + (1-y)\log(1-\hat{y})\,\big]$$

- Confident **and correct** (true=1, predicted 0.99) → loss ≈ 0.01. Tiny penalty. ✅
- Confident **and wrong** (true=1, predicted 0.01) → loss ≈ 4.6. Huge penalty. ❌

That asymmetry is the point: cross-entropy punishes *confident mistakes* brutally, which pushes the model toward well-calibrated probabilities. The multi-class version generalizes this by summing $-\log(\hat{y}_{\text{true class}})$ over samples.

> [!warning] The #1 quiz trap: `categorical` vs. `sparse_categorical` crossentropy
> Both compute the **same math**. The *only* difference is label format:
> - Labels are **one-hot encoded** (`[0, 0, 1]`) → use `categorical_crossentropy`
> - Labels are **plain integers** (`2`) → use `sparse_categorical_crossentropy`
>
> Mismatching them produces a shape error (or silently wrong training). This appears on quizzes constantly.

> [!note] Why softmax + why MSE is the wrong loss for classification
> **Softmax** exponentiates each output and normalizes, guaranteeing a valid probability distribution. Pairing softmax/sigmoid outputs with **cross-entropy** (not MSE) gives strong, well-behaved gradients even when the model is badly wrong — MSE's gradients shrink exactly when you need them most, causing painfully slow learning on classification tasks.

### 3.4 Complete Working Example — Multi-Class Classification

This script builds a 3-class classifier, trains it, and plots **both** loss and accuracy curves. (For binary classification, change the last layer to `Dense(1, activation='sigmoid')` and the loss to `'binary_crossentropy'` — everything else is identical.)

```python
"""
Multi-class classification with Keras — complete, runnable example.
Requires: tensorflow, scikit-learn, matplotlib, numpy
    pip install tensorflow scikit-learn matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.utils import to_categorical

np.random.seed(42)
keras.utils.set_random_seed(42)

# ----------------------------------------------------------------------
# STEP 1 — Prepare the data (3 classes, 10 features)
# ----------------------------------------------------------------------
NUM_CLASSES = 3

X, y = make_classification(
    n_samples=1500, n_features=10, n_informative=6,
    n_classes=NUM_CLASSES, random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# One-hot encode labels: 2 -> [0, 0, 1]
# (Required because we will use categorical_crossentropy)
y_train_oh = to_categorical(y_train, NUM_CLASSES)
y_test_oh = to_categorical(y_test, NUM_CLASSES)

# ----------------------------------------------------------------------
# STEP 2 — Define the model
# ----------------------------------------------------------------------
model = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(NUM_CLASSES, activation='softmax')   # probabilities over 3 classes
])

model.summary()

# ----------------------------------------------------------------------
# STEP 3 — Compile
# ----------------------------------------------------------------------
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',   # matches one-hot labels
    metrics=['accuracy']
)

# ----------------------------------------------------------------------
# STEP 4 — Fit
# ----------------------------------------------------------------------
history = model.fit(
    X_train, y_train_oh,
    validation_split=0.2,
    epochs=60,
    batch_size=32,
    verbose=1
)

# ----------------------------------------------------------------------
# STEP 5 — Evaluate and predict
# ----------------------------------------------------------------------
test_loss, test_acc = model.evaluate(X_test, y_test_oh, verbose=0)
print(f"\nTest Loss (CE): {test_loss:.4f}")
print(f"Test Accuracy:  {test_acc:.4f}")

# predict() returns probability vectors; argmax converts to class labels
probs = model.predict(X_test[:5], verbose=0)
pred_classes = np.argmax(probs, axis=1)
for p, pc, actual in zip(probs, pred_classes, y_test[:5]):
    print(f"Probs: {np.round(p, 3)}  →  Predicted: {pc} | Actual: {actual}")

# ----------------------------------------------------------------------
# VISUALIZATION — Loss AND Accuracy curves
# ----------------------------------------------------------------------
hist = history.history

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Cross-entropy loss
axes[0].plot(hist['loss'], label='Training Loss', linewidth=2)
axes[0].plot(hist['val_loss'], label='Validation Loss',
             linewidth=2, linestyle='--')
axes[0].set_title('Classification: Cross-Entropy Loss over Epochs')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Categorical Cross-Entropy')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Accuracy
axes[1].plot(hist['accuracy'], label='Training Accuracy', linewidth=2)
axes[1].plot(hist['val_accuracy'], label='Validation Accuracy',
             linewidth=2, linestyle='--')
axes[1].set_title('Classification: Accuracy over Epochs')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].set_ylim(0, 1.05)
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('classification_training_curves.png', dpi=150)
plt.show()
```

### 3.5 Side-by-Side: What Changed Between Regression and Classification?

Notice how *little* changed. The Sequential recipe is identical — only three things differ:

| Component | Regression | Multi-Class Classification |
|---|---|---|
| Output layer | `Dense(1)` — linear | `Dense(K, activation='softmax')` |
| Loss | `mean_squared_error` | `categorical_crossentropy` |
| Metric | `mean_absolute_error` | `accuracy` |

Internalize this table and you can adapt any Keras skeleton to any tabular task.

---

## Part 4 — 🧠 Self-Study Review Checklist

Answer these **from memory** before your quiz. If you hesitate on any item, revisit the section noted in parentheses.

### Ecosystem & API
- [ ] Explain the relationship between Keras and TensorFlow in one sentence. (§1.2)
- [ ] Name the five steps of the standard Keras workflow, in order. (§1.3)
- [ ] What constraint defines when the **Sequential API** is appropriate? (§1.4)
- [ ] What would happen to a deep network if every layer had no (or only linear) activation? (§1.4)

### Compilation
- [ ] What are the three key arguments to `model.compile()`, and what does each control? (§1.5)
- [ ] Which one actually drives weight updates during training: the **loss** or the **metrics**? (§1.5)
- [ ] What does the `'adam'` optimizer do that plain gradient descent doesn't? (§1.5)

### Regression
- [ ] What activation goes on the output layer of a regression model, and *why*? (§2.1)
- [ ] Write the MSE formula from memory. Why square the errors? (§2.1)
- [ ] Why is MAE often reported as a metric even when MSE is the loss? (§2.1)
- [ ] Why must features be standardized, and why is the scaler fit **only** on training data? (§2.1, code)

### Classification & Loss Functions
- [ ] Binary classification: output layer activation? Loss function? Number of output units? (§3.2)
- [ ] Multi-class (K classes): output layer activation? Loss function? Number of output units? (§3.2)
- [ ] `categorical_crossentropy` vs. `sparse_categorical_crossentropy` — what is the *only* difference? (§3.3)
- [ ] Why does cross-entropy penalize a confident wrong prediction so much more than an unsure one? (§3.3)
- [ ] Why is MSE a poor loss choice for classification? (§3.3)
- [ ] How do you convert a softmax probability vector into a predicted class label? (§3.4)

### Training Diagnostics
- [ ] What is the difference between an **epoch** and a **batch**? (§1.5)
- [ ] What object does `model.fit()` return, and how do you access per-epoch losses from it? (§1.5)
- [ ] Sketch (mentally) the loss curves for: healthy training, overfitting, underfitting. What's the remedy for each? (§2.3)
- [ ] Which Keras callback stops training when validation loss stops improving? (§2.3)

---

> **You've got this.** The Keras recipe — *prepare → define → compile → fit → evaluate* — is the backbone of everything else in this course, from CNNs to transformers. Master these fundamentals now and the advanced modules will feel like variations on a theme, not new mountains to climb. 🚀
