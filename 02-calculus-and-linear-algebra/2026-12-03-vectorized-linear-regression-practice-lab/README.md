# Vectorized Linear Regression Practice Lab: NumPy, Matrix Proofs, Normal Equation, Validation Splits, and Feature Scaling

[Back to Module 02](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-03 · **Module:** 02 — Mathematics for Machine Learning (Calculus & Linear Algebra)  
**Format:** Textbook-grade study guide, SIMD vectorization benchmarks, formal entry-wise matrix proofs, vectorized SGD/Mini-Batch/Batch gradient descent on `advertising.csv`, closed-form Normal Equation derivation, data-splitting & cross-validation strategies, feature scaling taxonomy, and three executable Jupyter notebooks

---

## Overview

In the preceding Level 1 and Level 2 vectorization sessions, we expressed linear regression predictions and gradients in matrix-vector notation. Turning those equations into fast, reliable machine learning software requires uniting five practical pillars:

1. **Hardware-Level Vectorization with NumPy:** Understanding why replacing scalar Python loops (SISD) with contiguous NumPy array operations (SIMD, e.g., AVX vector instructions) yields orders-of-magnitude speedups across dot products and feature pipelines.
2. **Matrix Algebra & Vector Calculus Fluency:** Proving foundational matrix identities entry by entry ($AB \neq BA$, $(AB)C = A(BC)$, $(rA)^T = rA^T$, $(A+B)^T = A^T + B^T$, $(AB)^T = B^T A^T$) and applying vector derivative rules ($\nabla_{\mathbf{x}}(\mathbf{x}^T \mathbf{B}\mathbf{x}) = 2\mathbf{B}\mathbf{x}$ for symmetric $\mathbf{B}$).
3. **Vectorized Optimization Regimes:** Implementing and contrasting 1-sample Stochastic Gradient Descent (SGD), $m$-sample Mini-Batch Gradient Descent, and $N$-sample Full-Batch Gradient Descent on `advertising.csv`, both with and without feature normalization.
4. **Closed-Form Normal Equation & Linear Model Limits:** Deriving the analytical least-squares solution $\boldsymbol{\theta} = (X^T X)^{-1} X^T \mathbf{y}$, evaluating its $O(n^3)$ inversion trade-off against iterative Gradient Descent, and diagnosing why linear regression breaks down on classification problems with outliers.
5. **Generalization Splits & Feature Scaling:** Avoiding train-set memorization (`Train = Test`) through Train/Test, Train/Validation/Test, and $K$-Fold Cross-Validation protocols, and conditioning optimization geometry via Maximum Absolute Scaling, Min-Max Scaling, Mean Normalization, and Z-Score Standardization.

This study guide synthesizes the entire 69-slide exercise deck into rigorous derivations, shape-checked implementations, and three self-contained Jupyter notebooks.

---

## Learning outcomes

By the end of this session, you should be able to:

- Explain how SIMD vectorization eliminates Python interpreter loop overhead and benchmark `np.dot` against pure-Python generator dot products across $10^4$ to $10^8$ elements.
- Construct 1D NumPy sequences with `np.arange(start, stop, step)` and distinguish half-open interval bounds $[0, 10)$.
- Write entry-by-entry proofs for matrix addition commutativity, multiplication associativity, multiplication non-commutativity, scalar-transpose linearity, sum-transpose linearity, and the product-transpose reversal identity $(AB)^T = B^T A^T$.
- Implement vectorized `stochastic_gradient_descent`, `mini_batch_gradient_descent`, and `batch_gradient_descent` on `advertising.csv` with exact tensor-shape verification at every step.
- Derive the Normal Equation $\boldsymbol{\theta} = (X^T X)^{-1} X^T \mathbf{y}$ from $J(\boldsymbol{\theta}) = (X\boldsymbol{\theta} - \mathbf{y})^T (X\boldsymbol{\theta} - \mathbf{y})$ using matrix calculus, and state when Gradient Descent is preferred over matrix inversion.
- Design leak-free evaluation pipelines using Train/Test splits, Train/Validation/Test splits, and $K$-Fold Cross-Validation.
- Implement and compare **Maximum Absolute Scaling** (per-column vs. global max), **Min-Max Scaling**, **Mean Normalization**, and **Z-Score Standardization**, explaining how each reshapes feature ranges and loss contours.

---

## Session Map

| Notebook | Focus | Key Topics & Implementations |
| :--- | :--- | :--- |
| [01 · Vectorization Benchmarks & Matrix Proofs](notebooks/01_vectorization_benchmarks_and_matrix_properties.ipynb) | Hardware speedups, Exercise 1, and Exercise 2 | `customized_dot` vs. `np.dot` benchmarks, loop/comprehension/`map`/NumPy timing bars, `np.arange` quiz, numerical & symbolic verification of the 6 matrix identities and vector derivatives |
| [02 · Vectorized GD Variants on Advertising](notebooks/02_vectorized_gd_variants_on_advertising.ipynb) | Exercise 3 on `advertising.csv` | `mean_normalization`, vectorized 1-sample SGD (`lr=1e-5`), Mini-Batch GD (`batch_size=20, lr=0.01`), Full-Batch GD (`lr=0.01`), shape assertions, unnormalized vs. normalized convergence comparison |
| [03 · Normal Equation, Splits & Feature Scaling](notebooks/03_normal_equation_splits_and_feature_scaling.ipynb) | Exercise 4, evaluation splits, and scaling lab | Multi-variable house-price Normal Equation $\boldsymbol{\theta} = (X^T X)^{-1} X^T \mathbf{y}$, GD vs. Normal Equation benchmark on `advertising.csv`, classification failure under outliers, Train/Val/Test & 5-Fold CV from scratch, Max-Abs / Min-Max / Mean / Z-Score scaling comparisons |

---

## 1. Vectorization in Machine Learning & NumPy Benchmarks

### 1.1 Scalar (SISD) vs. Vectorized (SIMD) Execution

**Vectorization** converts raw inputs (numbers, text tokens, images) into contiguous numerical arrays (vectors and matrices) so algorithms execute single operations across multiple data elements simultaneously:

- **Scalar mode (SISD — Single Instruction, Single Data):** A Python `for` loop processes one pair $(a_i, b_i)$ per instruction cycle, incurring dynamic type checking, bytecode dispatch, and object-boxing overhead on every iteration.
- **Vectorized mode (SIMD — Single Instruction, Multiple Data):** NumPy delegates contiguous C-typed buffers to vectorized CPU instructions (such as AVX `VADDPS` operating on 8 single-precision floats per instruction) and BLAS routines, removing Python loop overhead entirely.

In applied machine learning (e.g., NLP pipelines), vectorization bridges raw data and linear algebra:

```mermaid
flowchart LR
    A["Text Corpus"] --> B["Tokenization"]
    B --> C["Entity & Keyphrase Extraction"]
    C --> D["Vectorization (BoW / One-Hot / Embeddings)"]
    D --> E["Linear & Softmax Modeling"]
```

For example, a Bag-of-Words representation maps a movie review into a word-frequency count vector, while a neural language model maps a 10,000-dimensional one-hot target vector through a 300-neuron linear hidden layer to a 10,000-way Softmax probability distribution.

### 1.2 Dot Product Benchmark (`customized_dot` vs. `np.dot`)

Comparing a pure-Python generator dot product against `np.dot`:

```python
import time
import numpy as np


def customized_dot(x: np.ndarray, y: np.ndarray) -> float:
    return sum(i * j for i, j in zip(x, y, strict=True))
```

Observed CPU execution timings from the lecture benchmarks:

| Array Length ($N$) | Non-Vectorized (`customized_dot`) | Vectorized (`np.dot`) | Approximate Speedup |
| :---: | :---: | :---: | :---: |
| $10{,}000$ | $5.66\text{--}5.75\text{ ms}$ | $0.17\text{ ms}$ | $\sim 33\times$ |
| $100{,}000{,}000$ | $27.54\text{ s}$ | $0.13\text{ s}$ | $\sim 212\times$ |

Across general Python iteration idioms on array transformations, execution latency follows a consistent hierarchy: **Plain `for`-loop** ($\sim 2000\;\mu\text{s}$) $>$ **List comprehension** ($\sim 800\;\mu\text{s}$) $>$ **`map` function** ($\sim 700\;\mu\text{s}$) $>$ **NumPy vectorization** ($\sim 500\;\mu\text{s}$).

---

## 2. Exercise 1: Creating 1D NumPy Sequences

**Problem:** Which statement creates a 1D NumPy array containing integers from `0` to `9` inclusive?

| Option | Code | Resulting Array | Correct? |
| :---: | :--- | :--- | :---: |
| **a** | `arr = np.arange(0, 10, 1)` | `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]` | **Yes** |
| **b** | `arr = np.arange(1, 10, 1)` | `[1, 2, 3, 4, 5, 6, 7, 8, 9]` | No (starts at `1`) |
| **c** | `arr = np.arange(0, 9, 1)` | `[0, 1, 2, 3, 4, 5, 6, 7, 8]` | No (excludes `9`) |
| **d** | `arr = np.arange(1, 11, 1)` | `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]` | No (starts at `1`, ends at `10`) |

**Key rule:** `np.arange(start, stop, step)` generates values on the **half-open interval** $[\text{start}, \text{stop})$, so `stop` must be `10` to include `9`.

---

## 3. Exercise 2: Formal Entry-Wise Proofs of Matrix Properties

To prove matrix identities rigorously, represent each matrix by its $(i, j)$ entry, e.g., $A = [a_{ij}] \in \mathbb{R}^{m \times n}$ and $(A^T)_{ij} = a_{ji}$.

### 3.1 Warm-Up: Commutativity of Matrix Addition ($A + B = B + A$)

For $A, B \in \mathbb{R}^{m \times n}$, addition is defined element-wise:

$$(A + B)_{ij} = a_{ij} + b_{ij} = b_{ij} + a_{ij} = (B + A)_{ij}$$

Because real-number addition is commutative for every entry $(i, j)$, $A + B = B + A$.

### 3.2 Non-Commutativity of Matrix Multiplication ($AB \neq BA$)

Let $A, B \in \mathbb{R}^{m \times m}$ be square matrices:

$$(AB)_{ij} = \sum_{k=1}^{m} a_{ik} b_{kj}, \qquad (BA)_{ij} = \sum_{k=1}^{m} b_{ik} a_{kj}$$

For example, for $i = 1, j = 1$:
- $(AB)_{11} = a_{11}b_{11} + a_{12}b_{21} + \dots + a_{1m}b_{m1}$
- $(BA)_{11} = b_{11}a_{11} + b_{12}a_{21} + \dots + b_{1m}a_{m1}$

Because $a_{12}b_{21} \neq b_{12}a_{21}$ in general, $AB \neq BA$. (Non-square matrices can even have $AB$ defined while $BA$ is undefined or differently sized.)

### 3.3 Associativity of Matrix Multiplication ($(AB)C = A(BC)$)

Let $A \in \mathbb{R}^{m \times n}$, $B \in \mathbb{R}^{n \times k}$, and $C \in \mathbb{R}^{k \times v}$. Expanding the $(i, j)$ entry of $(AB)C$ ($1 \le i \le m$, $1 \le j \le v$):

$$\bigl((AB)C\bigr)_{ij} = \sum_{p=1}^{k} (AB)_{ip} c_{pj} = \sum_{p=1}^{k} \left(\sum_{q=1}^{n} a_{iq} b_{qp}\right) c_{pj} = \sum_{q=1}^{n} a_{iq} \left(\sum_{p=1}^{k} b_{qp} c_{pj}\right) = \sum_{q=1}^{n} a_{iq} (BC)_{qj} = \bigl(A(BC)\bigr)_{ij}$$

Reordering the finite double sum establishes $(AB)C = A(BC)$.

### 3.4 Scalar Multiplication and Transpose ($(rA)^T = rA^T$)

For scalar $r \in \mathbb{R}$ and $A \in \mathbb{R}^{m \times n}$, $(rA)^T \in \mathbb{R}^{n \times m}$ has $(j, i)$ entry:

$$\bigl((rA)^T\bigr)_{ji} = (rA)_{ij} = r \cdot a_{ij} = r \cdot (A^T)_{ji} = (rA^T)_{ji}$$

Thus $(rA)^T = rA^T$.

### 3.5 Transpose of a Sum ($(A + B)^T = A^T + B^T$)

For $A, B \in \mathbb{R}^{m \times n}$:

$$\bigl((A + B)^T\bigr)_{ji} = (A + B)_{ij} = a_{ij} + b_{ij} = (A^T)_{ji} + (B^T)_{ji} = (A^T + B^T)_{ji}$$

Hence $(A + B)^T = A^T + B^T$.

### 3.6 Transpose of a Product ($(AB)^T = B^T A^T$)

Let $A \in \mathbb{R}^{m \times n}$ and $B \in \mathbb{R}^{n \times k}$, so $AB \in \mathbb{R}^{m \times k}$ and $(AB)^T \in \mathbb{R}^{k \times m}$. Examining the $(j, i)$ entry ($1 \le j \le k$, $1 \le i \le m$):

$$\bigl((AB)^T\bigr)_{ji} = (AB)_{ij} = \sum_{p=1}^{n} a_{ip} b_{pj} = \sum_{p=1}^{n} (B^T)_{jp} (A^T)_{pi} = (B^T A^T)_{ji}$$

Notice how $(B^T) \in \mathbb{R}^{k \times n}$ and $(A^T) \in \mathbb{R}^{n \times m}$ multiply cleanly to yield $\mathbb{R}^{k \times m}$, proving $(AB)^T = B^T A^T$.

### 3.7 Matrix Algebra & Vector Calculus Reference Table

| Matrix Rule | Scalar Derivative | Vector Derivative ($\mathbf{x} \in \mathbb{R}^n$) |
| :--- | :--- | :--- |
| $(AB)^T = B^T A^T$ | $\frac{d}{dx}(bx) = b$ | $\nabla_{\mathbf{x}}(\mathbf{x}^T B) = B$ |
| $(\mathbf{a}^T B \mathbf{c})^T = \mathbf{c}^T B^T \mathbf{a}$ | $\frac{d}{dx}(bx) = b$ | $\nabla_{\mathbf{x}}(\mathbf{x}^T \mathbf{b}) = \mathbf{b}$ |
| $\mathbf{a}^T \mathbf{b} = \mathbf{b}^T \mathbf{a}$ | $\frac{d}{dx}(x^2) = 2x$ | $\nabla_{\mathbf{x}}(\mathbf{x}^T \mathbf{x}) = 2\mathbf{x}$ |
| $(A + B)C = AC + BC$ | $\frac{d}{dx}(bx^2) = 2bx$ | $\nabla_{\mathbf{x}}(\mathbf{x}^T B \mathbf{x}) = 2B\mathbf{x}$ (for symmetric $B$) |
| $(\mathbf{a} + \mathbf{b})^T C = \mathbf{a}^T C + \mathbf{b}^T C$ | $AB \neq BA$ | — |

---

## 4. Exercise 3: Vectorized Linear Regression on `advertising.csv`

### 4.1 Dataset & Mean Normalization Preprocessing

The dataset (`advertising.csv`) contains $N = 200$ samples with 3 input channels (`TV`, `Radio`, `Newspaper`) and target `Sales`:

$$\hat{y} = w_1 x_1 + w_2 x_2 + w_3 x_3 + b = \mathbf{x}^T \boldsymbol{\theta}, \qquad \mathbf{x} = \begin{bmatrix} 1 \\ x_1 \\ x_2 \\ x_3 \end{bmatrix} \in \mathbb{R}^{4 \times 1}, \quad \boldsymbol{\theta} = \begin{bmatrix} b \\ w_1 \\ w_2 \\ w_3 \end{bmatrix} \in \mathbb{R}^{4 \times 1}$$

The exercise preprocessing helper applies global mean normalization across the feature matrix $X \in \mathbb{R}^{200 \times 3}$ and prepends a leading bias column of ones to form $X_b \in \mathbb{R}^{200 \times 4}$:

```python
data = np.genfromtxt("advertising.csv", delimiter=",", skip_header=1)
N = data.shape[0]
X = data[:, :3]
y = data[:, 3:]  # shape: (200, 1)


def mean_normalization(X: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    n = len(X)
    maxi = np.max(X)
    mini = np.min(X)
    avg = np.mean(X)
    X_norm = (X - avg) / (maxi - mini)
    X_b = np.c_[np.ones((n, 1)), X_norm]
    return X_b, maxi, mini, avg
```

> **Note on global vs. column-wise normalization:** Computing `maxi`, `mini`, and `avg` globally shrinks all values together, whereas column-wise statistics (`axis=0`) rescale each channel (`TV`, `Radio`, `Newspaper`) independently onto comparable spans. In Notebook 02, we benchmark both and compare against unnormalized inputs.

### 4.2 Vectorized Optimization Algorithms & Shape Traces

All three gradient descent variants share the deterministic benchmark initialization $\boldsymbol{\theta}_0 = [1.16270837,\; -0.81960489,\; 1.39501033,\; 0.29763545]^T$:

```mermaid
flowchart TD
    A["Input X_b (N, 4), y (N, 1), theta (4, 1)"] --> B{"Select Regime"}
    B -->|"1-sample SGD"| C["Slice x_i (1, 4), y_i (1, 1)"]
    B -->|"m-sample Mini-Batch"| D["Slice x_b (m, 4), y_b (m, 1)"]
    B -->|"N-sample Full-Batch"| E["Use X_b (N, 4), y (N, 1)"]
    C --> F["o = x.dot(theta), l = (o - y)^2"]
    D --> F
    E --> F
    F --> G["g_l = 2*(o - y)/batch_size, grad = x.T.dot(g_l)"]
    G --> H["theta <- theta - eta * grad"]
```

| Variant | Slice Shapes | Forward Pass $\hat{\mathbf{y}}$ | Loss $l$ | Gradient $\nabla_{\boldsymbol{\theta}} L$ | Default Hyperparameters |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Stochastic GD** | $\mathbf{x}_i \in \mathbb{R}^{1 \times 4}$, $y_i \in \mathbb{R}^{1 \times 1}$ | `oi = xi.dot(thetas)` `(1, 1)` | `li = (oi - yi) ** 2` | `g_li = 2 * (oi - yi)` <br> `gradients = xi.T.dot(g_li)` `(4, 1)` | `n_epochs=50`, `lr=1e-5` (or `0.01` normalized) |
| **2. Mini-Batch GD** | $X_m \in \mathbb{R}^{m \times 4}$, $\mathbf{y}_m \in \mathbb{R}^{m \times 1}$ | `oi = xi.dot(thetas)` `(m, 1)` | `li = (oi - yi) ** 2` | `g_li = 2 * (oi - yi) / minibatch_size` <br> `gradients = xi.T.dot(g_li)` `(4, 1)` | `n_epochs=50`, `minibatch_size=20`, `lr=0.01` |
| **3. Full-Batch GD** | $X_b \in \mathbb{R}^{N \times 4}$, $\mathbf{y} \in \mathbb{R}^{N \times 1}$ | `oi = X_b.dot(thetas)` `(N, 1)` | `loss = (oi - y) ** 2` | `g_l = 2 * (oi - y) / N` <br> `gradients = X_b.T.dot(g_l)` `(4, 1)` | `n_epochs=100`, `lr=0.01` |

#### Normalized vs. Unnormalized Convergence Behavior

- **Unnormalized:** Raw `TV` values reach $296.4$ while `Radio` stays below $49.6$. Without normalization, SGD requires tiny step sizes ($\eta = 10^{-5}$) and still spikes dramatically (losses up to $\sim 5{,}000$ initially); Full-Batch GD requires even smaller step sizes to avoid divergence.
- **Normalized:** Rescaling inputs equalizes gradient magnitudes across weights, letting SGD, Mini-Batch GD, and Full-Batch GD converge smoothly from $\sim 240$ down toward $\sim 3\text{--}20$ MSE depending on iteration budget and learning rate.

---

## 5. Exercise 4: Normal Equation, Model Evaluation & Feature Scaling

### 5.1 Linear Regression Limitations & Classification Failure

Linear regression is fast, convex, and interpretable, yet it has two critical structural limitations:

1. **Sensitivity to Outliers:** Squared residuals $(y_i - \hat{y}_i)^2$ penalize extreme points quadratically, pulling the fitted hyperplane disproportionately toward outliers.
2. **Unsuitability for Classification:** Using a threshold (e.g., $\hat{y} \ge 0.5 \implies \text{class } 1$) on linear regression fails when a distant positive sample shifts the slope flatter, misclassifying boundary cases near $0.5$—motivating **Logistic Regression** with bounded sigmoid probabilities $\sigma(\mathbf{w}^T\mathbf{x}) \in (0, 1)$.

### 5.2 Multi-Variable House Price Example & Normal Equation Derivation

Consider predicting house prices ($m = 4$ examples, $4$ features + bias $x_0 = 1$):

| $x_0$ | Size ($\text{ft}^2$) ($x_1$) | Bedrooms ($x_2$) | Floors ($x_3$) | Age in years ($x_4$) | Price in thousands of USD ($y$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `2104` | `5` | `1` | `45` | `460` |
| `1` | `1416` | `3` | `2` | `40` | `232` |
| `1` | `1534` | `3` | `2` | `30` | `315` |
| `1` | `852` | `2` | `1` | `36` | `178` |

Packing these into design matrix $X \in \mathbb{R}^{4 \times 5}$ and target vector $\mathbf{y} \in \mathbb{R}^{4 \times 1}$, we minimize the sum of squared residuals:

$$J(\boldsymbol{\theta}) = (X\boldsymbol{\theta} - \mathbf{y})^T (X\boldsymbol{\theta} - \mathbf{y})$$

Expanding the quadratic form:

$$J(\boldsymbol{\theta}) = \bigl((X\boldsymbol{\theta})^T - \mathbf{y}^T\bigr)(X\boldsymbol{\theta} - \mathbf{y}) = \boldsymbol{\theta}^T X^T X \boldsymbol{\theta} - 2(X\boldsymbol{\theta})^T \mathbf{y} + \mathbf{y}^T \mathbf{y}$$

Taking the gradient with respect to $\boldsymbol{\theta}$ (using $\nabla_{\boldsymbol{\theta}}(\boldsymbol{\theta}^T B \boldsymbol{\theta}) = 2B\boldsymbol{\theta}$ for symmetric $B = X^T X$, and $\nabla_{\boldsymbol{\theta}}(\boldsymbol{\theta}^T X^T \mathbf{y}) = X^T \mathbf{y}$) and setting it to zero:

$$\frac{\partial J}{\partial \boldsymbol{\theta}} = 2 X^T X \boldsymbol{\theta} - 2 X^T \mathbf{y} = \mathbf{0} \implies X^T X \boldsymbol{\theta} = X^T \mathbf{y}$$

Assuming $X^T X$ is invertible (or using the Moore–Penrose pseudoinverse `np.linalg.pinv(X)` when $m \le n$ or features are collinear, such as $m = 4, n + 1 = 5$ above):

$$\boldsymbol{\theta} = (X^T X)^{-1} X^T \mathbf{y}$$

#### Gradient Descent vs. Normal Equation ($m$ samples, $n$ features)

| Criterion | Gradient Descent | Normal Equation |
| :--- | :--- | :--- |
| **Learning rate $\alpha$** | Must tune $\alpha$ carefully | No $\alpha$ required |
| **Iterations** | Requires many iterations to converge | Direct closed-form solution (non-iterative) |
| **Feature scaling** | Strongly recommended for fast convergence | Not required for exact solution (though aids conditioning) |
| **Large $n$ scalability** | Scales linearly per step: $O(mn)$ per epoch | Slow when $n$ is large ($O(n^3)$ to invert $X^T X \in \mathbb{R}^{n \times n}$) |

### 5.3 How to Measure Model Accuracy: Splitting & Cross-Validation

Evaluating MSE $= \frac{1}{n}\sum_{i=1}^n (Y_i - \hat{Y}_i)^2$ on the **same data used for training** (`Train = Test`, e.g., 200 train / 200 test) only measures memorization, not generalization to unseen inputs. Standard evaluation protocols separate data cleanly:

1. **Train / Test Split (e.g., 80% / 20%):** Train on $160$ samples, evaluate generalization once on $40$ held-out test samples ($\text{Train} \neq \text{Test}$).
2. **Train / Validation / Test Split (e.g., 60% / 20% / 20%, 70% / 15% / 15%, or 80% / 10% / 10%):**
   - **Training set:** Fit model parameters $\boldsymbol{\theta}$.
   - **Validation set:** Tune hyperparameters ($\eta$, `minibatch_size`, regularization) and pick the best model.
   - **Test set:** Confirm final unbiased performance once model selection is frozen.
3. **$K$-Fold Cross-Validation:** Partition training data into $K$ equal folds (e.g., $K = 5$). In split $k$, hold out Fold $k$ for validation and train on the remaining $K - 1$ folds. Average validation scores across all $K$ splits to choose optimal hyperparameters, retrain on all training data, and evaluate once on the untouched Test set.

```mermaid
flowchart LR
    D["Full Dataset"] --> TR["Training Data"]
    D --> TE["Held-Out Test Data"]
    TR --> CV["K-Fold Cross-Validation"]
    P["Candidate Hyperparameters"] --> CV
    CV --> BP["Best Hyperparameters"]
    BP --> RM["Retrained Model (on Full Train)"]
    TR --> RM
    RM --> FE["Final Unbiased Evaluation"]
    TE --> FE
```

### 5.4 Feature Scaling Taxonomy & Reference Formulas

When features span vastly different magnitudes (e.g., `Feature 1` in $[60{,}000, 360{,}000]$ vs. `Feature 3` in $[13.5, 23.4]$), unscaled loss contours elongate into narrow ellipses that make gradient descent zig-zag. Scaling transforms coordinates so contours become well-conditioned and nearly circular.

| Method | Formula | Output Range | Key Properties & Pitfalls |
| :--- | :--- | :---: | :--- |
| **Maximum Absolute Scaling** | $X'_i = \dfrac{X_i}{\lvert X_{\max}\rvert}$ | $[-1, 1]$ | Preserves sparsity (zero stays zero). **Must be applied per column**: dividing every column by a single *global* `max_value` leaves smaller features unscaled! |
| **Min-Max Scaling** | $x_{\text{scaled}} = \dfrac{x - x_{\min}}{x_{\max} - x_{\min}}$ | $[0, 1]$ | Bounded exact interval; sensitive to extreme outliers that compress normal points. |
| **Mean Normalization** | $x_{\text{scaled}} = \dfrac{x - \text{mean}(x)}{x_{\max} - x_{\min}}$ | $[-1, 1]$ | Centers each feature around $0$ while bounding total span. |
| **Z-Score Standardization** | $X_{\text{new}} = \dfrac{X - X_{\text{mean}}}{\sigma}$ | Unbounded ($\mu=0, \sigma=1$) | Robust to moderate range differences; watch `ddof=1` (pandas `.std()`) vs. `ddof=0` (NumPy `.std()`). |

#### Worked Benchmark Table (4-Sample Feature Matrix)

Given:

```python
df = pd.DataFrame(
    [
        [180000, 110, 18.9, 1400],
        [360000, 905, 23.4, 1800],
        [230000, 230, 14.0, 1300],
        [60000, 450, 13.5, 1500],
    ],
    columns=["Feature 1", "Feature 2", "Feature 3", "Feature 4"],
)
```

- **Per-Column Max-Abs:** Row 1 becomes `[1.0, 1.0, 1.0, 1.0]`; Row 0 becomes `[0.5, 0.1215, 0.8077, 0.7778]`.
- **Global Max-Abs (pitfall):** Dividing all columns by $360{,}000$ leaves `Feature 2`, `Feature 3`, and `Feature 4` near $0$ (`<= 0.005`), failing to balance feature scales.
- **Min-Max:** Row 1 maps to `[1.0, 1.0, 1.0, 1.0]`; minimums per column map to `0.0` (`[0.4, 0.0, 0.5455, 0.2]` for Row 0).
- **Z-Score (`pandas` sample std, `ddof=1`):** Row 0 becomes `[-0.2214, -0.8955, 0.3115, -0.4629]`, centering every feature at mean $0$ and unit variance.

> **Leakage Prevention Rule:** Always compute scaling statistics ($x_{\min}, x_{\max}, \mu, \sigma$) **exclusively on the training split** and reuse those exact statistics to transform the validation and test sets.

---

## References

- *Deep Learning* (Goodfellow, Bengio, Courville) — Chapter 4: Numerical Computation & Conditioning.
- *Mathematics for Machine Learning* (Deisenroth, Faisal, Ong) — Chapter 2 (Linear Algebra) and Chapter 5 (Vector Calculus).
- NumPy Documentation — Array Creation (`np.arange`) and Linear Algebra (`np.dot`, `np.linalg.pinv`): <https://numpy.org/doc/stable/>
- scikit-learn Preprocessing & Cross-Validation Guide: <https://scikit-learn.org/stable/modules/preprocessing.html>
