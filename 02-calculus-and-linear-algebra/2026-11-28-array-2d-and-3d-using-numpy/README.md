# Array 2D and 3D Using NumPy: Matrix Operations, Broadcasting, and Vectorized Linear Regression

[Back to Module 02](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-11-28 · **Module:** 02 — Mathematics for Machine Learning (Calculus & Linear Algebra)  
**Format:** Textbook-grade study guide, tensor memory and broadcasting diagrams, matrix-calculus derivations, executable code examples, and two executable Jupyter notebooks.

---

## Overview

In machine learning and scientific computing, real-world datasets and model parameters naturally live in **two-dimensional (2D) matrices** and **three-dimensional (3D) tensors**. A tabular dataset of $N$ samples and $D$ features forms an $N \times D$ matrix $X \in \mathbb{R}^{N \times D}$; an RGB image of height $H$ and width $W$ forms a 3D tensor $\mathcal{I} \in \mathbb{R}^{H \times W \times 3}$; and batches of sequences or feature maps occupy 3D or higher-rank arrays.

Building on 1D NumPy fundamentals, this session extends array programming into **2D and 3D NumPy operations**, **broadcasting**, and the **vectorized formulation of Linear Regression**:

1. **2D and 3D NumPy Array Architecture:** Constructing rank-2 matrices and rank-3 tensors, understanding shape tuples, preserving dimensions during column slicing (`[:, 0:1]` vs. `[:, 0]`), and augmenting design matrices with `np.hstack`.
2. **Element-Wise Array Arithmetic (Ufuncs):** Executing vectorized addition (`+` / `np.add`), subtraction (`-` / `np.subtract`), Hadamard multiplication (`*` / `np.multiply`), true vs. floor division (`/` vs. `//` / `np.divide`), and square roots (`np.sqrt`).
3. **Linear Algebra Primitives:** Computing vector inner products (`v.dot(w)` / `np.dot`), vector-matrix products, non-commutative matrix-matrix multiplication (`X.dot(Y)` vs. `Y.dot(X)` and `@`), and matrix/tensor transposition (`X.T` and `np.transpose`).
4. **Broadcasting Mechanics:** Understanding NumPy's right-aligned shape compatibility rules for vector-scalar arithmetic, matrix-vector alignment, and 3D per-channel scaling without redundant memory copies.
5. **Vectorized Linear Regression:** Scaling linear models from a single feature to $n$ features by packing weights and bias into $\boldsymbol{\theta}$ and features into $\mathbf{x}$, deriving the vectorized squared-loss gradient $\nabla_{\boldsymbol{\theta}} L = 2\mathbf{x}(\hat{y} - y)$, and tracing single-sample stochastic gradient descent (SGD) on `data/data.csv`.

---

## Learning outcomes

By the end of this session, you should be able to:

- Construct, index, and slice 2D matrices and 3D tensors in NumPy while controlling rank preservation (`(N, 1)` vs. `(N,)`).
- Perform element-wise arithmetic, floor/true division, and square-root transformations across multi-dimensional arrays using operators and explicit NumPy ufuncs.
- Compute inner products, vector-matrix products, matrix-matrix products, and transposes, predicting exact output shapes and recognizing that matrix multiplication is generally non-commutative ($XY \neq YX$).
- Apply NumPy's broadcasting rules to verify whether two shapes are compatible and trace how singleton or missing leading dimensions are virtually expanded.
- Formulate linear regression for $n$-dimensional inputs in vectorized notation ($\hat{y} = \boldsymbol{\theta}^T \mathbf{x}$) and derive the parameter gradient $\nabla_{\boldsymbol{\theta}} L = 2\mathbf{x}(\hat{y} - y)$ for squared error loss.
- Implement and verify single-sample vectorized SGD (`predict`, `gradient`, `update_weight`) in NumPy on tabular housing data (`data/data.csv`).

---

## Session Map

```mermaid
flowchart TD
    subgraph S1["1. 2D & 3D Array Foundations"]
        A["2D Matrices (M x N) & 3D Tensors (B x H x W)"] --> B["Rank-Preserving Slicing: data[:, 0:1]"]
        B --> C["Bias Augmentation: np.hstack([X, ones])"]
    end

    subgraph S2["2. NumPy Operations & Linear Algebra"]
        D["Element-Wise Ufuncs: add, subtract, multiply, divide, sqrt"]
        E["Dot & Matrix Products: np.dot, @"]
        F["Transposition: X.T & axis permutation"]
    end

    subgraph S3["3. Broadcasting Rules"]
        G["Vector + Scalar: Virtual 1D Replication"]
        H["Matrix + Vector: Virtual Row Replication"]
        I["3D Tensor + Channel Vector: Per-Channel Scaling"]
    end

    subgraph S4["4. Vectorized Linear Regression"]
        J["Scalar Model: y_hat = w*x + b"] -->|Pack theta and x| K["Vectorized Model: y_hat = x.dot(theta)"]
        K --> L["Loss: (y_hat - y)^2 & Gradient: 2*x*(y_hat - y)"]
        L --> M["SGD Update Loop on data/data.csv"]
    end

    S1 --> S2
    S2 --> S3
    S3 --> S4
```

---

## 1. 2D and 3D NumPy Arrays

### 1.1 Rank-2 Matrices and Rank-3 Tensors

A 2D NumPy array represents a matrix with shape `(rows, cols)`, while a 3D array adds a leading depth, batch, or channel axis with shape `(depth, rows, cols)` (or `(height, width, channels)` for RGB images).

```python
import numpy as np

# 2D Matrix: shape (2, 3) -> 2 rows, 3 columns
mat_2d = np.array([[1, 2, 3], [4, 5, 6]])

# 3D Tensor: shape (2, 2, 3) -> 2 matrices, each 2x3
tensor_3d = np.array(
    [
        [[1, 2, 3], [4, 5, 6]],
        [[7, 8, 9], [10, 11, 12]],
    ]
)

print("2D shape:", mat_2d.shape, "ndim:", mat_2d.ndim)
print("3D shape:", tensor_3d.shape, "ndim:", tensor_3d.ndim)
```

In C-contiguous (row-major) memory order, moving along the rightmost axis (`cols`) steps by `itemsize` bytes, moving along `rows` steps by `cols * itemsize` bytes, and moving along `depth` steps by `rows * cols * itemsize` bytes:

$$\text{Offset}(d, r, c) = d \cdot (R \cdot C \cdot b) + r \cdot (C \cdot b) + c \cdot b$$

where $R$ is the row count, $C$ is the column count, and $b$ is `itemsize` in bytes.

### 1.2 Rank-Preserving Slicing and Bias Augmentation

When loading tabular CSV datasets into a 2D array, slicing a single column with an integer index collapses the rank from 2D to 1D, whereas slicing with a half-open range `k:k+1` preserves the 2D column-vector shape `(N, 1)`:

```python
raw = np.array(
    [
        [6.7, 9.1],
        [4.6, 5.9],
        [3.5, 4.6],
        [5.5, 6.7],
    ]
)

areas_2d = raw[:, 0:1]  # shape: (4, 1) — remains a 2D column matrix
prices_1d = raw[:, 1]  # shape: (4,)   — collapses to a 1D vector
prices_2d = raw[:, 1:]  # shape: (4, 1) — remains a 2D column matrix

# Augment with a column of ones for the intercept/bias term
n_samples = areas_2d.shape[0]
design_matrix = np.hstack([areas_2d, np.ones((n_samples, 1))])  # shape: (4, 2)
```

> [!TIP]
> Keeping feature matrices strictly 2D with shape `(N, D)` avoids accidental outer-product broadcasting bugs when combining features with weight vectors.

---

## 2. NumPy Array Operations

### 2.1 Element-Wise Arithmetic and Unary Functions

When two arrays share the same shape, arithmetic operators execute **element-by-element** in compiled C loops. Each operator corresponds to a NumPy universal function (`ufunc`).

| Operation | Mathematical Form | Operator Syntax | Explicit Ufunc | Example Inputs (`x`, `y`) | Output |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Addition** | $z_i = x_i + y_i$ | `x + y` | `np.add(x, y)` | `[1, 2, 3, 4]`, `[5, 6, 7, 8]` | `[6, 8, 10, 12]` |
| **Subtraction** | $z_i = x_i - y_i$ | `x - y` | `np.subtract(x, y)` | `[5, 6, 7, 8]`, `[1, 2, 3, 4]` | `[4, 4, 4, 4]` |
| **Multiplication** | $z_i = x_i \odot y_i$ | `x * y` | `np.multiply(x, y)` | `[1, 2, 3, 4]`, `[5, 6, 7, 8]` | `[5, 12, 21, 32]` |
| **True Division** | $z_i = x_i / y_i$ | `x / y` | `np.divide(x, y)` | `[1, 2, 3, 4]`, `[5, 6, 7, 8]` | `[0.2, 0.3333, 0.4286, 0.5]` |
| **Floor Division** | $z_i = \lfloor x_i / y_i \rfloor$ | `x // y` | `np.floor_divide(x, y)` | `[1, 2, 3, 4]`, `[5, 6, 7, 8]` | `[0, 0, 0, 0]` |
| **Square Root** | $z_i = \sqrt{x_i}$ | — | `np.sqrt(x)` | `[1, 2, 3, 4]` | `[1.0, 1.4142, 1.7321, 2.0]` |

```python
x = np.array([1, 2, 3, 4])
y = np.array([5, 6, 7, 8])

print("Add:", x + y, np.add(x, y))
print("Subtract:", y - x, np.subtract(y, x))
print("Multiply:", x * y, np.multiply(x, y))
print("True divide:", x / y, np.divide(x, y))
print("Floor divide:", x // y)
print("Square root:", np.sqrt(x))
```

> [!WARNING]
> In NumPy, `X * Y` is the **element-wise (Hadamard) product**, not matrix multiplication! Matrix multiplication uses `X.dot(Y)`, `np.dot(X, Y)`, `np.matmul(X, Y)`, or `X @ Y`.

### 2.2 Inner Product (Dot Product)

For two 1D vectors $\mathbf{v}, \mathbf{w} \in \mathbb{R}^n$, the inner (dot) product sums their element-wise products into a single scalar:

$$\mathbf{v} \cdot \mathbf{w} = \mathbf{v}^T \mathbf{w} = \sum_{i=1}^{n} v_i w_i$$

```python
v = np.array([1, 2])
w = np.array([2, 3])

# 1*2 + 2*3 = 8
print("Method 1 (method):", v.dot(w))
print("Method 2 (function):", np.dot(v, w))
print("Method 3 (operator):", v @ w)
```

### 2.3 Vector-Matrix and Matrix-Matrix Multiplication

For a matrix $X \in \mathbb{R}^{m \times n}$ and a vector $\mathbf{v} \in \mathbb{R}^n$, right-multiplication yields a vector in $\mathbb{R}^m$:

$$(X \mathbf{v})_i = \sum_{j=1}^{n} X_{ij} v_j$$

Conversely, if $\mathbf{u} \in \mathbb{R}^m$, left-multiplication $\mathbf{u}^T X$ yields a vector in $\mathbb{R}^n$:

$$(\mathbf{u}^T X)_j = \sum_{i=1}^{m} u_i X_{ij}$$

For two matrices $X \in \mathbb{R}^{m \times k}$ and $Y \in \mathbb{R}^{k \times p}$, their matrix product $Z = XY \in \mathbb{R}^{m \times p}$ has entries:

$$Z_{ij} = \sum_{r=1}^{k} X_{ir} Y_{rj}$$

Consider the concrete $2 \times 2$ examples from the lecture:

$$X = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}, \qquad Y = \begin{bmatrix} 2 & 3 \\ 2 & 1 \end{bmatrix}, \qquad \mathbf{v} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}$$

1. **Vector-Matrix Products:**
   - $X \cdot \mathbf{v} = \begin{bmatrix} 1\cdot 1 + 2\cdot 2 \\ 3\cdot 1 + 4\cdot 2 \end{bmatrix} = \begin{bmatrix} 5 \\ 11 \end{bmatrix}$ (`X.dot(v)`)
   - $\mathbf{v}^T \cdot X = \begin{bmatrix} 1\cdot 1 + 2\cdot 3 & 1\cdot 2 + 2\cdot 4 \end{bmatrix} = \begin{bmatrix} 7 & 10 \end{bmatrix}$ (`np.dot(v, X)`)
2. **Matrix-Matrix Products (Non-Commutative):**
   - $X \cdot Y = \begin{bmatrix} 1\cdot 2 + 2\cdot 2 & 1\cdot 3 + 2\cdot 1 \\ 3\cdot 2 + 4\cdot 2 & 3\cdot 3 + 4\cdot 1 \end{bmatrix} = \begin{bmatrix} 6 & 5 \\ 14 & 13 \end{bmatrix}$ (`X.dot(Y)`)
   - $Y \cdot X = \begin{bmatrix} 2\cdot 1 + 3\cdot 3 & 2\cdot 2 + 3\cdot 4 \\ 2\cdot 1 + 1\cdot 3 & 2\cdot 2 + 1\cdot 4 \end{bmatrix} = \begin{bmatrix} 11 & 16 \\ 5 & 8 \end{bmatrix}$ (`np.dot(Y, X)`)

Notice that $XY \neq YX$: matrix multiplication does **not** commute in general. For 3D batched tensors of shape `(B, m, k)` and `(B, k, p)`, use `A @ B` or `np.matmul(A, B)`, which performs batched 2D matrix multiplication across the leading batch axis `B` (whereas `np.dot` performs a tensor contraction over the last axis of `A` and second-to-last axis of `B`).

### 2.4 Matrix and Tensor Transposition

The transpose $X^T$ of a matrix $X \in \mathbb{R}^{m \times n}$ swaps its rows and columns to produce $X^T \in \mathbb{R}^{n \times m}$:

$$(X^T)_{ij} = X_{ji}$$

```python
X = np.array([[1, 2], [3, 4]])
print("Transpose:\n", X.T)
# [[1, 3],
#  [2, 4]]

# For 3D tensors (e.g., H x W x C -> C x H x W for PyTorch/CNNs):
img_hwc = np.zeros((32, 64, 3))
img_chw = np.transpose(img_hwc, (2, 0, 1))  # shape: (3, 32, 64)
```

Calling `.T` returns a **zero-copy view** with reversed strides (e.g., strides `(16, 8)` become `(8, 16)`).

---

## 3. Broadcasting Mechanics

**Broadcasting** describes how NumPy aligns arrays of different shapes during arithmetic operations without duplicating data in physical memory.

### 3.1 The Two Broadcasting Rules

When operating on two arrays `A` and `B`, NumPy compares their shapes **from right to left** (trailing dimension first):

1. If the arrays differ in `ndim`, prepend `1`s to the left of the shorter shape until both shapes have equal length.
2. Along every axis, the two sizes are **compatible** if and only if:
   - They are **equal**, or
   - One of them is **`1`** (in which case that axis is virtually stretched to match the other size).

If any axis violates both conditions, NumPy raises `ValueError: operands could not be broadcast together`.

```mermaid
flowchart LR
    subgraph Scalar["Vector (3,) and Scalar ()"]
        V1["[1, 2, 3]  shape (3,)"]
        S1["2  shape () -> (1,) -> [2, 2, 2]"]
        V1 --- S1 --> R1["* -> [2, 4, 6]"]
    end

    subgraph MatVec["Matrix (4, 3) and Vector (3,)"]
        M1["X: shape (4, 3)"]
        V2["v: [1, 0, 1] shape (3,) -> (1, 3) -> 4 rows"]
        M1 --- V2 --> R2["+ -> Y: shape (4, 3)"]
    end
```

### 3.2 Case 1: Vector and Scalar

Operating on a vector `[1, 2, 3]` with scalar `2` virtually replicates `2` across all three positions:

```python
data = np.array([1, 2, 3])
print("Multiply by scalar:", data * 2)  # [2, 4, 6]
print("Subtract scalar:", data - 2)  # [-1, 0, 1]
```

### 3.3 Case 2: Matrix and Vector

Given a $4 \times 3$ matrix $X$ and a 1D vector $\mathbf{v} = [1, 0, 1]$ of shape `(3,)`:
- Step 1 (pad left): `(3,)` $\to$ `(1, 3)`
- Step 2 (match against `(4, 3)`): axis 1 matches (`3 == 3`), axis 0 stretches `1 -> 4`

```python
X = np.array(
    [
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
        [10, 11, 12],
    ]
)
v = np.array([1, 0, 1])

Y = X + v
# [[ 2,  2,  4],
#  [ 5,  5,  7],
#  [ 8,  8, 10],
#  [11, 11, 13]]
```

### 3.4 Case 3: 3D Tensor Broadcasting

Broadcasting scales naturally to 3D arrays. For example, subtracting per-channel means from an RGB image of shape `(H, W, 3)` uses a vector of shape `(3,)` (padded to `(1, 1, 3)`), whereas scaling each slice in a batch `(B, H, W)` by a per-sample factor uses shape `(B, 1, 1)`:

```python
batch = np.ones((4, 3, 2))  # shape: (4, 3, 2)
sample_weights = np.array([1, 2, 3, 4])[:, np.newaxis, np.newaxis]  # shape: (4, 1, 1)
scaled_batch = batch * sample_weights  # shape: (4, 3, 2)
```

---

## 4. Vectorized Implementation for Linear Regression

### 4.1 Why Vectorize? Scaling Beyond One Feature

Linear regression models a target $y$ as a linear combination of input features plus a bias term $b$:

- **1 feature** (House Price): $\hat{y} = w_1 x_1 + b$ (`price = w * area + b`)
- **3 features** (Advertising): $\hat{y} = w_1 x_1 + w_2 x_2 + w_3 x_3 + b$ (`Sales = w1*TV + w2*Radio + w3*Newspaper + b`)
- **13 features** (Boston Housing): $\hat{y} = w_1 x_1 + \dots + w_{13} x_{13} + b$

Writing separate scalar parameters (`w1, w2, ..., w13, b`) and separate derivative equations for every feature does not scale. By grouping parameters into a single vector $\boldsymbol{\theta}$ and augmenting each sample with a constant `1`, **every problem size collapses into the exact same three-line algorithm**.

### 4.2 Scalar vs. Vectorized Mathematical Formulation

There are two equivalent bias-packing conventions in practice (both appear in the course materials):
- **Bias-first (lecture slides):** $\boldsymbol{\theta} = [b, w_1, w_2, \dots, w_n]^T$ and $\mathbf{x} = [1, x_1, x_2, \dots, x_n]^T$
- **Bias-last (companion notebook):** $\boldsymbol{\theta} = [w_1, w_2, \dots, w_n, b]^T$ and $\mathbf{x} = [x_1, x_2, \dots, x_n, 1]^T$

Because dot products are sums, $\boldsymbol{\theta}^T \mathbf{x} = b \cdot 1 + \sum_{j=1}^n w_j x_j$ in both conventions. Under single-sample squared error loss $L(\boldsymbol{\theta}) = (\hat{y} - y)^2$:

| Training Step | Scalar Version (1 Feature) | Vectorized Version ($n$ Features) |
| :--- | :--- | :--- |
| **1. Pick sample** | $(x, y)$ | $(\mathbf{x}, y)$ with bias entry `1` in $\mathbf{x}$ |
| **2. Forward prediction** | $\hat{y} = wx + b$ | $\hat{y} = \boldsymbol{\theta}^T \mathbf{x} = \mathbf{x}^T \boldsymbol{\theta}$ |
| **3. Squared loss** | $L = (\hat{y} - y)^2$ | $L = (\hat{y} - y)^2$ |
| **4. Gradient** | $L'_w = 2x(\hat{y} - y)$, $L'_b = 2(\hat{y} - y)$ | $\nabla_{\boldsymbol{\theta}} L = L'_{\boldsymbol{\theta}} = 2\mathbf{x}(\hat{y} - y)$ |
| **5. Parameter update** | $w \leftarrow w - \eta L'_w$, $b \leftarrow b - \eta L'_b$ | $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta \nabla_{\boldsymbol{\theta}} L$ |

#### Derivation of the Vectorized Gradient

Applying the chain rule to $L(\boldsymbol{\theta}) = (\boldsymbol{\theta}^T \mathbf{x} - y)^2$:

$$\frac{\partial L}{\partial \boldsymbol{\theta}} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial \boldsymbol{\theta}} = 2(\hat{y} - y) \cdot \mathbf{x} = 2\mathbf{x}(\hat{y} - y)$$

Notice how the partial derivative with respect to the bias coordinate (where $x_{\text{bias}} = 1$) automatically becomes $2 \cdot 1 \cdot (\hat{y} - y) = 2(\hat{y} - y)$, matching the scalar formula exactly.

### 4.3 Computational Graph and NumPy Implementation

```mermaid
flowchart LR
    X["Input vector x = [area, 1]"] --> DOT["Dot product: y_hat = x.dot(theta)"]
    T["Parameter vector theta = [w, b]"] --> DOT
    DOT --> LOSS["Squared loss: L = (y_hat - y)^2"]
    Y["Target label y"] --> LOSS
    LOSS --> GRAD["Gradient: dtheta = 2 * x * (y_hat - y)"]
    GRAD --> UPD["SGD Update: theta = theta - lr * dtheta"]
```

```python
import numpy as np


def predict(x: np.ndarray, theta: np.ndarray) -> np.ndarray | float:
    return x.dot(theta)


def gradient(y_hat: np.ndarray | float, y: np.ndarray | float, x: np.ndarray) -> np.ndarray:
    return 2 * x * (y_hat - y)


def update_weight(theta: np.ndarray, lr: float, dtheta: np.ndarray) -> np.ndarray:
    return theta - lr * dtheta
```

### 4.4 Worked Single-Sample Trace (Slide 37)

Using the first observation from `data/data.csv` with initial parameters $\boldsymbol{\theta} = [-0.34, 0.04]^T$ (`[w, b]`) and learning rate $\eta = 0.01$:

1. **Sample:** $\mathbf{x} = [6.7, 1.0]^T$, $y = 9.1$
2. **Prediction:** $\hat{y} = 6.7(-0.34) + 1.0(0.04) = -2.278 + 0.04 = -2.238$
3. **Loss:** $L = (-2.238 - 9.1)^2 = (-11.338)^2 \approx 128.5502$
4. **Gradient:** $\nabla_{\boldsymbol{\theta}} L = 2 \cdot [6.7, 1.0]^T \cdot (-11.338) = [-151.9292, -22.676]^T$
5. **Update:**
   $$\boldsymbol{\theta}_{\text{new}} = \begin{bmatrix} -0.34 \\ 0.04 \end{bmatrix} - 0.01 \begin{bmatrix} -151.9292 \\ -22.676 \end{bmatrix} = \begin{bmatrix} 1.179292 \\ 0.26676 \end{bmatrix}$$

In a single step, $\hat{y}$ on the next evaluation moves drastically closer to the target $y = 9.1$. Repeating this step over `epoch_max = 10` passes across all 4 samples in `data/data.csv` drives the loss toward convergence.

---

## 5. Complete Lecture Practice Exercises and Solutions

### Exercise Set A

1. **Vector Arithmetic:** Use NumPy to compute addition, subtraction, multiplication, and division on `vector1 = [1, 2, 3, 4, 5]` and `vector2 = [6, 7, 8, 9, 10]`.
2. **Matrix Operations & Broadcasting:** Given `matrix_a = [[1, 2, 3], [4, 5, 6]]` (shape `(2, 3)`) and `vector_v = [1, 1, 0]` (shape `(3,)`):
   - (a) Compute the transpose `matrix_a.T` (shape `(3, 2)`), the matrix-vector product `matrix_a.dot(vector_v)` (`[3, 9]`), and `vector_v.dot(matrix_a.T)` (`[3, 9]`).
   - (b) Compute `matrix_a + vector_v` and `matrix_a * vector_v` via broadcasting.

```python
vector1 = np.array([1, 2, 3, 4, 5])
vector2 = np.array([6, 7, 8, 9, 10])
print("Add:", vector1 + vector2)
print("Sub:", vector1 - vector2)
print("Mul:", vector1 * vector2)
print("Div:", vector1 / vector2)

matrix_a = np.array([[1, 2, 3], [4, 5, 6]])
vector_v = np.array([1, 1, 0])
print("Transpose:\n", matrix_a.T)
print("A @ v:", matrix_a.dot(vector_v))
print("v @ A.T:", vector_v.dot(matrix_a.T))
print("Broadcast A + v:\n", matrix_a + vector_v)
print("Broadcast A * v:\n", matrix_a * vector_v)
```

### Exercise Set B

1. **Square Root & Inner Product:** Given `a = [1, 2, 3, 4]` and `b = [9, 2, 3, 4]`, compute the element-wise square root of each vector and their inner (dot) product.
2. **Scalar Broadcasting:** Given `a = [8, 8, 8]` and scalar `b = 2`, compute their sum, difference, product, and quotient using broadcasting.

```python
a = np.array([1, 2, 3, 4])
b = np.array([9, 2, 3, 4])
print("sqrt(a):", np.sqrt(a))
print("sqrt(b):", np.sqrt(b))
print("dot(a, b):", np.dot(a, b))  # 1*9 + 2*2 + 3*3 + 4*4 = 38

vec = np.array([8, 8, 8])
scalar = 2
print("Sum:", vec + scalar)
print("Difference:", vec - scalar)
print("Product:", vec * scalar)
print("Quotient:", vec / scalar)
```

---

## 6. Self-Assessment Checkpoints

### Checkpoint 1: Shape Compatibility under Broadcasting

Predict which pairs below succeed under NumPy broadcasting and state the resulting shape:
1. `(4, 3)` and `(3,)` $\to$ **Valid**, result `(4, 3)`
2. `(4, 3)` and `(4,)` $\to$ **Invalid** (`ValueError`, trailing dimensions `3 != 4`)
3. `(4, 3)` and `(4, 1)` $\to$ **Valid**, result `(4, 3)`
4. `(2, 3, 4)` and `(3, 1)` $\to$ **Valid**, result `(2, 3, 4)`

### Checkpoint 2: Bias-First vs. Bias-Last Consistency

Verify that reordering $\mathbf{x} = [1, 6.7]^T$ and $\boldsymbol{\theta} = [0.04, -0.34]^T$ produces the exact same prediction $\hat{y} = -2.238$, squared loss $L \approx 128.5502$, and updated parameters ($w_{\text{new}} = 1.179292$, $b_{\text{new}} = 0.26676$) as the bias-last ordering in Section 4.4.

---

## 7. References and Further Reading

- Harris, C. R., et al. (2020). *Array programming with NumPy*. **Nature**, 585(7825), 357–362.
- NumPy Documentation: *Broadcasting* (<https://numpy.org/doc/stable/user/basics.broadcasting.html>).
- NumPy Documentation: *Linear Algebra (`numpy.linalg` and `@` / `matmul`)* (<https://numpy.org/doc/stable/reference/routines.linalg.html>).
- Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). *Mathematics for Machine Learning* — Chapters 2 (Linear Algebra) and 5 (Vector Calculus).
