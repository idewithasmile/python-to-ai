# Vectorization for Linear Regression (Matrix and NumPy — Level 1)

[Back to Module 02](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-11-29 · **Module:** 02 — Mathematics for Machine Learning (Calculus & Linear Algebra)  
**Format:** Textbook-grade study guide, tensor and linear-algebra diagrams, vectorized gradient derivations, executable code examples, and two Jupyter notebooks.

---

## Overview

Training machine learning models in scalar Python loops quickly becomes unwieldy as the number of features grows from one variable (e.g., house floor area) to dozens, thousands, or millions of dimensions. **Vectorization** resolves this by packing features into vectors and matrices and expressing predictions, gradients, and parameter updates as unified linear-algebraic operations executed in compiled **NumPy** routines.

This session bridges core NumPy array programming, fundamental vector and matrix algebra, and the first level of **vectorized Linear Regression** (single-sample Stochastic Gradient Descent):

1. **NumPy Array Creation, Attributes, and Slicing:** Building 1D, 2D, and 3D `ndarray` structures from Python lists and factory functions (`zeros`, `ones`, `full`, `arange`, `eye`, `random`), inspecting `dtype`, `shape`, and `ndim`, reshaping without copying data, and controlling rank preservation during slicing (`data[:, :1]` vs. `data[:, 1]`).
2. **Array Reductions, Stacking, and Broadcasting:** Computing element-wise square roots (`np.sqrt`), axis-wise summations (`axis=0`, `axis=1`), horizontal/vertical concatenation (`np.hstack`, `np.vstack`), and shape-compatible broadcasting across scalars, vectors, and matrices.
3. **Vector and Matrix Algebra:** Implementing and comparing pure-Python vs. NumPy vector addition, subtraction, scalar multiplication, Euclidean norms (`np.linalg.norm`), dot products (`v.dot(w)`), matrix-vector and non-commutative matrix-matrix multiplication (`X.dot(Y)` vs. `Y.dot(X)`), Hadamard products (`*` / `np.multiply`), element-wise division (`/` vs. `//`), and transposition (`X.T`).
4. **Vectorizing 1-Sample Linear Regression:** Consolidating the slope $w$ and intercept $b$ into a parameter vector $\boldsymbol{\theta}$ and augmenting each input with a constant $1$ in $\mathbf{x}$, deriving the vectorized squared-loss gradient $\nabla_{\boldsymbol{\theta}} L = 2\mathbf{x}(\hat{y} - y)$, and running single-sample SGD on `data/data.csv`.

---

## Learning outcomes

By the end of this session, you should be able to:

- Construct NumPy `ndarray` objects from lists and initialization helpers (`np.zeros`, `np.ones`, `np.full`, `np.arange`, `np.eye`, `np.random.random`) and verify their `dtype`, `shape`, and `ndim`.
- Slice 1D and 2D arrays with `start:stop:step` indexing, explain why negative steps require `start > stop`, and preserve 2D column-matrix dimensions (`(N, 1)`) when extracting features.
- Reshape, stack (`np.hstack`, `np.vstack`), and reduce (`np.sum` along `axis=0` and `axis=1`) arrays, and trace NumPy broadcasting for scalar-vector and matrix-vector operations.
- Compute vector norms, dot products, matrix-vector products, matrix-matrix products, Hadamard products, element-wise division, and matrix transposes in both pure Python and NumPy.
- Reformulate scalar linear regression ($\hat{y} = wx + b$) into vectorized notation ($\hat{y} = \boldsymbol{\theta}^T \mathbf{x} = \mathbf{x}^T \boldsymbol{\theta}$) and derive the gradient $\nabla_{\boldsymbol{\theta}} L = 2\mathbf{x}(\hat{y} - y)$.
- Implement, trace, and verify single-sample vectorized SGD (`predict`, `gradient`, `update_weight`) on `data/data.csv`.

---

## Session Map

```mermaid
flowchart TD
    subgraph S1["1. NumPy Array Foundations"]
        A["ndarray Creation: array, zeros, ones, full, arange, eye, random"] --> B["Attributes: dtype, shape, ndim & reshape"]
        B --> C["Slicing & Axis Reductions: start:stop:step, sum(axis), hstack, vstack"]
    end

    subgraph S2["2. Broadcasting & Linear Algebra"]
        D["Broadcasting: Vector + Scalar, Matrix + Vector"]
        E["Vector Ops: +, -, scalar *, L2 norm, dot product"]
        F["Matrix Ops: MatVec, MatMul (non-commutative), Hadamard, /, //, Transpose"]
    end

    subgraph S3["3. Vectorized Linear Regression (1-Sample)"]
        G["Scalar Model: y_hat = w*x + b"] -->|Pack bias & weight into theta| H["Vectorized Model: y_hat = theta^T x"]
        H --> I["Squared Loss: (y_hat - y)^2 & Gradient: 2*x*(y_hat - y)"]
        I --> J["10-Epoch SGD Loop on data/data.csv"]
    end

    S1 --> S2
    S2 --> S3
```

---

## 1. Introduction to NumPy and Multi-Dimensional Arrays

### 1.1 NumPy in the Scientific Python Ecosystem

**NumPy** (*Numerical Python*) provides the contiguous, homogeneous `ndarray` data structure and compiled C/Fortran vectorized routines that underpin the entire Python data science and AI stack:

- **Visualization:** Matplotlib, Plotly
- **Scientific Computing & Tabular Data:** SciPy, Pandas
- **Classical ML & Deep Learning:** Scikit-learn, TensorFlow, PyTorch (`ndarray` $\leftrightarrow$ `Tensor`)
- **Natural Language Processing:** NLTK, Gensim, spaCy

### 1.2 Dimensions, Axes, and Common Attributes

A NumPy array generalizes scalars (0D) and lists (1D) to arbitrary rank:

- **1D array:** Has `Axis 0` (length $n$), `ndim == 1`, `shape == (n,)`.
- **2D array (matrix):** Has `Axis 0` (rows, $m$) and `Axis 1` (columns, $n$), `ndim == 2`, `shape == (m, n)`.
- **3D array (tensor):** Has `Axis 0`, `Axis 1`, and `Axis 2`, `ndim == 3`, `shape == (d, m, n)`. *(Note: any array with a 3-element shape tuple such as `(3, 3, 2)` always has `ndim == 3`.)*

```python
import numpy as np

# 1D array from a Python list
py_list = list(range(1, 4))
arr_1d = np.array(py_list)
print("1D:", arr_1d, "| shape:", arr_1d.shape, "| ndim:", arr_1d.ndim)

# Modifying the ndarray does NOT mutate the original Python list
arr_1d[0] = 8
print("Modified array:", arr_1d, "| Original list:", py_list)

# 2D and 3D arrays
arr_2d = np.array([[1, 2], [3, 4], [5, 6]])
arr_3d = np.array(
    [
        [[1, 6], [2, 2], [3, 4]],
        [[4, 7], [5, 2], [6, 9]],
        [[7, 7], [8, 2], [9, 5]],
    ]
)
print("2D shape:", arr_2d.shape, "| ndim:", arr_2d.ndim)
print("3D shape:", arr_3d.shape, "| ndim:", arr_3d.ndim)
```

Every element in a single `ndarray` shares a uniform data type (`dtype`), which determines its byte size and numerical precision:

```python
data_int = np.array([1, 2, 3])  # platform integer (int32 or int64)
data_float = np.array([1.0, 2.0, 3.0])  # float64
data_i64 = np.array([1, 2, 3], dtype=np.int64)
```

### 1.3 Array Creation Functions

| Function | Purpose | Example Call | Output Shape |
| :--- | :--- | :--- | :--- |
| `np.array(obj)` | Convert Python sequence(s) to `ndarray` | `np.array([[1, 2], [3, 4]])` | `(2, 2)` |
| `np.zeros(shape)` | All elements initialized to `0.0` | `np.zeros((2, 3))` | `(2, 3)` |
| `np.ones(shape)` | All elements initialized to `1.0` | `np.ones((2, 3))` | `(2, 3)` |
| `np.full(shape, fill_value)` | Constant array filled with `fill_value` | `np.full((2, 3), 9)` | `(2, 3)` |
| `np.arange(start, stop, step)` | Evenly spaced values in `[start, stop)` | `np.arange(0, 5, 2)` | `(3,)` |
| `np.eye(N)` | $N \times N$ identity matrix ($1$ on diagonal) | `np.eye(3)` | `(3, 3)` |
| `np.random.random(size)` | Uniform random floats in $[0.0, 1.0)$ | `np.random.random((2, 3))` | `(2, 3)` |

### 1.4 Slicing and Rank Preservation

NumPy slicing follows the general axis-separated syntax:

```python
arr[for_axis_0, for_axis_1, ...]
```

Each axis slice uses `start:stop:step`, selecting indices from `start` up to `stop - 1` (for positive `step`) in increments of `step` (defaulting to `step = 1`).

- **Positive vs. negative steps:** `data[2:5:1]` on `[1, 2, 3, 4, 5, 6]` returns `[3, 4, 5]`. When `step < 0`, traversal moves backward, so `start` must exceed `stop`: `data[5:2:-1]` returns `[6, 5, 4]`, whereas `data[2:5:-1]` produces an empty array `[]`. `data[::-1]` reverses the entire 1D array to `[6, 5, 4, 3, 2, 1]`.
- **Rank preservation in 2D slicing:** Given a `(4, 2)` table of `[area, price]`, indexing a single column with an integer collapses the matrix to a 1D vector, whereas slicing a 1-element interval preserves the 2D column-matrix structure:

```python
table = np.array([[6.7, 9.1], [4.6, 5.9], [3.5, 4.6], [5.5, 6.7]])

areas_matrix = table[:, :1]  # shape: (4, 1) -> 2D matrix
prices_vector = table[:, 1]  # shape: (4,)   -> 1D vector
```

### 1.5 Reshaping, Element-Wise Roots, Axis Sums, and Stacking

- **Reshaping:** `data.reshape(2, 5)` or `np.reshape(data, (3, 2))` reinterprets the underlying row-major element sequence into a new compatible shape whose product of dimensions equals `data.size`.
- **Element-wise square root:** `np.sqrt(data)` computes $\sqrt{x_i}$ for every element.
- **Axis summation:** For a 2D array `data = [[1, 2], [3, 4]]`:
  - `np.sum(data)` sums all elements $\rightarrow 10$.
  - `np.sum(data, axis=0)` collapses rows (summing down columns) $\rightarrow [4, 6]$.
  - `np.sum(data, axis=1)` collapses columns (summing across rows) $\rightarrow [3, 7]$.
- **Concatenation:** `np.hstack((arr_1, arr_2))` joins arrays horizontally along columns (axis 1 for 2D, axis 0 for 1D), while `np.vstack((arr_1, arr_2))` stacks arrays vertically as rows.

---

## 2. Broadcasting

**Broadcasting** allows NumPy to perform arithmetic between arrays of different shapes without physically allocating duplicated copies in memory. Shapes are compared from **right to left** (trailing dimensions first); two dimensions are compatible if they are equal or one of them is `1` (or missing in the smaller-rank array).

1. **Vector and scalar:** Multiplying or subtracting a scalar `factor = 2` with `data = np.array([1, 2, 3])` virtually expands `2` to `[2, 2, 2]`:
   - `data * 2` $\rightarrow [2, 4, 6]$
   - `data - 2` $\rightarrow [-1, 0, 1]$
2. **Matrix and 1D row vector:** Adding $v = [1, 0, 1]$ (shape `(3,)`) to $X \in \mathbb{R}^{4 \times 3}$ virtually replicates $v$ across all 4 rows:

$$X + v = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \\ 7 & 8 & 9 \\ 10 & 11 & 12 \end{bmatrix} + \begin{bmatrix} 1 & 0 & 1 \end{bmatrix} = \begin{bmatrix} 2 & 2 & 4 \\ 5 & 5 & 7 \\ 8 & 8 & 10 \\ 11 & 11 & 13 \end{bmatrix}$$

---

## 3. Vector and Matrix Operations

Let $\mathbf{v}, \mathbf{u} \in \mathbb{R}^n$ be $n$-dimensional vectors and $A, B \in \mathbb{R}^{m \times n}$ be $m \times n$ real matrices.

### 3.1 Vector Operations

| Operation | Mathematical Formula | Pure Python / NumPy |
| :--- | :--- | :--- |
| **Vector addition** | $(\mathbf{v} + \mathbf{u})_i = v_i + u_i$ | `[v1 + v2 for v1, v2 in zip(v, u)]` · `x + y` / `np.add(x, y)` |
| **Vector subtraction** | $(\mathbf{v} - \mathbf{u})_i = v_i - u_i$ | `x - y` / `np.subtract(x, y)` |
| **Scalar multiplication** | $(\alpha \mathbf{u})_i = \alpha u_i$ | `factor * data` |
| **Euclidean ($L_2$) norm** | $\|\mathbf{u}\| = \sqrt{u_1^2 + \dots + u_n^2}$ | `np.linalg.norm(data)` (e.g., $\|[1, 2, 4, 2]\| = 5.0$) |
| **Dot (inner) product** | $\mathbf{v} \cdot \mathbf{u} = \sum_{i=1}^n v_i u_i$ | `sum(v1 * v2 for v1, v2 in zip(v, u))` · `v.dot(w)` / `np.dot(v, w)` |
| **Hadamard product** | $(\mathbf{v} \odot \mathbf{u})_i = v_i u_i$ | `[v1 * v2 for v1, v2 in zip(v, u)]` · `x * y` / `np.multiply(x, y)` |
| **Element-wise division** | $(\mathbf{x} \oslash \mathbf{y})_i = x_i / y_i$ | `x / y` or `np.divide(x, y)` (true) vs. `x // y` (floor) |

### 3.2 Matrix Operations

1. **Matrix Addition & Subtraction ($A \pm B$):** Requires identical shapes $m \times n$, computed entry-wise: $(A \pm B)_{ij} = a_{ij} \pm b_{ij}$.
2. **Matrix-Vector Multiplication ($C = A\mathbf{x}$):** For $A \in \mathbb{R}^{m \times n}$ and $\mathbf{x} \in \mathbb{R}^n$, the output $\mathbf{c} \in \mathbb{R}^m$ has entries:

$$c_i = \sum_{l=1}^{n} a_{il} x_l$$

In NumPy, for $X = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$ and $v = [1, 2]$:
- `X.dot(v)` treats `v` as a column vector $\rightarrow [5, 11]$.
- `v.dot(X)` treats `v` as a row vector $\rightarrow [7, 10]$.

3. **Matrix-Matrix Multiplication ($C = AB$):** Defined when the inner dimensions match ($A \in \mathbb{R}^{m \times n}$ and $B \in \mathbb{R}^{n \times k}$), producing $C \in \mathbb{R}^{m \times k}$:

$$c_{ij} = \sum_{l=1}^{n} a_{il} b_{lj}$$

Matrix multiplication is **not commutative** ($XY \neq YX$ in general):

$$X = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}, \quad Y = \begin{bmatrix} 2 & 3 \\ 2 & 1 \end{bmatrix} \implies XY = \begin{bmatrix} 6 & 5 \\ 14 & 13 \end{bmatrix}, \quad YX = \begin{bmatrix} 11 & 16 \\ 5 & 8 \end{bmatrix}$$

```python
def matrix_multiplication(
    matrix1: list[list[float]], matrix2: list[list[float]]
) -> list[list[float]]:
    """Multiply two compatible matrices in pure Python."""
    m, n = len(matrix1), len(matrix1[0])
    n2, k = len(matrix2), len(matrix2[0])
    if n != n2:
        raise ValueError(f"Incompatible shapes: ({m}, {n}) and ({n2}, {k})")
    result = [[0.0] * k for _ in range(m)]
    for i in range(m):
        for j in range(k):
            for p in range(n):
                result[i][j] += matrix1[i][p] * matrix2[p][j]
    return result
```

4. **Matrix Transpose ($A^T$):** Flips rows and columns so $(A^T)_{ji} = A_{ij}$, transforming $A \in \mathbb{R}^{m \times n}$ into $A^T \in \mathbb{R}^{n \times m}$ (`X.T` in NumPy).

---

## 4. Vectorizing Linear Regression (1-Sample SGD)

### 4.1 Motivation: Scaling Beyond One Feature

While a simple housing dataset maps a single feature (`area` $\to$ `price`) via $\hat{y} = w_1 x_1 + b$, real-world datasets contain many features:

- **Advertising Sales (3 features):** $\hat{y} = w_1 \cdot \text{TV} + w_2 \cdot \text{Radio} + w_3 \cdot \text{Newspaper} + b$
- **Boston Housing (13 features):** $\text{medv} = w_1 x_1 + \dots + w_{13} x_{13} + b$

Writing separate parameter variables and partial derivatives for every feature does not scale. By packing weights and bias into a single parameter vector $\boldsymbol{\theta}$ and prepending/appending a constant `1` to each feature vector $\mathbf{x}$, any number of features collapses into one dot product.

### 4.2 Scalar vs. Vectorized Formulation

Two equivalent packing conventions exist:
- **Bias-first (lecture slides):** $\mathbf{x} = [1, x_1, \dots, x_n]^T$, $\boldsymbol{\theta} = [b, w_1, \dots, w_n]^T$
- **Weight-first (practice notebook):** $\mathbf{x} = [x_1, \dots, x_n, 1]^T$, $\boldsymbol{\theta} = [w_1, \dots, w_n, b]^T$

In both conventions, the linear prediction is $\hat{y} = \boldsymbol{\theta}^T \mathbf{x} = \mathbf{x}^T \boldsymbol{\theta}$ and the squared error loss for one sample $(\mathbf{x}, y)$ is $L(\boldsymbol{\theta}) = (\hat{y} - y)^2$.

Applying the chain rule with respect to $\boldsymbol{\theta}$:

$$\nabla_{\boldsymbol{\theta}} L = L'_{\boldsymbol{\theta}} = \frac{\partial L}{\partial \hat{y}} \frac{\partial \hat{y}}{\partial \boldsymbol{\theta}} = 2(\hat{y} - y)\mathbf{x} = 2\mathbf{x}(\hat{y} - y)$$

| SGD Step | Scalar Formulation (1 Feature) | Vectorized Formulation ($n$ Features) |
| :--- | :--- | :--- |
| **1. Pick sample** | $(x, y)$ | $(\mathbf{x}, y)$ with augmented $1$ |
| **2. Forward pass** | $\hat{y} = wx + b$ | $\hat{y} = \boldsymbol{\theta}^T \mathbf{x} = \mathbf{x}^T \boldsymbol{\theta}$ (`x.dot(theta)`) |
| **3. Squared loss** | $L = (\hat{y} - y)^2$ | $L = (\hat{y} - y)^2$ |
| **4. Gradient** | $\frac{\partial L}{\partial w} = 2x(\hat{y}-y),\; \frac{\partial L}{\partial b} = 2(\hat{y}-y)$ | $\nabla_{\boldsymbol{\theta}} L = 2\mathbf{x}(\hat{y} - y)$ |
| **5. Parameter update** | $w \leftarrow w - \eta \frac{\partial L}{\partial w},\; b \leftarrow b - \eta \frac{\partial L}{\partial b}$ | $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta \nabla_{\boldsymbol{\theta}} L$ |

### 4.3 Analytical Numerical Trace (Sample 0)

Given the first sample in `data/data.csv` ($x_0 = 6.7$, $y_0 = 9.1$), initial weights $\boldsymbol{\theta}_0 = [w, b]^T = [-0.34, 0.04]^T$, and learning rate $\eta = 0.01$:

1. **Augmented input:** $\mathbf{x}_0 = [6.7, 1]^T$
2. **Prediction:** $\hat{y} = 6.7(-0.34) + 1(0.04) = -2.278 + 0.04 = -2.238$
3. **Squared loss:** $L = (-2.238 - 9.1)^2 = (-11.338)^2 = 128.550244$
4. **Gradient:** $\nabla_{\boldsymbol{\theta}} L = 2 [6.7, 1]^T (-11.338) = [-151.9292, -22.676]^T$
5. **Updated parameters:**

$$\boldsymbol{\theta}_1 = \begin{bmatrix} -0.34 \\ 0.04 \end{bmatrix} - 0.01 \begin{bmatrix} -151.9292 \\ -22.676 \end{bmatrix} = \begin{bmatrix} 1.179292 \\ 0.26676 \end{bmatrix}$$

### 4.4 Full Training Loop Implementation

```python
import numpy as np


def predict(x: np.ndarray, theta: np.ndarray) -> np.ndarray | float:
    """Compute vectorized linear prediction y_hat = x . theta."""
    return x.dot(theta)


def gradient(y_hat: np.ndarray | float, y: np.ndarray | float, x: np.ndarray) -> np.ndarray:
    """Compute squared-loss gradient 2 * x * (y_hat - y)."""
    return 2 * x * (y_hat - y)


def update_weight(theta: np.ndarray, lr: float, dtheta: np.ndarray) -> np.ndarray:
    """Apply one stochastic gradient descent parameter update."""
    return theta - lr * dtheta


raw = np.genfromtxt("data/data.csv", delimiter=",")
areas = raw[:, 0:1]
prices = raw[:, 1]
n_samples = areas.size

design_matrix = np.hstack([areas, np.ones((n_samples, 1))])
theta = np.array([-0.34, 0.04])
lr = 0.01
epochs = 10

for _ in range(epochs):
    for i in range(n_samples):
        x_i = design_matrix[i, :]
        y_i = prices[i : i + 1]
        y_hat = predict(x_i, theta)
        dtheta = gradient(y_hat, y_i, x_i)
        theta = update_weight(theta, lr, dtheta)

print("Trained theta [w, b]:", theta)  # [1.21260167, 0.22516769]
```

---

## Session Artifacts

- **Study Data:** [data/data.csv](data/data.csv) and [data/README.md](data/README.md)
- **Notebook 01:** [01_numpy_array_creation_and_slicing.ipynb](notebooks/01_numpy_array_creation_and_slicing.ipynb) — NumPy array creation, `dtype`/`shape`/`ndim`, reshaping, and 1D/2D slicing.
- **Notebook 02:** [02_one_sample_vectorized_linear_regression.ipynb](notebooks/02_one_sample_vectorized_linear_regression.ipynb) — Single-sample vectorized linear regression on `data/data.csv` with analytical trace, 10-epoch SGD training, and plots.

---

## References

- NumPy User Guide: <https://numpy.org/doc/stable/user/index.html>
- Mandal, S. *Chapter 2: Matrices — Section 2.1 Operations with Matrices*: <https://mandal.ku.edu/math290/m290NotesChap2.pdf>
- Deisenroth, M. P., Faisal, A. A., & Ong, C. S. *Mathematics for Machine Learning*, Chapter 2 (Linear Algebra).
