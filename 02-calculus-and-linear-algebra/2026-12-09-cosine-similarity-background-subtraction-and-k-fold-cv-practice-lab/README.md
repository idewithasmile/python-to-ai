# Cosine Similarity, Background Subtraction, and K-Fold CV Practice Lab

[Back to Module 02](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-09 · **Module:** 02 — Mathematics for Machine Learning (Calculus & Linear Algebra)  
**Format:** Textbook-grade study guide, geometric & algebraic vector derivations, cosine similarity invariance proofs, eigen-analysis walkthroughs, OpenCV background subtraction pipeline, Train/Validation/Test & $K$-Fold Cross-Validation lab, and three executable Jupyter notebooks

---

## Overview

Linear algebra and disciplined model validation form the backbone of modern machine learning workflows. This practice lab consolidates five interconnected themes from the 61-slide review deck and companion cross-validation lab:

1. **Vector Fundamentals & Matrix Operations:** Interpreting vectors geometrically (magnitude and direction) and algebraically (1D row or column arrays), computing Euclidean norms, interpreting dot products as orthogonal projections, multiplying matrices with vectors and matrices, and inverting $2 \times 2$ matrices via determinants.
2. **Cosine Similarity & Invariance Properties:** Measuring angular similarity between document or feature vectors independently of document length, verifying positive scale invariance ($\text{cs}(a\mathbf{x}, b\mathbf{y}) = \text{cs}(\mathbf{x}, \mathbf{y})$ for $ab > 0$) and translation non-invariance ($\text{cs}(\mathbf{x}, \mathbf{y}) \neq \text{cs}(\mathbf{x} + \mathbf{c}, \mathbf{y} + \mathbf{d})$).
3. **Eigenvectors, Eigenvalues & Orthogonality:** Understanding invariant directions under linear transformations ($A\mathbf{v} = \lambda \mathbf{v}$), interpreting negative eigenvalues as direction reversals along the same line, normalizing eigenvectors to unit length, and verifying orthogonal eigenvectors of symmetric matrices.
4. **Background Subtraction & Compositing:** Implementing a three-stage computer vision pipeline (`compute_difference`, `compute_binary_mask`, `replace_background`) to extract a foreground subject from a static green-screen background and composite it onto a new backdrop.
5. **Generalization Splits & $K$-Fold Cross-Validation:** Structuring Train/Validation/Test splits and 5-Fold Cross-Validation on `advertising.csv` with Batch Gradient Descent, comparing manual fold slicing against `sklearn.model_selection.KFold`, and avoiding data leakage during feature normalization.

---

## Learning outcomes

By the end of this session, you should be able to:

- Distinguish scalars from vectors, determine when two velocity or feature vectors are equal (same magnitude **and** direction), and compute vector norms, dot products, matrix products, and $2 \times 2$ inverses in NumPy.
- Interpret the dot product $\mathbf{a}^T \mathbf{v}$ geometrically as the signed length of the projection of $\mathbf{a}$ onto unit basis vector $\mathbf{v}$.
- Compute cosine similarity between text bag-of-words vectors and prove why cosine similarity is invariant to positive scalar multiplication but sensitive to vector translation.
- Verify whether a candidate vector $\mathbf{v}$ is an eigenvector of a square matrix $A$, compute its corresponding eigenvalue $\lambda$, normalize $\mathbf{v}$ to unit length, and confirm orthogonality ($\mathbf{v}_1 \cdot \mathbf{v}_2 = 0$) for symmetric matrices.
- Build a portable, Colab-free OpenCV/NumPy background subtraction and replacement pipeline using `../data/` fixtures.
- Implement 5-Fold Cross-Validation both from scratch and with `sklearn.model_selection.KFold` to evaluate Batch Gradient Descent models using Root Mean Squared Error (RMSE) without test-set leakage.

---

## Session Map

| Notebook | Focus | Key Implementations & Datasets |
| :--- | :--- | :--- |
| [01 · Vector Operations, Cosine Similarity & Eigenvalues](notebooks/01_vector_operations_cosine_similarity_and_eigenvalues.ipynb) | Slides 1–51 | `compute_vector_length`, `compute_dot_product`, `matrix_multi_vector`, `matrix_multi_matrix`, `inverse_matrix`, `compute_cosine`, scale/translation property proofs & geometry plot, `compute_eigenvalues_eigenvectors`, symmetric orthogonality checks |
| [02 · Background Subtraction & Replacement](notebooks/02_background_subtraction_and_replacement.ipynb) | Slides 52–55 | `compute_difference`, `compute_binary_mask`, `replace_background` on `background.png`, `StillImage.png`, and `FakeBackground.png`, plus threshold sensitivity analysis |
| [03 · K-Fold Cross-Validation on Advertising](notebooks/03_k_fold_cross_validation_on_advertising.ipynb) | Slides 56–61 + CV Lab | `mean_normalization`, `batch_gradient_descent`, `compute_rmse`, manual 5-fold CV vs. `KFold(n_splits=5)` on `advertising.csv`, loss curve, fold RMSE plot, and leak-free refitting on full `X_train` |

---

## 1. Vector Fundamentals & Linear Algebra Operations

### 1.1 Vectors vs. Scalars and Geometric Equality

A **scalar** is a single numerical quantity described solely by magnitude (e.g., speed $= 6\text{ knots}$, temperature $= 25^\circ\text{C}$). A **vector** is an ordered mathematical object possessing both **magnitude** (length) and **direction**.

In physical intuition, consider an airplane pointing due North while a crosswind blows from the North-West: from the ground, the plane appears to drift sideways because its resultant velocity vector is the **head-to-tail sum** of the plane's airspeed vector and the wind velocity vector ($\mathbf{v}_{\text{net}} = \mathbf{v}_{\text{plane}} + \mathbf{v}_{\text{wind}} = \mathbf{v}_{\text{wind}} + \mathbf{v}_{\text{plane}}$).

In linear algebra and NumPy, an $n$-dimensional vector is represented as a single-column matrix $\mathbf{v} \in \mathbb{R}^{n \times 1}$ (or single-row matrix $\mathbf{v}^T \in \mathbb{R}^{1 \times n}$):

$$\mathbf{v} = \begin{bmatrix} v_1 \\ v_2 \\ \vdots \\ v_n \end{bmatrix}, \qquad \text{e.g., } \mathbf{v} = \begin{bmatrix} 3 \\ 3 \end{bmatrix} \text{ or } \mathbf{v} = \begin{bmatrix} 2 \\ 4 \end{bmatrix}$$

#### Check Your Understanding: Velocity Vector Equality

Two vectors are equal **if and only if** both their magnitudes and their directions are identical ($1\text{ knot} = 1.852\text{ km/h}$):

| Case | Alice's Velocity | Bob's Velocity | Equal? | Reason |
| :---: | :--- | :--- | :---: | :--- |
| **(a)** | North at $6\text{ knots}$ | West at $6\text{ knots}$ | **No** | Same magnitude ($6$), different directions (North $\neq$ West) |
| **(b)** | West at $6\text{ knots}$ | West at $3\text{ knots}$ | **No** | Same direction (West), different magnitudes ($6 \neq 3$) |
| **(c)** | Northeast at $6\text{ knots}$ | South at $3\text{ knots}$ | **No** | Both magnitude and direction differ |
| **(d)** | Northeast at $6\text{ knots}$ | Southwest at $6\text{ knots}$ | **No** | Opposite directions ($\mathbf{v}_A = -\mathbf{v}_B$) |
| **(e)** | Northeast at $2\text{ knots}$ | Northeast at $2\text{ knots}$ | **Yes** | Identical magnitude ($2\text{ knots}$) and direction (Northeast) |

---

### 1.2 Length (Euclidean Norm) of a Vector

For $\mathbf{v} = [v_1, v_2, \dots, v_n]^T \in \mathbb{R}^n$, the Euclidean ($L_2$) length is:

$$\|\mathbf{v}\| = \sqrt{v_1^2 + v_2^2 + \dots + v_n^2} = \sqrt{\sum_{i=1}^n v_i^2}$$

```python
import numpy as np


def compute_vector_length(vector: np.ndarray) -> float:
    """Compute the Euclidean (L2) norm of a 1D vector."""
    return float(np.linalg.norm(vector))
```

---

### 1.3 Dot Product and Geometric Projections

Given $\mathbf{v}, \mathbf{u} \in \mathbb{R}^n$, the **dot product** (inner product) is:

$$\mathbf{v} \cdot \mathbf{u} = \mathbf{v}^T \mathbf{u} = \sum_{i=1}^n v_i u_i = v_1 u_1 + v_2 u_2 + \dots + v_n u_n$$

Geometrically, taking the dot product of $\mathbf{a} = [a_1, a_2]^T$ with a **unit basis vector** yields the signed length of the orthogonal projection of $\mathbf{a}$ onto that axis:

- **Standard basis** $\mathbf{x}_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix}, \; \mathbf{x}_2 = \begin{bmatrix} 0 \\ 1 \end{bmatrix}$:
  $$p_1 = \mathbf{a}^T \mathbf{x}_1 = \begin{bmatrix} a_1 & a_2 \end{bmatrix} \begin{bmatrix} 1 \\ 0 \end{bmatrix} = a_1, \qquad p_2 = \mathbf{a}^T \mathbf{x}_2 = \begin{bmatrix} a_1 & a_2 \end{bmatrix} \begin{bmatrix} 0 \\ 1 \end{bmatrix} = a_2$$
- **Rotated orthonormal basis** $\mathbf{v}_1 = \begin{bmatrix} v_{1,1} \\ v_{1,2} \end{bmatrix}, \; \mathbf{v}_2 = \begin{bmatrix} v_{2,1} \\ v_{2,2} \end{bmatrix}$:
  $$q_1 = \mathbf{a}^T \mathbf{v}_1 = a_1 v_{1,1} + a_2 v_{1,2}, \qquad q_2 = \mathbf{a}^T \mathbf{v}_2 = a_1 v_{2,1} + a_2 v_{2,2}$$

```python
def compute_dot_product(vector1: np.ndarray, vector2: np.ndarray) -> float:
    """Compute the inner (dot) product of two vectors."""
    return float(np.dot(vector1, vector2))
```

---

### 1.4 Matrix-Vector and Matrix-Matrix Multiplication

- **Matrix-Vector Multiplication:** For $A \in \mathbb{R}^{m \times n}$ and $\mathbf{v} \in \mathbb{R}^n$, the product $\mathbf{c} = A\mathbf{v} \in \mathbb{R}^m$ has $i$-th entry $c_i = \sum_{j=1}^n a_{ij} v_j$:
  $$\mathbf{c} = A\mathbf{v} = \begin{bmatrix} a_{11} v_1 + \dots + a_{1n} v_n \\ \vdots \\ a_{m1} v_1 + \dots + a_{mn} v_n \end{bmatrix} \in \mathbb{R}^m$$
- **Matrix-Matrix Multiplication:** For $A \in \mathbb{R}^{m \times n}$ and $B \in \mathbb{R}^{n \times k}$, the product $C = AB \in \mathbb{R}^{m \times k}$ has $(i, j)$ entry $c_{ij} = \sum_{r=1}^n a_{ir} b_{rj}$.

```python
def matrix_multi_vector(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Multiply matrix A (m, n) by vector v (n,)."""
    return np.dot(matrix, vector)


def matrix_multi_matrix(matrix1: np.ndarray, matrix2: np.ndarray) -> np.ndarray:
    """Multiply matrix A (m, n) by matrix B (n, k)."""
    return np.dot(matrix1, matrix2)
```

---

### 1.5 $2 \times 2$ Matrix Inverse

For a $2 \times 2$ matrix $A = \begin{bmatrix} a & b \\ c & d \end{bmatrix} \in \mathbb{R}^{2 \times 2}$, its determinant is:

$$\det(A) = ad - bc$$

If $\det(A) \neq 0$, then $A$ is **invertible** (non-singular) and its inverse $A^{-1}$ satisfies $A A^{-1} = A^{-1} A = I_2$:

$$A^{-1} = \frac{1}{\det(A)} \begin{bmatrix} d & -b \\ -c & a \end{bmatrix} = \frac{1}{ad - bc} \begin{bmatrix} d & -b \\ -c & a \end{bmatrix}$$

```python
def inverse_matrix(matrix: np.ndarray) -> np.ndarray:
    """Compute the inverse of a square invertible matrix."""
    return np.linalg.inv(matrix)
```

---

## 2. Cosine Similarity & Geometric Properties

### 2.1 Definition and Angle Interpretation

**Cosine similarity** ($\text{cs}$) measures how aligned two non-zero vectors $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$ are in direction, independent of their Euclidean lengths:

$$\text{cs}(\mathbf{x}, \mathbf{y}) = \cos(\theta) = \frac{\mathbf{x} \cdot \mathbf{y}}{\|\mathbf{x}\| \|\mathbf{y}\|} = \frac{\sum_{i=1}^n x_i y_i}{\sqrt{\sum_{i=1}^n x_i^2}\sqrt{\sum_{i=1}^n y_i^2}} \in [-1, 1]$$

| Angle $\theta$ | $\cos(\theta)$ | Geometric Relationship |
| :---: | :---: | :--- |
| $\theta \approx 0^\circ$ | $\approx +1$ | **Similar vectors** (pointing in nearly the same direction) |
| $\theta = 90^\circ$ | $0$ | **Orthogonal vectors** (no directional overlap / perpendicular) |
| $\theta \approx 180^\circ$ | $\approx -1$ | **Opposite vectors** (pointing in opposite directions) |

### 2.2 Bag-of-Words Text Similarity Examples

Representing short text snippets over a shared vocabulary produces frequency vectors whose angle reflects word-proportion similarity rather than raw word count:

| Text $A$ | Text $B$ | Vocabulary | $\mathbf{x}$ | $\mathbf{y}$ | $\text{cs}(\mathbf{x}, \mathbf{y})$ | Angle $\theta$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `"Hi, Vinh"` | `"Hi"` | `[Hi, Vinh]` | $[1, 1]^T$ | $[1, 0]^T$ | $\frac{1}{\sqrt{2}\cdot 1} \approx 0.7071$ | $45^\circ$ |
| `"Hi, Vinh"` | `"Hi, hi, hi"` | `[Hi, Vinh]` | $[1, 1]^T$ | $[3, 0]^T$ | $\frac{3}{\sqrt{2}\cdot 3} \approx 0.7071$ | $45^\circ$ |
| `"Hi, Vinh"` | `"Hi, Vinh"` | `[Hi, Vinh]` | $[1, 1]^T$ | $[1, 1]^T$ | $\frac{2}{2} = 1.0000$ | $0^\circ$ |
| `"Hi"` | `"Vinh"` | `[Hi, Vinh]` | $[1, 0]^T$ | $[0, 1]^T$ | $\frac{0}{1} = 0.0000$ | $90^\circ$ |
| `"I like to go to gym"` | `"I like to go to school"` | `[I, like, to_1, go, to_2, school, gym]` | $[1,1,1,1,1,0,1]^T$ | $[1,1,1,1,1,1,0]^T$ | $\frac{5}{\sqrt{6}\sqrt{6}} = \frac{5}{6} \approx 0.8333$ | $33.56^\circ$ |

Notice the second row: repeating `"Hi"` three times scales $\mathbf{y}$ from $[1, 0]^T$ to $[3, 0]^T$, changing its length from $1$ to $3$ while leaving the angle at $45^\circ$ and cosine similarity unchanged at $0.7071$.

### 2.3 Algebraic Properties of Cosine Similarity

#### Property 1: Positive Scale Invariance

For scalars $a, b$ with $ab > 0$ (both positive or both negative):

$$\text{cs}(a\mathbf{x}, b\mathbf{y}) = \frac{(a\mathbf{x}) \cdot (b\mathbf{y})}{\|a\mathbf{x}\|\|b\mathbf{y}\|} = \frac{ab \sum_{i=1}^n x_i y_i}{\sqrt{a^2 \sum_{i=1}^n x_i^2}\sqrt{b^2 \sum_{i=1}^n y_i^2}} = \frac{ab}{|a||b|} \frac{\sum_{i=1}^n x_i y_i}{\sqrt{\sum_{i=1}^n x_i^2}\sqrt{\sum_{i=1}^n y_i^2}} = \text{cs}(\mathbf{x}, \mathbf{y})$$

**Numerical verification:** Let $\mathbf{x} = [2, 3]^T$ and $\mathbf{y} = [4, 2]^T$, and scale to $\mathbf{u} = 3\mathbf{x} = [6, 9]^T$ and $\mathbf{v} = 2\mathbf{y} = [8, 4]^T$:

$$\text{cs}(\mathbf{x}, \mathbf{y}) = \frac{2(4) + 3(2)}{\sqrt{13}\sqrt{20}} = \frac{14}{\sqrt{260}} \approx 0.8682, \qquad \text{cs}(\mathbf{u}, \mathbf{v}) = \frac{6(8) + 9(4)}{\sqrt{117}\sqrt{80}} = \frac{84}{\sqrt{9360}} = \frac{14}{\sqrt{260}} \approx 0.8682$$

#### Property 2: Translation Non-Invariance

Adding constant offset vectors shifts the angle relative to the origin, so in general:

$$\text{cs}(\mathbf{x}, \mathbf{y}) \neq \text{cs}(\mathbf{x} + \mathbf{c}, \mathbf{y} + \mathbf{d})$$

For example, translating $\mathbf{x} = [2, 3]^T$ by $\mathbf{c} = [4, 4]^T$ gives $\mathbf{u} = [6, 7]^T$, and translating $\mathbf{y} = [4, 2]^T$ by $\mathbf{d} = [3, 3]^T$ gives $\mathbf{v} = [7, 5]^T$:

$$\text{cs}(\mathbf{u}, \mathbf{v}) = \frac{6(7) + 7(5)}{\sqrt{85}\sqrt{74}} = \frac{77}{\sqrt{6290}} \approx 0.9709 \neq 0.8682$$

```python
def compute_cosine(v1: np.ndarray, v2: np.ndarray) -> float:
    """Compute the cosine similarity between two non-zero vectors."""
    return compute_dot_product(v1, v2) / (compute_vector_length(v1) * compute_vector_length(v2))
```

---

## 3. Eigenvectors, Eigenvalues, and Orthogonality

### 3.1 Core Equation and Geometric Meaning

For a square matrix $A \in \mathbb{R}^{n \times n}$, a non-zero vector $\mathbf{v} \in \mathbb{R}^n$ is an **eigenvector** of $A$ with **eigenvalue** $\lambda \in \mathbb{R}$ (or $\mathbb{C}$) if:

$$A\mathbf{v} = \lambda \mathbf{v} \iff (A - \lambda I)\mathbf{v} = \mathbf{0}$$

Since $\mathbf{v} \neq \mathbf{0}$, $(A - \lambda I)$ must be singular, giving the **characteristic equation**:

$$\det(A - \lambda I) = 0$$

Geometrically, multiplying an eigenvector $\mathbf{v}$ by $A$ **never rotates $\mathbf{v}$ off its span line**: it only stretches ($\lambda > 1$), shrinks ($0 < \lambda < 1$), or reverses ($\lambda < 0$) the vector along the same line. An $n \times n$ matrix has up to $n$ eigenvalues (counted with multiplicity).

### 3.2 Step-by-Step Verification Examples

Consider $A = \begin{bmatrix} 1 & 2 \\ 1 & 0 \end{bmatrix}$:

1. **Non-eigenvector test** ($\mathbf{v} = [2, 2]^T$):
   $$A\mathbf{v} = \begin{bmatrix} 1 & 2 \\ 1 & 0 \end{bmatrix} \begin{bmatrix} 2 \\ 2 \end{bmatrix} = \begin{bmatrix} 6 \\ 2 \end{bmatrix} \neq \lambda \begin{bmatrix} 2 \\ 2 \end{bmatrix}$$
   The ratio of components changed from $2:2$ to $6:2$, so $[2, 2]^T$ is **not** an eigenvector of $A$.

2. **First eigenvector** ($\mathbf{v}_1 = [2, 1]^T$):
   $$A\mathbf{v}_1 = \begin{bmatrix} 1 & 2 \\ 1 & 0 \end{bmatrix} \begin{bmatrix} 2 \\ 1 \end{bmatrix} = \begin{bmatrix} 4 \\ 2 \end{bmatrix} = 2 \begin{bmatrix} 2 \\ 1 \end{bmatrix} \implies \lambda_1 = 2$$
   Any nonzero scalar multiple—such as $[3, 1.5]^T$ or $[6, 3]^T$—points along the same line and is also an eigenvector for $\lambda_1 = 2$.

3. **Second eigenvector & negative eigenvalue** ($\mathbf{v}_2 = [-3, 3]^T$):
   $$A\mathbf{v}_2 = \begin{bmatrix} 1 & 2 \\ 1 & 0 \end{bmatrix} \begin{bmatrix} -3 \\ 3 \end{bmatrix} = \begin{bmatrix} 3 \\ -3 \end{bmatrix} = (-1) \begin{bmatrix} -3 \\ 3 \end{bmatrix} \implies \lambda_2 = -1$$
   The negative eigenvalue $\lambda_2 = -1$ reverses the vector's direction while keeping it on the same 1D subspace.

### 3.3 Unit-Length Normalization

Because any nonzero scalar multiple of an eigenvector is still an eigenvector, libraries normalize eigenvectors to **unit length** ($\|\hat{\mathbf{v}}\| = 1$):

$$\hat{\mathbf{v}} = \frac{\mathbf{v}}{\|\mathbf{v}\|}, \qquad \hat{v}_i = \frac{v_i}{\sqrt{\sum_{j=1}^n v_j^2}}$$

For $\mathbf{v}_1 = [2, 1]^T$, $\|\mathbf{v}_1\| = \sqrt{2^2 + 1^2} = \sqrt{5}$, so the unit eigenvector is $\hat{\mathbf{v}}_1 = \begin{bmatrix} 2/\sqrt{5} \\ 1/\sqrt{5} \end{bmatrix}$ with $(2/\sqrt{5})^2 + (1/\sqrt{5})^2 = \frac{4}{5} + \frac{1}{5} = 1$.

### 3.4 Orthogonality for Symmetric Matrices

By the **Spectral Theorem**, eigenvectors corresponding to distinct eigenvalues of a real **symmetric** matrix ($A = A^T$) are mutually orthogonal ($\mathbf{v}_1 \cdot \mathbf{v}_2 = 0$, i.e., $90^\circ$ apart). For example, with $A_{\text{sym}} = \begin{bmatrix} 1 & 2 \\ 2 & 1 \end{bmatrix}$:

- $\mathbf{v}_1 = \begin{bmatrix} 3 \\ 3 \end{bmatrix} \implies A_{\text{sym}} \mathbf{v}_1 = \begin{bmatrix} 9 \\ 9 \end{bmatrix} = 3 \mathbf{v}_1 \quad (\lambda_1 = 3)$
- $\mathbf{v}_2 = \begin{bmatrix} -3 \\ 3 \end{bmatrix} \implies A_{\text{sym}} \mathbf{v}_2 = \begin{bmatrix} 3 \\ -3 \end{bmatrix} = (-1)\mathbf{v}_2 \quad (\lambda_2 = -1)$
- Dot product: $\mathbf{v}_1 \cdot \mathbf{v}_2 = 3(-3) + 3(3) = 0$.

```python
def compute_eigenvalues_eigenvectors(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute eigenvalues and unit-length column eigenvectors of a square matrix."""
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    return eigenvalues, eigenvectors
```

---

## 4. Background Subtraction and Compositing

Green-screen background replacement extracts a moving or foreground subject from a known static backdrop (`background.png`, $B_1$) inside an observed frame (`StillImage.png`, $I$) and pastes it onto a target backdrop (`FakeBackground.png`, $B_2$):

```mermaid
flowchart LR
    B1["Background 1 (640x480)"] --> D["compute_difference: |I - B1|"]
    I["Observed Image (640x480)"] --> D
    D --> M["compute_binary_mask (threshold tau = 15)"]
    M --> R["replace_background: where(mask == 255, I, B2)"]
    B2["Background 2 (640x480)"] --> R
```

### Pipeline Stages

1. **Resize all three frames** to a common `(640, 480)` (`(width, height)`) resolution with `cv2.resize`.
2. **`compute_difference(bg_img, input_img)`:** Compute the per-pixel absolute intensity difference and average across the 3 BGR color channels to obtain a single-channel grayscale difference image $D \in [0, 255]^{480 \times 640}$.
3. **`compute_binary_mask(difference_single_channel, threshold=15)`:** Apply binary thresholding (`np.where(difference_single_channel >= threshold, 255, 0)`) so static background pixels map to `0` and foreground subject pixels map to `255`.
4. **`replace_background(bg1_image, bg2_image, ob_image)`:** Expand the 2D mask to 3 channels and composite via `np.where(mask == 255, ob_image, bg2_image)`.

> **Portability note:** Never import `google.colab.patches.cv2_imshow` in local scripts or notebooks. Convert BGR images to RGB with `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` and display them with `matplotlib.pyplot.imshow`.

---

## 5. Model Evaluation & $K$-Fold Cross-Validation

### 5.1 Train / Validation / Test Workflow

Evaluating a model solely on training data measures memorization, not generalization. A standard three-way split separates responsibilities:

- **Training Set** (e.g., $60\%\text{--}80\%$): Fits model parameters $\boldsymbol{\theta}$.
- **Validation Set** (e.g., $10\%\text{--}20\%$): Tunes hyperparameters (learning rate $\eta$, epochs, regularization) and selects the best model configuration.
- **Test Set** (e.g., $10\%\text{--}20\%$): Held strictly unseen until final evaluation to confirm generalization performance.

### 5.2 $K$-Fold Cross-Validation Protocol

When the dataset is modest (such as `advertising.csv` with $N = 200$ rows), carving out a fixed validation set reduces the number of training samples and makes validation metrics sensitive to one lucky or unlucky split. **$K$-Fold Cross-Validation** solves this by partitioning the training pool (`X_train`, $80\% = 160$ rows) into $K$ equal folds ($K = 5$, $32$ rows each):

1. Hold out a test set (`X_test`, $20\% = 40$ rows) with a fixed seed (`random_state=42`).
2. Partition `X_train` into $K = 5$ folds.
3. For each split $k \in \{1, \dots, 5\}$:
   - Train Batch Gradient Descent (`n_epochs=1000`, `learning_rate=0.01`) on the $K - 1 = 4$ training folds ($128$ samples).
   - Evaluate **Root Mean Squared Error (RMSE)** on the held-out validation fold ($32$ samples):
     $$\text{RMSE}(\boldsymbol{\theta}, X_{\text{val}}, \mathbf{y}_{\text{val}}) = \sqrt{\frac{1}{n_{\text{val}}} \sum_{i=1}^{n_{\text{val}}} \left(y_i - \mathbf{x}_i^T \boldsymbol{\theta}\right)^2}$$
4. Use the fold scores (mean $\pm$ std RMSE) to select hyperparameters, **retrain** the chosen configuration on the full `X_train` ($160$ samples), and evaluate **once** on `X_test`.

### 5.3 Reference Fold Metrics on `advertising.csv`

Using `mean_normalization` and Batch Gradient Descent (`n_epochs=1000`, `lr=0.01`, `random_state=42` 80/20 split), manual fold slicing and `sklearn.model_selection.KFold(n_splits=5)` produce identical fold RMSEs (ordered from the end or start of `X_train`):

| `KFold` Index | Manual Split | Train / Val Shapes | Fold Validation RMSE |
| :---: | :---: | :---: | :---: |
| `Fold 0` | `CV 5` | `(128, 4)` / `(32, 4)` | `2.7213` |
| `Fold 1` | `CV 4` | `(128, 4)` / `(32, 4)` | `2.5059` |
| `Fold 2` | `CV 3` | `(128, 4)` / `(32, 4)` | `2.7882` |
| `Fold 3` | `CV 2` | `(128, 4)` / `(32, 4)` | `2.6710` |
| `Fold 4` | `CV 1` | `(128, 4)` / `(32, 4)` | `2.8818` |

> **Engineering Best Practice (Avoiding Normalization Leakage & Global State):**
> In the original lecture snippet, two subtleties appear: (1) `batch_gradient_descent` referenced a global `N = 200` instead of `X_b.shape[0]` ($128$ inside each fold), effectively scaling the step size by $128 / 200 = 0.64$; and (2) `mean_normalization(X)` used statistics from all $200$ rows before `train_test_split`. In Notebook 03, we reproduce the exact baseline numbers first and then demonstrate the leak-free, self-contained pipeline (`X_b.shape[0]` inside BGD + normalization fitted strictly on `X_train` + full-train refitting before evaluating `X_test`).

---

## References

- **Course Slide Deck:** Linear Algebra and Applications — Vector Fundamentals, Cosine Similarity, Eigenvectors/Eigenvalues, Background Subtraction, and $K$-Fold Cross-Validation.
- **Deisenroth, M. P., Faisal, A. A., & Ong, C. S.** *Mathematics for Machine Learning* — Chapters 2–4 (Linear Algebra, Analytic Geometry, Matrix Decompositions).
- **Scikit-learn Documentation:** `train_test_split` and `KFold` cross-validation iterators (<https://scikit-learn.org/stable/modules/cross_validation.html>).
- **NumPy Linear Algebra:** `numpy.linalg.norm`, `numpy.linalg.inv`, and `numpy.linalg.eig` (<https://numpy.org/doc/stable/reference/routines.linalg.html>).
