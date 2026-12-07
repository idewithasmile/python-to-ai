# Cosine Similarity and Decomposition

[Back to Module 02](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-07 · **Module:** 02 — Mathematics for Machine Learning (Calculus & Linear Algebra)  
**Format:** Textbook-grade study guide covering matrix inversion, Gauss-Jordan elimination, matrix differentiation, closed-form least squares estimation, dot products and cosine similarity, image matching and retrieval (synthetic noise, traffic signs, and stereo views), eigenvalues and eigenvectors, and Singular Value Decomposition (SVD) for low-rank matrix approximation and image compression, supported by six executable Jupyter notebooks.

---

## Overview

Many core algorithms in machine learning and computer vision—from fitting a linear regression line to retrieving matching images or compressing high-resolution matrices—reduce to solving systems of linear equations, measuring vector alignment, and factoring matrices into structured orthogonal components.

When an overdetermined system $A\mathbf{x} = \mathbf{y}$ has no exact solution, **least squares estimation** projects $\mathbf{y}$ onto the column space of $A$ by solving the normal equations $(A^T A)\mathbf{x} = A^T\mathbf{y}$, which requires $A^T A$ to be symmetric and invertible. When comparing high-dimensional feature vectors or image patches, **cosine similarity** measures angular alignment independently of positive magnitude scaling, revealing both why it outperforms pixelwise $L_1$ distance under lighting changes and where raw pixel comparisons break down under spatial shifts or brightness clipping. Finally, **eigendecomposition** and **Singular Value Decomposition (SVD)** expose the principal directions and energy spectrum of any matrix, enabling optimal rank-$k$ compression under the Eckart–Young–Mirsky theorem.

This session develops these topics across six connected sections:

1. **Vector Norms, Matrix Differentiation, and Matrix Inversion:** Euclidean distance, unit vectors, vector-matrix calculus identities, $2 \times 2$ determinants, Gauss-Jordan elimination $[A \mid I_n] \to [I_n \mid A^{-1}]$, and invertibility conditions for $A^T A$.
2. **Least Squares Estimation:** Deriving the normal equations $\mathbf{x} = (A^T A)^{-1} A^T\mathbf{y}$ from the quadratic objective $\|A\mathbf{x} - \mathbf{b}\|_2^2$, verifying linear independence of columns, and comparing manual matrix inversion against `np.linalg.lstsq`.
3. **Dot Product, Projections, and Cosine Similarity:** Linking the algebraic inner product $\mathbf{x} \cdot \mathbf{y} = \sum_i x_i y_i$ with geometric projection $\|\mathbf{x}\|_2 \|\mathbf{y}\|_2 \cos\alpha$, and proving positive scale invariance alongside shift non-invariance.
4. **Applications to Image Matching & Retrieval:** Evaluating synthetic noise vectors (`np.clip` saturation effects), traffic sign matching (`sign1.png`, `sign2.png`, `sign3.png`), stereo pair matching (`query.png`, `data1.png`, `data2.png`), and the failure modes of $L_1$, $L_2$, and cosine similarity on raw pixels versus learned embeddings.
5. **Eigenvalues and Eigenvectors:** Solving $A\mathbf{v} = \lambda\mathbf{v}$ via the characteristic polynomial $\det(A - \lambda I) = 0$ and normalizing eigenvectors to unit length.
6. **Singular Value Decomposition (SVD):** Factoring $A = U \Sigma V^T$ for arbitrary $m \times n$ matrices, quantifying Frobenius reconstruction error for truncated rank-$k$ approximations, and compressing `query.png` across ranks $k \in \{370, 300, 200, 100, 50, 30, 10\}$.

---

## Learning outcomes

By the end of this session, you should be able to:

- Compute $2 \times 2$ determinants and inverses by hand, and invert general $n \times n$ matrices using Gauss-Jordan elimination on $[A \mid I_n]$ and `np.linalg.inv`.
- Apply core matrix/vector calculus identities ($\frac{\partial (A\mathbf{x})}{\partial \mathbf{x}}$ and $\frac{\partial (\mathbf{x}^T A \mathbf{x})}{\partial \mathbf{x}}$) to derive the least squares normal equations $\mathbf{x} = (A^T A)^{-1} A^T\mathbf{y}$.
- Explain why $A^T A$ is symmetric and invertible if and only if the columns of $A$ are linearly independent, and explain why `np.linalg.lstsq` is numerically preferred over explicit inversion of $A^T A$.
- Compute dot products algebraically and geometrically, interpret $\mathbf{a}^T \mathbf{v}$ as a signed projection length, and evaluate cosine similarity $\mathrm{cs}(\mathbf{x}, \mathbf{y})$.
- Prove that cosine similarity is invariant to positive scalar multiplication ($\mathrm{cs}(a\mathbf{x}, b\mathbf{y}) = \mathrm{cs}(\mathbf{x}, \mathbf{y})$ for $ab > 0$) yet sensitive to additive offsets ($\mathrm{cs}(\mathbf{x}, \mathbf{y}) \neq \mathrm{cs}(\mathbf{x} + \mathbf{c}, \mathbf{y} + \mathbf{d})$) and intensity clipping.
- Contrast pixelwise $L_1$ distance (including `uint8` wrap-around bugs) against cosine similarity on traffic sign (`sign1.png`, `sign2.png`, `sign3.png`) and stereo (`query.png`, `data1.png`, `data2.png`) image pairs.
- Compute eigenvalues and unit-normalized eigenvectors of a square matrix using $\det(A - \lambda I) = 0$ and `np.linalg.eig`.
- Perform full and truncated rank-$k$ SVD ($A_k = U_k \Sigma_k V_k^T$), verify the Frobenius approximation error $\|A - A_k\|_F = \sqrt{\sum_{i=k+1}^r \sigma_i^2}$, and apply SVD to image compression.

---

## Session Map

```mermaid
flowchart TD
    subgraph S1["1. Inversion & Least Squares"]
        A["Det & Gauss-Jordan [A | I]"] --> B["Matrix Inverse A^-1"]
        C["Matrix Calculus d(x^T A x)/dx"] --> D["Normal Equations (A^T A)x = A^T y"]
        B --> D
    end

    subgraph S2["2. Cosine Similarity & Retrieval"]
        E["Dot Product & Projection"] --> F["Cosine Similarity cs(x, y)"]
        F --> G["Scale Invariance vs. Shift & Clipping"]
        G --> H["Traffic Signs & Stereo Matching"]
    end

    subgraph S3["3. Matrix Decomposition"]
        I["Square A: Av = lambda v"] --> J["Eigenvalues & Eigenvectors"]
        K["Rectangular A = U Sigma V^T"] --> L["Truncated SVD Rank-k Compression"]
        J --> K
    end

    S1 --> S2 --> S3
```

| Notebook | Focus | Key Topics & Implementations |
| :--- | :--- | :--- |
| [01 · Matrix Inversion and Determinants](notebooks/01_matrix_inversion_and_determinants.ipynb) | Invertibility and `np.linalg.inv` | $2 \times 2$ determinant rule, $A A^{-1} = A^{-1} A = I$, Gauss-Jordan $3 \times 3$ verification, and singular matrix checks ($\det(A^T A) = 0$) |
| [02 · Least Squares Estimation](notebooks/02_least_squares_estimation.ipynb) | Closed-form linear regression | Step-by-step normal equations $(A^T A)^{-1} A^T \mathbf{y}$ on house price data, `np.linalg.lstsq`, residual error, and fitted line plot |
| [03 · Dot Product and Cosine Similarity](notebooks/03_dot_product_and_cosine_similarity.ipynb) | Inner products and synthetic image similarity | Algebraic vs. geometric dot product, scale invariance vs. additive shift sensitivity, synthetic noise images, and `np.clip` saturation effects |
| [04 · Traffic Sign Similarity Matching](notebooks/04_traffic_sign_similarity_matching.ipynb) | Application 2: Traffic signs | Comparing `sign1.png`, `sign2.png`, and `sign3.png` under lighting variation using float-safe $L_1$ error (`uint8` pitfall) and cosine similarity |
| [05 · Stereo Image Matching](notebooks/05_stereo_image_matching.ipynb) | Application 3: Stereo views & limitations | Comparing `query.png`, `data1.png`, and `data2.png` to show why pixelwise $L_1$ fails under parallax shift while cosine similarity identifies the matching aloe view |
| [06 · Eigenvalues, Eigenvectors, and SVD](notebooks/06_eigenvalues_eigenvectors_and_svd.ipynb) | Matrix decomposition & compression | Characteristic polynomial & `np.linalg.eig` verification, $4 \times 3$ SVD reconstruction errors, and rank-$k$ image compression on `query.png` |

---

## 1. Distance, Matrix Calculus, and Matrix Inversion

### 1.1 Euclidean Distance and Unit Vectors

For two vectors $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$, the Euclidean ($L_2$) norm and distance are:

$$
\|\mathbf{x}\|_2 = \sqrt{\mathbf{x} \cdot \mathbf{x}} = \sqrt{\sum_{i=1}^n x_i^2}, \qquad \mathrm{dist}(\mathbf{x}, \mathbf{y}) = \|\mathbf{y} - \mathbf{x}\|_2.
$$

A **unit vector** satisfies $\|\mathbf{u}\|_2 = 1$. For any nonzero vector $\mathbf{x} \in \mathbb{R}^n$, dividing by its length normalizes it onto the unit hypersphere without changing its direction:

$$
\mathbf{u} = \frac{\mathbf{x}}{\|\mathbf{x}\|_2}.
$$

For example, given $\mathbf{x} = [3, 4]^T$, $\|\mathbf{x}\|_2 = \sqrt{3^2 + 4^2} = 5$, so the unit vector in the direction of $\mathbf{x}$ is $\mathbf{u} = \frac{1}{5}[3, 4]^T = [3/5, 4/5]^T$.

### 1.2 Matrix Manipulation and Vector Derivatives

Simplifying matrix expressions before differentiating relies on standard transpose and distributivity rules (for bold capital matrices $\mathbf{A}, \mathbf{B}, \mathbf{C}$ and bold lowercase column vectors $\mathbf{a}, \mathbf{b}, \mathbf{c}$):

| Identity | Property |
| :--- | :--- |
| $(\mathbf{AB})^T = \mathbf{B}^T \mathbf{A}^T$ | Transpose reverses multiplication order |
| $(\mathbf{a}^T \mathbf{B} \mathbf{c})^T = \mathbf{c}^T \mathbf{B}^T \mathbf{a}$ | Generalized reversal rule |
| $\mathbf{a}^T \mathbf{b} = \mathbf{b}^T \mathbf{a}$ | Inner product is a scalar, equal to its own transpose |
| $(\mathbf{A} + \mathbf{B})\mathbf{C} = \mathbf{AC} + \mathbf{BC}$ | Matrix multiplication distributes over addition |
| $\mathbf{AB} \neq \mathbf{BA}$ | Matrix multiplication is non-commutative in general |

Using denominator layout (matching the shape of the differentiated vector), the core vector derivatives mirror familiar scalar rules:

| Scalar Function $f(x)$ | Scalar Derivative $\frac{df}{dx}$ | Vector Function $f(\mathbf{x})$ | Vector Gradient $\frac{\partial f}{\partial \mathbf{x}}$ |
| :--- | :---: | :--- | :---: |
| $bx$ | $b$ | $\mathbf{x}^T \mathbf{b} = \mathbf{b}^T \mathbf{x}$ | $\mathbf{b}$ |
| $x^2$ | $2x$ | $\mathbf{x}^T \mathbf{x}$ | $2\mathbf{x}$ |
| $bx^2$ | $2bx$ | $\mathbf{x}^T \mathbf{B} \mathbf{x}$ (with $\mathbf{B} = \mathbf{B}^T$) | $2\mathbf{B}\mathbf{x}$ |

And for a linear vector-valued map $\mathbf{y} = A\mathbf{x}$ with $A \in \mathbb{R}^{m \times n}$, $\mathbf{x} \in \mathbb{R}^n$, and $\mathbf{y} \in \mathbb{R}^m$, the Jacobian is $\frac{\partial \mathbf{y}}{\partial \mathbf{x}} = A$ (or $A^T$ under denominator-layout conventions).

Expanding the squared $L_2$ residual $\|A\mathbf{x} - \mathbf{b}\|_2^2$ demonstrates these rules in action:

$$
\|A\mathbf{x} - \mathbf{b}\|_2^2 = (A\mathbf{x} - \mathbf{b})^T(A\mathbf{x} - \mathbf{b}) = \mathbf{x}^T A^T A \mathbf{x} - 2\mathbf{x}^T A^T \mathbf{b} + \mathbf{b}^T \mathbf{b}.
$$

Notice that $A^2 = A \times A$ is only defined when $A$ is square, whereas the Gram matrix $A^T A \in \mathbb{R}^{n \times n}$ is always well-defined, square, and symmetric for any $A \in \mathbb{R}^{m \times n}$.

### 1.3 Determinants and Matrix Inversion

A square $n \times n$ matrix $A$ is **invertible** (nonsingular) if there exists an $n \times n$ matrix $B$ such that:

$$
AB = I_n \quad \text{and} \quad BA = I_n,
$$

where $I_n$ is the $n \times n$ identity matrix and $B = A^{-1}$. When $A$ is invertible, the linear system $A\mathbf{x} = \mathbf{b}$ has the unique solution $\mathbf{x} = A^{-1}\mathbf{b}$.

For a $2 \times 2$ matrix $A = \begin{bmatrix} a & b \\ c & d \end{bmatrix}$, the determinant is $\det(A) = ad - bc$:

- If $\det(A) \neq 0$, then $A$ is invertible with closed-form inverse:

$$
A^{-1} = \frac{1}{\det(A)} \begin{bmatrix} d & -b \\ -c & a \end{bmatrix} = \frac{1}{ad - bc} \begin{bmatrix} d & -b \\ -c & a \end{bmatrix}.
$$

- If $\det(A) = 0$, $A$ is **singular** (non-invertible).

For example, $A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$ has $\det(A) = 1 \cdot 4 - 2 \cdot 3 = -2 \neq 0$, giving $A^{-1} = -\frac{1}{2} \begin{bmatrix} 4 & -2 \\ -3 & 1 \end{bmatrix} = \begin{bmatrix} -2 & 1 \\ 1.5 & -0.5 \end{bmatrix}$.

#### Gauss-Jordan Elimination for $n \times n$ Matrices

For $n \ge 3$, form the augmented matrix $[A \mid I_n]$ and apply elementary row operations until the left block reduces to Reduced Row Echelon Form (RREF). If the result has the form $[I_n \mid B]$, then $A$ is invertible and $B = A^{-1}$; otherwise $A$ is singular.

Worked $3 \times 3$ example:

$$
\left[\begin{array}{ccc|ccc}
1 & 0 & 4 & 1 & 0 & 0 \\
0 & 1 & 2 & 0 & 1 & 0 \\
0 & -3 & -4 & 0 & 0 & 1
\end{array}\right]
\xrightarrow{R_3 \leftarrow R_3 + 3R_2}
\left[\begin{array}{ccc|ccc}
1 & 0 & 4 & 1 & 0 & 0 \\
0 & 1 & 2 & 0 & 1 & 0 \\
0 & 0 & 2 & 0 & 3 & 1
\end{array}\right]
\xrightarrow{\substack{R_1 \leftarrow R_1 - 2R_3 \\ R_2 \leftarrow R_2 - R_3 \\ R_3 \leftarrow R_3 / 2}}
\left[\begin{array}{ccc|ccc}
1 & 0 & 0 & 1 & -6 & -2 \\
0 & 1 & 0 & 0 & -2 & -1 \\
0 & 0 & 1 & 0 & 3/2 & 1/2
\end{array}\right].
$$

Multiplying $A$ by the resulting right block confirms $AA^{-1} = I_3$.

#### Symmetry and Invertibility of $A^T A$

A matrix $M$ is **symmetric** if $M = M^T$ (i.e., $m_{ij} = m_{ji}$). For any design matrix $A$, $(A^T A)^T = A^T (A^T)^T = A^T A$, so $A^T A$ is always symmetric. Moreover, $A^T A$ is invertible **if and only if the columns of $A$ are linearly independent**:

- **Independent columns:** $A = \begin{bmatrix} 6.7 & 1 \\ 4.6 & 1 \\ 3.5 & 1 \\ 5.5 & 1 \end{bmatrix} \implies A^T A = \begin{bmatrix} 108.55 & 20.3 \\ 20.3 & 4.0 \end{bmatrix}$ with $\det(A^T A) = 22.11 \neq 0$, so $A^T A$ is invertible.
- **Dependent columns:** $A = \begin{bmatrix} 2 & 4 \\ 3 & 6 \\ 2 & 4 \\ 1 & 2 \end{bmatrix}$ (column 2 is $2 \times$ column 1) $\implies A^T A = \begin{bmatrix} 18 & 36 \\ 36 & 72 \end{bmatrix}$ with $\det(A^T A) = 18 \cdot 72 - 36^2 = 0$, so $A^T A$ is non-invertible.

---

## 2. Least Squares Estimation

Consider predicting house prices from area using a linear model $\hat{y} = w \cdot x + b$ on four training points:

| Area ($x_i$) | 6.7 | 4.6 | 3.5 | 5.5 |
| :--- | :---: | :---: | :---: | :---: |
| Price ($y_i$) | 9.1 | 5.9 | 4.6 | 6.7 |

Stacking the equations $y_i \approx w x_i + b$ into matrix form yields an overdetermined system $A\mathbf{x} = \mathbf{y}$ (4 equations, 2 unknowns $\mathbf{x} = [w, b]^T$):

$$
A = \begin{bmatrix} 6.7 & 1 \\ 4.6 & 1 \\ 3.5 & 1 \\ 5.5 & 1 \end{bmatrix}, \qquad \mathbf{y} = \begin{bmatrix} 9.1 \\ 5.9 \\ 4.6 \\ 6.7 \end{bmatrix}.
$$

Because no straight line passes exactly through all four points, we minimize the sum of squared residuals $L(\mathbf{x}) = \|A\mathbf{x} - \mathbf{y}\|_2^2 = \mathbf{x}^T A^T A \mathbf{x} - 2\mathbf{x}^T A^T \mathbf{y} + \mathbf{y}^T \mathbf{y}$. Setting the gradient with respect to $\mathbf{x}$ to zero (using the symmetric derivative rule with $B = A^T A$):

$$
\frac{\partial L}{\partial \mathbf{x}} = 2 A^T A \mathbf{x} - 2 A^T \mathbf{y} = \mathbf{0} \implies A^T A \mathbf{x} = A^T \mathbf{y}.
$$

When $A$ has linearly independent columns, $A^T A$ is invertible and the unique **closed-form least squares estimator** is:

$$
\hat{\mathbf{x}} = (A^T A)^{-1} A^T \mathbf{y}.
$$

Evaluating on the 4-sample dataset:

$$
(A^T A)^{-1} = \frac{1}{22.11}\begin{bmatrix} 4.0 & -20.3 \\ -20.3 & 108.55 \end{bmatrix} \approx \begin{bmatrix} 0.1809 & -0.9181 \\ -0.9181 & 4.9095 \end{bmatrix}, \qquad A^T \mathbf{y} = \begin{bmatrix} 141.06 \\ 26.30 \end{bmatrix},
$$

$$
\hat{\mathbf{x}} = \begin{bmatrix} w \\ b \end{bmatrix} = (A^T A)^{-1} A^T \mathbf{y} \approx \begin{bmatrix} 1.3727 \\ -0.3914 \end{bmatrix}.
$$

> [!TIP]
> In production scientific Python, use `np.linalg.lstsq(A, y, rcond=None)` instead of explicitly forming $(A^T A)^{-1} A^T \mathbf{y}$. Explicit squaring of $A$ into $A^T A$ squares the condition number $\kappa(A^T A) = \kappa(A)^2$, amplifying floating-point round-off errors on ill-conditioned feature matrices, whereas `lstsq` uses SVD internally.

---

## 3. Dot Product, Geometric Projection, and Cosine Similarity

### 3.1 Algebraic vs. Geometric Dot Product

For vectors $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$ separated by angle $\alpha \in [0, \pi]$, the dot product has two equivalent formulations:

$$
\mathbf{x} \cdot \mathbf{y} = \sum_{i=1}^n x_i y_i = \|\mathbf{x}\|_2 \, \|\mathbf{y}\|_2 \cos\alpha.
$$

Geometrically, when projecting a vector $\mathbf{a}$ onto a unit basis vector $\mathbf{v}_1$ ($\|\mathbf{v}_1\|_2 = 1$), the signed projection length is $q_1 = \|\mathbf{a}\|_2 \cos\alpha = \mathbf{a}^T \mathbf{v}_1$. On the standard Cartesian axes $\mathbf{x}_1 = [1, 0]^T$ and $\mathbf{x}_2 = [0, 1]^T$, the projections of $\mathbf{a} = [a_1, a_2]^T$ recover its coordinates $p_1 = \mathbf{a}^T \mathbf{x}_1 = a_1$ and $p_2 = \mathbf{a}^T \mathbf{x}_2 = a_2$.

### 3.2 Cosine Similarity and Its Algebraic Properties

Dividing the dot product by both vector lengths isolates $\cos\alpha$, defining **cosine similarity**:

$$
\mathrm{cs}(\mathbf{x}, \mathbf{y}) = \frac{\mathbf{x} \cdot \mathbf{y}}{\|\mathbf{x}\|_2 \|\mathbf{y}\|_2} = \frac{\sum_{i=1}^n x_i y_i}{\sqrt{\sum_{i=1}^n x_i^2}\sqrt{\sum_{i=1}^n y_i^2}} \in [-1, 1].
$$

Values near $+1$ indicate aligned vectors ($\alpha \approx 0$), $0$ indicates orthogonality ($\alpha = 90^\circ$), and $-1$ indicates opposite directions ($\alpha = 180^\circ$).

**Worked example:** For $\mathbf{x} = [4, 2, 1, 2]^T$ and $\mathbf{y} = [1, 2, 2, 0]^T$:

$$
\mathrm{cs}(\mathbf{x}, \mathbf{y}) = \frac{4\cdot 1 + 2\cdot 2 + 1\cdot 2 + 2\cdot 0}{\sqrt{16+4+1+4}\sqrt{1+4+4+0}} = \frac{10}{5 \cdot 3} = \frac{2}{3} \approx 0.6667.
$$

Cosine similarity satisfies two critical behavioral properties:

1. **Positive Scale Invariance:** For any scalars $a, b$ with $ab > 0$ (e.g., $a > 0, b > 0$):

$$
\mathrm{cs}(a\mathbf{x}, b\mathbf{y}) = \frac{(a\mathbf{x}) \cdot (b\mathbf{y})}{\|a\mathbf{x}\|_2 \|b\mathbf{y}\|_2} = \frac{ab (\mathbf{x} \cdot \mathbf{y})}{|a|\|\mathbf{x}\|_2 \, |b|\|\mathbf{y}\|_2} = \mathrm{cs}(\mathbf{x}, \mathbf{y}).
$$

2. **Shift Non-Invariance:** Adding constant offsets shifts vector directions relative to the origin, so in general:

$$
\mathrm{cs}(\mathbf{x}, \mathbf{y}) \neq \mathrm{cs}(\mathbf{x} + \mathbf{c}, \mathbf{y} + \mathbf{d}).
$$

For instance, scaling $\mathbf{x} = [2, 3]^T$ and $\mathbf{y} = [4, 2]^T$ by $3$ and $2$ preserves their angle, whereas shifting them to $\mathbf{x} + [4, 4]^T = [6, 7]^T$ and $\mathbf{y} + [3, 3]^T = [7, 5]^T$ alters the angle between them.

---

## 4. Applications to Image Matching and Retrieval

Representing an image tensor $I \in \mathbb{R}^{H \times W \times C}$ as a flattened vector $\mathbf{v} \in \mathbb{R}^{HWC}$ allows direct comparison via cosine similarity or pixelwise $L_1$ error $\frac{1}{HW} \sum |I_1 - I_2|$. Three practical experiments highlight both the strengths and limitations of raw pixel metrics.

### 4.1 Application 1: Synthetic Noise Images and Brightness Clipping

On two independent $400 \times 400$ `uint8` uniform random images (`[0, 255)`):

- Self-similarity is exact: $\mathrm{cs}(I_1, I_1) = 1.0$.
- Cross-similarity between two nonnegative uniform images is approximately $\frac{\mathbb{E}[XY]}{\sqrt{\mathbb{E}[X^2]\mathbb{E}[Y^2]}} = \frac{(0.5)^2}{1/3} = 0.75$ (never $0$, because pixel intensities are nonnegative!).
- **Clipping breaks scale invariance:** Multiplying $I_1$ by $2$ without clamping preserves $\mathrm{cs}(2I_1, I_2) = \mathrm{cs}(I_1, I_2)$, but applying `np.clip(I_1 * 2, 0, 255)` truncates all intensities above $127$ to $255$, altering the vector direction and slightly shifting the cosine similarity.

### 4.2 Application 2: Traffic Sign Matching Under Lighting Variation

Comparing `sign1.png` (bright speed-limit `60`), `sign2.png` (darker speed-limit `60`), and `sign3.png` (`STOP` sign), each resized to `(100, 100, 3)`:

| Pair | Cosine Similarity | Mean $L_1$ Error (`float64`) | Naive `uint8` $L_1$ Bug |
| :--- | :---: | :---: | :---: |
| `sign1` vs. `sign2` (same sign, darker exposure) | **`0.9592`** | `107.63` | `143.77` |
| `sign1` vs. `sign3` (different sign) | `0.5751` | `426.87` | `515.52` |

Because `sign2` is essentially a darker exposure (multiplicative illumination scale) of the same speed-limit `60` structure, cosine similarity achieves `0.9592`, cleanly separating it from the `STOP` sign (`0.5751`).

> [!WARNING]
> Subtracting two `uint8` images directly (`img1 - img2`) causes unsigned 8-bit underflow wrap-around ($10 - 20 \equiv 246 \pmod{256}$), inflating `sign1` vs. `sign2` $L_1$ error from `107.63` to `143.77`. Always cast arrays to `np.float64` or use `cv2.absdiff` before computing pixel differences.

### 4.3 Application 3: Stereo Matching and Weaknesses of Pixelwise Metrics

Comparing `query.png` (aloe plant stereo view) against `data1.png` (shifted stereo view of the same aloe plant) and `data2.png` (patterned backdrop without the plant), each resized to `(200, 200, 3)`:

- **Cosine Similarity:** $\mathrm{cs}(\text{query}, \text{data1}) = 0.9667 > \mathrm{cs}(\text{query}, \text{data2}) = 0.9595$ — correctly ranks the matching stereo plant view higher.
- **Mean $L_1$ Error (`float64`):** `121.07` for `data1` vs. `117.44` for `data2` — **fails**, ranking the empty backdrop closer than the shifted plant! Because the foreground aloe leaves shift horizontally due to camera parallax, per-pixel subtraction penalizes shifted edges heavily.

**Key Limitations in Image Retrieval:**

1. **Spatial sensitivity:** Raw pixelwise $L_1$, $L_2$, and cosine similarity assume pixel-for-pixel alignment and degrade under translation, rotation, or viewpoint parallax. Modern retrieval pipelines therefore pass images through a **deep feature extractor** first and compute cosine similarity in embedding space.
2. **Shift sensitivity under additive brightness offsets:** Even in feature space, while scaling a query vector ($\text{Query}_2 = 2 \cdot \text{Query}_1$) leaves cosine-similarity retrieval rankings unchanged, adding an offset ($\text{Query}_2 = 50 + \text{Query}_1$) changes the angle and alters the retrieved ranking ($\text{Result}_1 \neq \text{Result}_2$).

---

## 5. Eigenvalues and Eigenvectors

For a **square** $n \times n$ matrix $A$, a nonzero vector $\mathbf{v} \in \mathbb{R}^n$ is an **eigenvector** with associated **eigenvalue** $\lambda$ if:

$$
A\mathbf{v} = \lambda\mathbf{v} \iff (A - \lambda I)\mathbf{v} = \mathbf{0}.
$$

Because $\mathbf{v} \neq \mathbf{0}$, the matrix $(A - \lambda I)$ must be singular, giving the **characteristic equation**:

$$
\det(A - \lambda I) = 0.
$$

**Worked $2 \times 2$ example:** Let $A = \begin{bmatrix} -6 & 3 \\ 4 & 5 \end{bmatrix}$.

1. **Find eigenvalues:**

$$
\det\begin{bmatrix} -6 - \lambda & 3 \\ 4 & 5 - \lambda \end{bmatrix} = (-6 - \lambda)(5 - \lambda) - 12 = \lambda^2 + \lambda - 42 = (\lambda - 6)(\lambda + 7) = 0,
$$

yielding $\lambda_1 = 6$ and $\lambda_2 = -7$.

2. **Find eigenvector for $\lambda_1 = 6$:** Solve $(A - 6I)\mathbf{v} = \mathbf{0}$:

$$
\begin{bmatrix} -12 & 3 \\ 4 & -1 \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \end{bmatrix} \implies y = 4x.
$$

Any nonzero multiple of $\begin{bmatrix} 1 \\ 4 \end{bmatrix}$ is an eigenvector; normalizing to unit length gives $\mathbf{u}_1 = \frac{1}{\sqrt{17}}\begin{bmatrix} 1 \\ 4 \end{bmatrix} \approx \begin{bmatrix} 0.2425 \\ 0.9701 \end{bmatrix}$, satisfying $A\mathbf{u}_1 = 6\mathbf{u}_1 \approx \begin{bmatrix} 1.4552 \\ 5.8209 \end{bmatrix}$.

> [!NOTE]
> Eigendecomposition applies only to square $n \times n$ matrices. Rectangular $m \times n$ matrices (such as image channels or document-term tables) require **Singular Value Decomposition (SVD)**.

---

## 6. Singular Value Decomposition (SVD) and Image Compression

Every matrix $A \in \mathbb{R}^{m \times n}$ can be factored into three structured matrices:

$$
A = U \Sigma V^T,
$$

where:
- $U \in \mathbb{R}^{m \times m}$ is orthogonal ($U^T U = I_m$), containing the **left singular vectors** (eigenvectors of $A A^T$).
- $\Sigma \in \mathbb{R}^{m \times n}$ is rectangular diagonal with nonnegative **singular values** $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r \ge 0$ along its main diagonal ($r = \min(m, n)$).
- $V^T \in \mathbb{R}^{n \times n}$ is orthogonal ($V^T V = I_n$), containing the **right singular vectors** (eigenvectors of $A^T A$).

### 6.1 Truncated SVD and Low-Rank Approximation

Retaining only the top $k \le r$ singular values and corresponding singular vectors produces the rank-$k$ approximation:

$$
A_k = U_{:, :k} \Sigma_{:k, :k} V^T_{:k, :} = \sum_{i=1}^k \sigma_i \mathbf{u}_i \mathbf{v}_i^T.
$$

By the **Eckart–Young–Mirsky theorem**, $A_k$ is the closest rank-$k$ matrix to $A$ in both Frobenius and spectral norms, with exact Frobenius error:

$$
\|A - A_k\|_F = \sqrt{\sum_{i=k+1}^r \sigma_i^2}.
$$

**Worked $4 \times 3$ example:** Given $A = \begin{bmatrix} 1 & 6 & 6 \\ 0 & 3 & 1 \\ 4 & 6 & 1 \\ 5 & 7 & 7 \end{bmatrix}$, its singular values are $\sigma_1 \approx 15.3907$, $\sigma_2 \approx 4.0123$, $\sigma_3 \approx 2.4550$:

| Rank $k$ | Frobenius Error $\|A - A_k\|_F$ | Theoretical $\sqrt{\sum_{i=k+1}^3 \sigma_i^2}$ | Interpretation |
| :---: | :---: | :---: | :--- |
| $k = 3$ | $\approx 10^{-14}$ | $0$ | Exact reconstruction (machine precision) |
| $k = 2$ | $2.4550$ | $\sigma_3 = 2.4550$ | Drops smallest mode $\sigma_3$ |
| $k = 1$ | $4.7038$ | $\sqrt{\sigma_2^2 + \sigma_3^2} = 4.7038$ | Single rank-1 outer product captures $\sim 91.9\%$ of total squared energy |

### 6.2 Application: Image Compression

For an $m \times n$ grayscale channel (or per-channel on RGB images), storing $A_k$ requires $k(m + n + 1)$ scalars instead of $mn$ pixels. On a $500 \times 500$ grayscale image ($250{,}000$ values), keeping $k = 50$ singular components requires only $50(500 + 500 + 1) = 50{,}050$ scalars—a **5× storage reduction** while preserving sharp structural detail. As $k$ decreases across $370 \to 300 \to 200 \to 100 \to 50 \to 30 \to 10$, fine textures gradually blur until only broad horizontal and vertical luminance bands remain at $k = 10$.

---

## Self-Check Exercises

1. **Singular Normal Equations:** Construct a $4 \times 3$ feature matrix $A$ where column 3 is a linear combination of columns 1 and 2. Verify that $\det(A^T A) \approx 0$ causes `np.linalg.inv(A.T @ A)` to fail or explode numerically, whereas `np.linalg.lstsq` still returns a minimum-norm solution.
2. **Cosine Similarity vs. Pearson Correlation:** Show that subtracting the mean from each vector ($\tilde{\mathbf{x}} = \mathbf{x} - \bar{x}\mathbf{1}$, $\tilde{\mathbf{y}} = \mathbf{y} - \bar{y}\mathbf{1}$) makes $\mathrm{cs}(\tilde{\mathbf{x}}, \tilde{\mathbf{y}})$ invariant to additive brightness shifts. What statistical metric does $\mathrm{cs}(\tilde{\mathbf{x}}, \tilde{\mathbf{y}})$ equal?
3. **Energy Retained in SVD:** Using the singular values of `query.png` (converted to grayscale), compute the cumulative explained energy ratio $\sum_{i=1}^k \sigma_i^2 / \sum_{i=1}^r \sigma_i^2$ for $k \in \{10, 30, 50, 100, 200, 300, 370\}$. What minimum $k$ captures $99\%$ of image energy?
4. **Eigenvalues of Symmetric Matrices:** Verify numerically that $A^T A$ always has real, nonnegative eigenvalues and mutually orthogonal eigenvectors, and compare its nonzero eigenvalues against $\sigma_i^2$ from `np.linalg.svd(A)`.

---

## References

- Margalit, D., & Rabinoff, J., *Interactive Linear Algebra*, Georgia Institute of Technology: <https://textbooks.math.gatech.edu/ila/index.html>
- Deisenroth, M. P., Faisal, A. A., & Ong, C. S., *Mathematics for Machine Learning*, Cambridge University Press: <https://mml-book.github.io/>
- McNaught, K., *Matrix Derivatives Cheat Sheet* (matrix/vector identities and common gradients)
- NumPy Linear Algebra Documentation (`np.linalg.inv`, `np.linalg.lstsq`, `np.linalg.eig`, `np.linalg.svd`): <https://numpy.org/doc/stable/reference/routines.linalg.html>
