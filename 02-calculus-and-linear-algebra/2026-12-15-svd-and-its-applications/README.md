# SVD and its Applications

[Back to Module 02](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-15 · **Module:** 02 — Mathematics for Machine Learning (Calculus & Linear Algebra)  
**Format:** Textbook-grade study guide covering vectors, eigenvalues/eigenvectors, Singular Value Decomposition (SVD), low-rank matrix approximation for image compression and denoising, and a complete taxonomy of Cross-Validation (CV) strategies, paired with two executable NumPy/scikit-learn notebooks.

---

## Overview

Many core operations in machine learning—dimensionality reduction, image compression, noise removal, recommender systems, and principal component analysis—rely on factorizing a data matrix into simpler orthogonal components. **Singular Value Decomposition (SVD)** generalizes eigendecomposition from square matrices to *any* real matrix $\mathbf{A} \in \mathbb{R}^{m \times n}$, expressing it as a sequence of rotation, axis-aligned scaling, and rotation transformations.

Complementing linear-algebraic modeling, reliable evaluation requires testing whether a model generalizes beyond its training examples. **Cross-Validation (CV)** systematically partitions data into independent training and validation splits—moving from simple Hold-out to $K$-Fold, Leave-One-Out, Leave-$p$-Out, Stratified $K$-Fold, Repeated $K$-Fold, and Nested $K$-Fold—to estimate out-of-sample error without leaking validation information.

---

## Learning outcomes

By the end of this session, you should be able to:

- Distinguish scalars from vectors, perform vector addition and orthogonal projection $\mathrm{proj}_{\mathbf{v}}(\mathbf{u})$, and normalize vectors to unit length.
- Formulate the eigenproblem $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$, compute eigenvalues via $\det(\mathbf{A} - \lambda\mathbf{I}) = 0$, and verify why symmetric matrices yield orthogonal eigenvectors.
- Derive and interpret **Singular Value Decomposition** $\mathbf{A} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$ geometrically through projections onto orthogonal axes and singular-value magnitudes $\sigma_i$.
- Construct optimal rank-$k$ matrix approximations $\mathbf{A}_k = \mathbf{U}_k \mathbf{\Sigma}_k \mathbf{V}_k^\top$ for **image compression** and **noise reduction**, computing storage ratios, Frobenius error, and PSNR.
- Compare seven **cross-validation** protocols (Hold-out, $K$-Fold, LOOCV, Leave-$p$-Out, Stratified $K$-Fold, Repeated $K$-Fold, and Nested $K$-Fold) and choose the right strategy for dataset size, imbalance, and hyperparameter tuning.

---

## Session Map

```mermaid
flowchart TD
    subgraph LA["1. Linear Algebra Foundations"]
        L1["Vectors & Orthogonal Projections"] --> L2["Eigenvalues & Eigenvectors (Av = lambda v)"]
        L2 --> L3["SVD: A = U Sigma V^T"]
        L3 --> L4["Rank-k Compression & Denoising"]
    end

    subgraph CV["2. Cross-Validation Strategies"]
        C1["Hold-out"] --> C2["K-Fold & Stratified K-Fold"]
        C2 --> C3["LOOCV & Leave-p-Out"]
        C3 --> C4["Repeated & Nested K-Fold"]
    end

    LA --> CV
```

| Notebook | Focus | Key Implementations |
| :--- | :--- | :--- |
| [01 · SVD Image Compression & Denoising](notebooks/01_svd_image_compression_and_denoising.ipynb) | Matrix factorization & image applications | Vector projection, eigendecomposition, worked $4 \times 3$ SVD reconstruction, rank-$k$ image compression, PSNR, and Gaussian-noise denoising |
| [02 · Cross-Validation Strategies](notebooks/02_cross_validation_strategies.ipynb) | Model evaluation & tuning | From-scratch $K$-Fold splitter plus `scikit-learn` Hold-out, $K$-Fold, Stratified $K$-Fold, LOOCV, Repeated Stratified $K$-Fold, and Nested $K$-Fold |

---

## 1. Vectors, Projections, and Eigendecomposition

### 1.1 Vectors and Orthogonal Projection

A **scalar** encodes only magnitude (e.g., speed of 6 knots), whereas a **vector** $\mathbf{v} \in \mathbb{R}^d$ encodes both magnitude and direction (e.g., 6 knots northeast). Two vectors are equal if and only if both their magnitudes and directions match. Vectors are added head-to-tail commutatively ($\mathbf{u} + \mathbf{v} = \mathbf{v} + \mathbf{u}$).

The **Euclidean norm** (length) of $\mathbf{v} = [v_1, \dots, v_d]^\top$ is $\|\mathbf{v}\|_2 = \sqrt{\sum_{i=1}^d v_i^2}$, and the corresponding **unit vector** is $\hat{\mathbf{v}} = \mathbf{v} / \|\mathbf{v}\|_2$.

Any vector $\mathbf{u}$ can be decomposed into two orthogonal components relative to a nonzero vector $\mathbf{v}$: $\mathbf{u} = \mathbf{w}_1 + \mathbf{w}_2$, where $\mathbf{w}_1 \parallel \mathbf{v}$ and $\mathbf{w}_2 \perp \mathbf{v}$:

$$
\mathbf{w}_1 = \mathrm{proj}_{\mathbf{v}}(\mathbf{u}) = \frac{\mathbf{u}^\top \mathbf{v}}{\mathbf{v}^\top \mathbf{v}}\,\mathbf{v}, \qquad
\mathbf{w}_2 = \mathbf{u} - \mathbf{w}_1.
$$

If $\mathbf{v}$ is already a unit vector ($\|\mathbf{v}\|_2 = 1$), the scalar projection length simplifies to $s = \mathbf{u}^\top \mathbf{v}$.

### 1.2 Eigenvectors and Eigenvalues

For a square matrix $\mathbf{A} \in \mathbb{R}^{n \times n}$, a nonzero vector $\mathbf{v}$ is an **eigenvector** with corresponding **eigenvalue** $\lambda \in \mathbb{R}$ (or $\mathbb{C}$) if:

$$
\mathbf{A}\mathbf{v} = \lambda\mathbf{v} \iff (\mathbf{A} - \lambda\mathbf{I})\mathbf{v} = \mathbf{0}.
$$

Geometrically, multiplying $\mathbf{v}$ by $\mathbf{A}$ does **not** rotate it off its span; it only scales $\mathbf{v}$ by $\lambda$ (reversing direction if $\lambda < 0$). Because any nonzero scalar multiple $c\mathbf{v}$ is also an eigenvector, eigenvectors are conventionally normalized to unit length.

To find eigenvalues, solve the **characteristic equation**:

$$
\det(\mathbf{A} - \lambda\mathbf{I}) = 0.
$$

**Worked example:** Let $\mathbf{A} = \begin{bmatrix} -6 & 3 \\ 4 & 5 \end{bmatrix}$.

$$
\det\begin{bmatrix} -6 - \lambda & 3 \\ 4 & 5 - \lambda \end{bmatrix}
= (-6 - \lambda)(5 - \lambda) - 12
= \lambda^2 + \lambda - 42
= (\lambda + 7)(\lambda - 6) = 0,
$$

yielding eigenvalues $\lambda_1 = 6$ and $\lambda_2 = -7$. For $\lambda_1 = 6$, solving $(\mathbf{A} - 6\mathbf{I})\mathbf{v} = \mathbf{0}$ gives $y = 4x$, so $\mathbf{v}_1 = [1, 4]^\top$ and unit eigenvector $\hat{\mathbf{v}}_1 = [1, 4]^\top / \sqrt{17} \approx [0.2425, 0.9701]^\top$.

> [!NOTE]
> **Symmetry theorem:** Whenever $\mathbf{A}$ is real symmetric ($\mathbf{A} = \mathbf{A}^\top$), eigenvalues are guaranteed to be real and eigenvectors belonging to distinct eigenvalues are mutually orthogonal ($\mathbf{v}_1^\top \mathbf{v}_2 = 0$).

---

## 2. Singular Value Decomposition (SVD)

### 2.1 Intuition from Orthogonal Projections

Consider a data matrix $\mathbf{A} \in \mathbb{R}^{m \times n}$ whose $m$ rows are points in $\mathbb{R}^n$. Projecting every point onto a set of orthonormal basis vectors $\{\mathbf{v}_1, \dots, \mathbf{v}_n\}$ (columns of orthogonal matrix $\mathbf{V}$) gives projection-length matrix $\mathbf{S} = \mathbf{A}\mathbf{V}$. Because $\mathbf{V}^\top \mathbf{V} = \mathbf{I}$, we immediately have $\mathbf{A} = \mathbf{S}\mathbf{V}^\top$.

Standardizing each column of $\mathbf{S}$ to unit length defines:

- The **singular values** $\sigma_i = \|\mathbf{s}_i\|_2 = \sqrt{\sum_{j=1}^m s_{ji}^2}$, ordered descending $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r > 0$. Large $\sigma_i$ means data points have high spread (energy) along axis $\mathbf{v}_i$.
- The **left singular vectors** $\mathbf{u}_i = \mathbf{s}_i / \sigma_i$, forming the orthonormal columns of $\mathbf{U}$.

### 2.2 Matrix Factorization Form

Every real matrix $\mathbf{A} \in \mathbb{R}^{m \times n}$ admits the **Singular Value Decomposition**:

$$
\mathbf{A} = \mathbf{U}\,\mathbf{\Sigma}\,\mathbf{V}^\top,
$$

where:
- $\mathbf{U} \in \mathbb{R}^{m \times m}$ is orthogonal ($\mathbf{U}^\top \mathbf{U} = \mathbf{I}_m$) — eigenvectors of $\mathbf{A}\mathbf{A}^\top$.
- $\mathbf{\Sigma} \in \mathbb{R}^{m \times n}$ is rectangular diagonal containing non-negative singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_{\min(m, n)} \ge 0$.
- $\mathbf{V} \in \mathbb{R}^{n \times n}$ is orthogonal ($\mathbf{V}^\top \mathbf{V} = \mathbf{I}_n$) — eigenvectors of $\mathbf{A}^\top \mathbf{A}$.

Equivalently, $\mathbf{A}$ is a weighted sum of rank-1 outer products:

$$
\mathbf{A} = \sum_{i=1}^{r} \sigma_i\,\mathbf{u}_i\,\mathbf{v}_i^\top, \qquad r = \mathrm{rank}(\mathbf{A}).
$$

### 2.3 Low-Rank Approximation and Worked Example

By the **Eckart–Young–Mirsky theorem**, truncating the SVD to the top $k$ singular values yields the *best possible* rank-$k$ approximation in Frobenius norm:

$$
\mathbf{A}_k = \mathbf{U}_k\,\mathbf{\Sigma}_k\,\mathbf{V}_k^\top = \sum_{i=1}^{k} \sigma_i\,\mathbf{u}_i\,\mathbf{v}_i^\top,
$$

with exact squared reconstruction error:

$$
\|\mathbf{A} - \mathbf{A}_k\|_F = \sqrt{\sum_{i=k+1}^{r} \sigma_i^2}.
$$

For the $4 \times 3$ matrix $\mathbf{A} = \begin{bmatrix} 1 & 6 & 6 \\ 0 & 3 & 1 \\ 4 & 6 & 1 \\ 5 & 7 & 7 \end{bmatrix}$ with singular values $\sigma_1 \approx 15.39$, $\sigma_2 \approx 4.01$, $\sigma_3 \approx 2.45$:

| Kept Rank $k$ | Frobenius Error $\|\mathbf{A} - \mathbf{A}_k\|_F$ | Theoretical $\sqrt{\sum_{i>k}\sigma_i^2}$ | Energy Retained $\frac{\sum_{i=1}^k \sigma_i^2}{\sum_{i=1}^3 \sigma_i^2}$ |
| :---: | :---: | :---: | :---: |
| $k = 3$ (full) | $\approx 10^{-14}$ | $0$ | $100.0\%$ |
| $k = 2$ | $2.45$ | $\sigma_3 \approx 2.45$ | $97.7\%$ |
| $k = 1$ | $4.70$ | $\sqrt{\sigma_2^2 + \sigma_3^2} \approx 4.70$ | $91.3\%$ |

---

## 3. SVD Applications: Image Compression and Denoising

A grayscale image of height $m$ and width $n$ is directly represented as a matrix $\mathbf{A} \in \mathbb{R}^{m \times n}$.

### 3.1 Compression Ratio

Storing the full image requires $m \cdot n$ numbers. Storing only the rank-$k$ factors $(\mathbf{U}_k, \mathbf{\Sigma}_k, \mathbf{V}_k^\top)$ requires $k(m + n + 1)$ numbers:

$$
\text{Compression Ratio} = \frac{m \cdot n}{k(m + n + 1)}.
$$

Compression is beneficial whenever $k < \frac{mn}{m + n + 1}$. Because natural images contain smooth regions and repeated textures, their singular values decay sharply, allowing high visual fidelity with relatively small $k$.

### 3.2 Denoising via Singular Value Thresholding

Additive random noise spreads small energy across *all* singular values, whereas true structural signal concentrates in the top-$k$ singular components. Zeroing out singular values below a threshold $\tau$ (or truncating to rank $k$) suppresses high-frequency uncorrelated noise while preserving dominant edges and shapes.

Quality is commonly quantified with **Peak Signal-to-Noise Ratio (PSNR)** for pixel range $[0, L]$ ($L = 255$ for 8-bit images):

$$
\mathrm{PSNR} = 10 \log_{10}\!\left(\frac{L^2}{\mathrm{MSE}(\mathbf{A}, \hat{\mathbf{A}})}\right).
$$

---

## 4. Cross-Validation (CV) Strategies

A model that memorizes training data can score near 100% in-sample yet fail on unseen inputs. **Cross-Validation** evaluates generalization by repeatedly holding out unseen subsets for validation.

| Strategy | Splitting Mechanism | Model Fits | Best Use Case | Key Trade-off |
| :--- | :--- | :---: | :--- | :--- |
| **Hold-out** | Single train/validation split (e.g., 80/20) | $1$ | Very large datasets; quick baselines | High variance; depends heavily on one random split |
| **$K$-Fold CV** | Partition into $K$ equal folds; validate on each once | $K$ | Standard tabular/ML evaluation ($K = 5$ or $10$) | Balanced bias–variance; $K\times$ compute cost |
| **Leave-One-Out (LOOCV)** | $K = n$ (each single sample is a fold) | $n$ | Very small datasets | Low training bias; very expensive and potentially high variance |
| **Leave-$p$-Out (LpOCV)** | Test every subset of size $p$ | $\binom{n}{p}$ | Exhaustive small-$n$ studies | Combinatorial explosion as $n$ or $p$ grows |
| **Stratified $K$-Fold** | $K$-Fold preserving class proportions per fold | $K$ | Imbalanced classification tasks | Prevents folds with missing minority classes |
| **Repeated $K$-Fold** | Repeats shuffled $K$-Fold $R$ times | $R \cdot K$ | Noisy or small datasets needing stable estimates | Reduces split-selection variance; $R\times$ compute |
| **Nested $K$-Fold** | Outer loop estimates generalization; inner loop tunes hyperparameters | $K_{\text{out}} \cdot K_{\text{in}}$ | Unbiased evaluation alongside hyperparameter search | Most rigorous; highest computational cost |

> [!WARNING]
> **Preventing data leakage in CV:** Fit scalers, imputers, encoders, and feature selectors **only inside each training fold**, never on the full dataset before splitting. Using a `scikit-learn` `Pipeline` automates this boundary.

---

## 5. Summary & References

- **SVD unifies linear algebra applications:** Decomposing $\mathbf{A} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$ identifies orthogonal directions ordered by energy $\sigma_i$, enabling optimal rank-$k$ compression and denoising.
- **CV quantifies true generalization:** Select Hold-out for massive data, Stratified $K$-Fold for imbalanced classification, Repeated $K$-Fold for stability, and Nested $K$-Fold when reporting tuned-model performance.
- **References:**
  - Strang, G. *Introduction to Linear Algebra*. Wellesley-Cambridge Press.
  - Margalit, D. & Rabinoff, J. *Interactive Linear Algebra* (Georgia Tech): <https://textbooks.math.gatech.edu/ila/index.html>
  - Deisenroth, M. P., Faisal, A. A., & Ong, C. S. *Mathematics for Machine Learning*. Cambridge University Press.
  - scikit-learn Cross-Validation Guide: <https://scikit-learn.org/stable/modules/cross_validation.html>
