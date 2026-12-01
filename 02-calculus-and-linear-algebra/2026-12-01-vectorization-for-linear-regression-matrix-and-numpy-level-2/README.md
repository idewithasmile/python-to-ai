# Vectorization for Linear Regression (Matrix and NumPy — Level 2)

[Back to Module 02](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-01 · **Module:** 02 — Mathematics for Machine Learning (Calculus & Linear Algebra)  
**Format:** Textbook-grade study guide, computation-graph and pipeline diagrams, mini-batch and full-batch matrix derivations, formal matrix proofs, executable code examples, and five Jupyter notebooks.

---

## Overview

In Level 1, we packaged a single training example into a bias-augmented vector $\mathbf{x} = [1, x]^T$ and parameter vector $\boldsymbol{\theta} = [b, w]^T$ so that scalar linear regression $\hat{y} = wx + b$ reduced to a vector dot product $\hat{y} = \boldsymbol{\theta}^T \mathbf{x}$. While that eliminates feature-wise Python loops within one sample, training still relies on an inner Python loop over individual examples, leaving vector hardware underutilized and producing noisy single-sample gradient steps.

This session advances **vectorized Linear Regression to Level 2**, scaling from **1-sample Stochastic Gradient Descent (SGD)** to **multi-feature data**, **$m$-sample Mini-Batch Gradient Descent**, and **$N$-sample Full-Batch Gradient Descent**, before closing with formal entry-wise proofs of core matrix identities:

1. **One-Sample Vectorization Review & Multi-Feature Scaling:** Reviewing scalar multiplication, matrix/vector transposition, and 1-sample vectorized SGD ($\hat{y} = \boldsymbol{\theta}^T \mathbf{x}$), then extending the formulation to multi-feature regression on the 3-feature Advertising Sales dataset (`TV`, `Radio`, `Newspaper` $\to$ `Sales`).
2. **Mini-Batch ($m$-Sample) Vectorized Linear Regression:** Deriving the mini-batch gradient from a computation graph for $m = 2$ samples, packing $m$ inputs into a design matrix $X \in \mathbb{R}^{m \times (d+1)}$, computing element-wise squared losses via the Hadamard product $(\hat{\mathbf{y}} - \mathbf{y}) \odot (\hat{\mathbf{y}} - \mathbf{y})$, and resolving the shape-compatibility question between $\mathbf{k}^T X$ and $X^T \mathbf{k}$ for gradient accumulation.
3. **Full-Batch ($N$-Sample) Vectorized Linear Regression & Trade-Offs:** Generalizing the matrix equations to all $N$ training samples simultaneously and contrasting 1-sample, $m$-sample, and $N$-sample training across computational efficiency, gradient variance, memory footprint, and convergence behavior.
4. **Proofs of Fundamental Matrix Properties:** Establishing entry-wise proofs for matrix addition commutativity ($A + B = B + A$), the double-transpose identity ($(A^T)^T = A$), and left/right identity multiplication ($I_m A = A = A I_n$).

---

## Learning outcomes

By the end of this session, you should be able to:

- Formulate single-sample vectorized linear regression for both 1D arrays `(d+1,)` and 2D column vectors `(d+1, 1)` across single-feature (`data.csv`) and multi-feature (`advertising.csv`) datasets.
- Derive the $m$-sample mini-batch gradient $\frac{1}{m}\sum_{i=1}^m 2\mathbf{x}^{(i)}(\hat{y}^{(i)} - y^{(i)})$ from a computation graph using the chain rule.
- Express mini-batch and full-batch forward passes ($\hat{\mathbf{y}} = X\boldsymbol{\theta}$), Hadamard squared losses ($\mathbf{L} = (\hat{\mathbf{y}} - \mathbf{y}) \odot (\hat{\mathbf{y}} - \mathbf{y})$), and accumulated gradients ($L'_{\boldsymbol{\theta}} = X^T \mathbf{k}$) as pure matrix operations.
- Explain why gradient accumulation requires $X^T \mathbf{k}$ (shape $(d+1, 1)$) rather than $\mathbf{k}^T X$ (shape $(1, d+1)$) when $\boldsymbol{\theta}$ is stored as a column vector.
- Compare 1-sample SGD, $m$-sample Mini-Batch GD, and $N$-sample Full-Batch GD in terms of speed, noise, memory cost, and convergence stability.
- Write rigorous element-by-element proofs for $A + B = B + A$, $(A^T)^T = A$, and $I_m A = A = A I_n$.

---

## Session Map

```mermaid
flowchart TD
    subgraph S1["1. One-Sample Review & Multi-Feature"]
        A["Transpose & Scalar Multiplication Review"] --> B["1-Sample Vectorized SGD: y_hat = theta^T x"]
        B --> C["Multi-Feature Advertising Data: (N, 4) Design Matrix"]
    end

    subgraph S2["2. Mini-Batch (m-Sample) Vectorization"]
        D["Computation Graph for m = 2 Samples"] --> E["Matrix Forward Pass: y_hat = X theta"]
        E --> F["Hadamard Loss: (y_hat - y) o (y_hat - y)"]
        F --> G["Gradient Accumulation: X^T k vs k^T X"]
    end

    subgraph S3["3. Full-Batch (N-Sample) & Matrix Proofs"]
        H["N-Sample Matrix Update: theta - (eta/N) X^T k"] --> I["1 vs m vs N Training Trade-Offs"]
        I --> J["Matrix Proofs: A+B=B+A, (A^T)^T=A, IA=A=AI"]
    end

    S1 --> S2
    S2 --> S3
```

---

## 1. Review: Matrix Primitives and One-Sample Vectorized SGD

### 1.1 Scalar Multiplication and Matrix/Vector Transposition

Two foundational linear-algebra operations power every vectorized regression step:

1. **Scalar–Vector Multiplication:** Multiplying a vector $\mathbf{u} \in \mathbb{R}^n$ by a scalar $\alpha \in \mathbb{R}$ scales every component uniformly:

$$\alpha \mathbf{u} = \alpha \begin{bmatrix} u_1 \\ \vdots \\ u_n \end{bmatrix} = \begin{bmatrix} \alpha u_1 \\ \vdots \\ \alpha u_n \end{bmatrix}$$

For example, `2 * np.array([1, 2, 3])` yields `[2, 4, 6]`.

2. **Matrix and Vector Transposition:** Transposing $A \in \mathbb{R}^{m \times n}$ swaps row and column indices, $(A^T)_{ji} = A_{ij}$, yielding $A^T \in \mathbb{R}^{n \times m}$. A column vector $\mathbf{v} \in \mathbb{R}^{n \times 1}$ becomes a row vector $\mathbf{v}^T = [v_1, \dots, v_n] \in \mathbb{R}^{1 \times n}$:

$$A = \begin{bmatrix} a_{11} & \dots & a_{1n} \\ \vdots & \ddots & \vdots \\ a_{m1} & \dots & a_{mn} \end{bmatrix} \implies A^T = \begin{bmatrix} a_{11} & \dots & a_{m1} \\ \vdots & \ddots & \vdots \\ a_{1n} & \dots & a_{mn} \end{bmatrix}$$

### 1.2 From Scalar to Vectorized One-Sample SGD

In **bias-first convention** (used throughout the Level 2 lectures and notebooks), a single 1D training sample $(x, y)$ is packed with a leading `1`, and parameters $b, w$ are packed into $\boldsymbol{\theta}$:

$$\mathbf{x} = \begin{bmatrix} 1 \\ x \end{bmatrix}, \qquad \boldsymbol{\theta} = \begin{bmatrix} b \\ w \end{bmatrix}$$

The scalar partial derivatives factor cleanly into a single vector expression:

$$\nabla_{\boldsymbol{\theta}} L = L'_{\boldsymbol{\theta}} = \begin{bmatrix} \dfrac{\partial L}{\partial b} \\[8pt] \dfrac{\partial L}{\partial w} \end{bmatrix} = \begin{bmatrix} 2(\hat{y} - y) \cdot 1 \\[6pt] 2(\hat{y} - y) \cdot x \end{bmatrix} = 2(\hat{y} - y)\begin{bmatrix} 1 \\ x \end{bmatrix} = 2\mathbf{x}(\hat{y} - y)$$

| SGD Step | Traditional Scalar Formulation | Vectorized 1-Sample Formulation |
| :--- | :--- | :--- |
| **1. Pick sample** | $(x, y)$ | $(\mathbf{x}, y)$ with $\mathbf{x} = [1, x]^T$ |
| **2. Forward pass** | $\hat{y} = wx + b$ | $\hat{y} = \boldsymbol{\theta}^T \mathbf{x} = \mathbf{x}^T \boldsymbol{\theta}$ |
| **3. Squared loss** | $L = (\hat{y} - y)^2$ | $L = (\hat{y} - y)^2$ |
| **4. Gradient** | $\frac{\partial L}{\partial w} = 2x(\hat{y} - y),\; \frac{\partial L}{\partial b} = 2(\hat{y} - y)$ | $L'_{\boldsymbol{\theta}} = 2\mathbf{x}(\hat{y} - y)$ |
| **5. Parameter update** | $w \leftarrow w - \eta\frac{\partial L}{\partial w},\; b \leftarrow b - \eta\frac{\partial L}{\partial b}$ | $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta L'_{\boldsymbol{\theta}}$ |

### 1.3 Worked Numerical Traces (1-Sample)

**Example A (Sample 0 from `data/data.csv`):** Let $\mathbf{x} = [1, 6.7]^T$, $y = 9.1$, $\boldsymbol{\theta} = [b, w]^T = [0.049, -0.34]^T$, and $\eta = 0.01$:

1. **Prediction:** $\hat{y} = \boldsymbol{\theta}^T \mathbf{x} = 0.049(1) + (-0.34)(6.7) = -2.229$
2. **Loss:** $L = (-2.229 - 9.1)^2 = (-11.329)^2 = 128.346241$
3. **Gradient:** $L'_{\boldsymbol{\theta}} = 2(-11.329)\begin{bmatrix} 1 \\ 6.7 \end{bmatrix} = \begin{bmatrix} -22.658 \\ -151.8086 \end{bmatrix}$
4. **Update:** $\boldsymbol{\theta}_{\text{new}} = \begin{bmatrix} 0.049 \\ -0.34 \end{bmatrix} - 0.01 \begin{bmatrix} -22.658 \\ -151.8086 \end{bmatrix} = \begin{bmatrix} 0.27558 \\ 1.178086 \end{bmatrix}$

**Example B (Practice check from slide 11):** Let $\mathbf{x} = [1, 3.5]^T$, $y = 4.6$, $\boldsymbol{\theta} = [0.2, 0.4]^T$, and $\eta = 0.01$:

1. **Prediction:** $\hat{y} = 0.2(1) + 0.4(3.5) = 1.6$
2. **Loss:** $L = (1.6 - 4.6)^2 = (-3.0)^2 = 9.0$
3. **Gradient:** $L'_{\boldsymbol{\theta}} = 2(-3.0)\begin{bmatrix} 1 \\ 3.5 \end{bmatrix} = \begin{bmatrix} -6.0 \\ -21.0 \end{bmatrix}$
4. **Update:** $\boldsymbol{\theta}_{\text{new}} = \begin{bmatrix} 0.2 \\ 0.4 \end{bmatrix} - 0.01\begin{bmatrix} -6.0 \\ -21.0 \end{bmatrix} = \begin{bmatrix} 0.26 \\ 0.61 \end{bmatrix}$

### 1.4 Scaling Seamlessly to Multi-Feature Data (`advertising.csv`)

The primary advantage of vectorization is that **the update equations do not change when moving from 1 feature to $d$ features**. For the Advertising Sales problem (`TV`, `Radio`, `Newspaper` $\to$ `Sales`), the scalar model $\hat{y} = w_1 x_1 + w_2 x_2 + w_3 x_3 + b$ maps directly onto the identical 1-sample equations by defining 4-dimensional vectors:

$$\mathbf{x} = \begin{bmatrix} 1 \\ x_1 \\ x_2 \\ x_3 \end{bmatrix} \in \mathbb{R}^4, \qquad \boldsymbol{\theta} = \begin{bmatrix} b \\ w_1 \\ w_2 \\ w_3 \end{bmatrix} \in \mathbb{R}^4$$

For example, given `TV = 55.0`, `Radio = 34.0`, and `Newspaper = 62.0`, the augmented input vector is $\mathbf{x} = [1, 55.0, 34.0, 62.0]^T$ and the prediction remains $\hat{y} = \boldsymbol{\theta}^T \mathbf{x}$. Notice that in NumPy, because feature magnitudes in `advertising.csv` reach nearly $300$, single-sample SGD requires a much smaller learning rate (such as $\eta = 10^{-5}$) to prevent gradient updates from overshooting.

---

## 2. Vectorizing Linear Regression for Mini-Batches ($m$-Samples)

### 2.1 Computation Graph and Chain-Rule Derivation ($m = 2$)

In single-sample SGD, each gradient step relies on one noisy observation. In **mini-batch training** ($1 < m < N$), we sample $m$ examples $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^m$ (typically after shuffling each epoch) and minimize their average squared loss:

$$L = \frac{1}{m}\sum_{i=1}^{m} L^{(i)} = \frac{1}{m}\sum_{i=1}^{m} \left(\hat{y}^{(i)} - y^{(i)}\right)^2$$

For $m = 2$ with scalar model $\hat{y}^{(i)} = t^{(i)} + b$ where $t^{(i)} = w x^{(i)}$:

```mermaid
flowchart LR
    X1["x^(1)"] --> Mul1["*"]
    W["w"] --> Mul1
    Mul1 -->|"t^(1)"| Add1["+"]
    B["b"] --> Add1
    Add1 -->|"y_hat^(1)"| Sub1["(y_hat^(1) - y^(1))^2"]
    Y1["y^(1)"] --> Sub1
    Sub1 -->|"L^(1)"| Mean["L = (L^(1) + L^(2)) / m"]

    X2["x^(2)"] --> Mul2["*"]
    W --> Mul2
    Mul2 -->|"t^(2)"| Add2["+"]
    B --> Add2
    Add2 -->|"y_hat^(2)"| Sub2["(y_hat^(2) - y^(2))^2"]
    Y2["y^(2)"] --> Sub2
    Sub2 -->|"L^(2)"| Mean
```

Applying the chain rule along both branches and summing contributions at shared parameters $w$ and $b$:

- **Per-branch backward terms:**
  $$\frac{\partial L}{\partial L^{(i)}} = \frac{1}{m}, \qquad \frac{\partial L^{(i)}}{\partial \hat{y}^{(i)}} = 2\bigl(\hat{y}^{(i)} - y^{(i)}\bigr), \qquad \frac{\partial \hat{y}^{(i)}}{\partial t^{(i)}} = 1, \qquad \frac{\partial \hat{y}^{(i)}}{\partial b} = 1, \qquad \frac{\partial t^{(i)}}{\partial w} = x^{(i)}$$
- **Accumulated partial derivatives:**

$$\frac{\partial L}{\partial w} = \frac{1}{m}\sum_{i=1}^{m} 2 x^{(i)}\bigl(\hat{y}^{(i)} - y^{(i)}\bigr), \qquad \frac{\partial L}{\partial b} = \frac{1}{m}\sum_{i=1}^{m} 2\bigl(\hat{y}^{(i)} - y^{(i)}\bigr)$$

In vector form, this corresponds to averaging individual gradients:

$$\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \frac{\eta}{m}\sum_{i=1}^{m} L'_{\boldsymbol{\theta}}(i) = \boldsymbol{\theta} - \frac{\eta}{m}\sum_{i=1}^{m} 2\mathbf{x}^{(i)}\bigl(\hat{y}^{(i)} - y^{(i)}\bigr)$$

### 2.2 Eliminating the Sample Loop with Matrix Operations

Rather than looping $0 \le i < m$ in Python, we stack the $m$ augmented feature vectors as **rows** of a mini-batch matrix $X \in \mathbb{R}^{m \times (d+1)}$ and stack targets as a column vector $\mathbf{y} \in \mathbb{R}^{m \times 1}$. For $m = 2$ samples from `data/data.csv` ($x^{(1)} = 6.7, y^{(1)} = 9.1$ and $x^{(2)} = 4.6, y^{(2)} = 5.9$):

$$X = \begin{bmatrix} 1 & 6.7 \\ 1 & 4.6 \end{bmatrix} \in \mathbb{R}^{2 \times 2}, \qquad \mathbf{y} = \begin{bmatrix} 9.1 \\ 5.9 \end{bmatrix} \in \mathbb{R}^{2 \times 1}, \qquad \boldsymbol{\theta} = \begin{bmatrix} b \\ w \end{bmatrix} = \begin{bmatrix} 0.049 \\ -0.34 \end{bmatrix} \in \mathbb{R}^{2 \times 1}$$

#### Step 1 — Vectorized Forward Pass ($\hat{\mathbf{y}} = X\boldsymbol{\theta}$)

Multiplying $X \in \mathbb{R}^{m \times 2}$ by $\boldsymbol{\theta} \in \mathbb{R}^{2 \times 1}$ computes all $m$ predictions simultaneously:

$$\hat{\mathbf{y}} = \begin{bmatrix} \hat{y}^{(1)} \\ \hat{y}^{(2)} \end{bmatrix} = \begin{bmatrix} 1 & x^{(1)} \\ 1 & x^{(2)} \end{bmatrix} \begin{bmatrix} b \\ w \end{bmatrix} = X\boldsymbol{\theta} = \begin{bmatrix} -2.229 \\ -1.515 \end{bmatrix}$$

#### Step 2 — Element-Wise Loss via Hadamard Product

The squared loss vector $\mathbf{L}(\hat{\mathbf{y}}, \mathbf{y}) \in \mathbb{R}^{m \times 1}$ squares each residual element-wise using the **Hadamard product** ($\odot$):

$$\mathbf{L}(\hat{\mathbf{y}}, \mathbf{y}) = \begin{bmatrix} (\hat{y}^{(1)} - y^{(1)})^2 \\ (\hat{y}^{(2)} - y^{(2)})^2 \end{bmatrix} = (\hat{\mathbf{y}} - \mathbf{y}) \odot (\hat{\mathbf{y}} - \mathbf{y})$$

In NumPy, `np.multiply(y_hat - y, y_hat - y)` or `(y_hat - y) * (y_hat - y)` yields the loss per sample, and `np.mean(loss)` computes the scalar mini-batch objective $\frac{1}{m}\sum_{i=1}^m L^{(i)}$.

#### Step 3 — Gradient Accumulation: Why $X^T \mathbf{k}$ Instead of $\mathbf{k}^T X$?

Define the error-signal vector $\mathbf{k} = 2(\hat{\mathbf{y}} - \mathbf{y}) \in \mathbb{R}^{m \times 1}$:

$$\mathbf{k} = 2(\hat{\mathbf{y}} - \mathbf{y}) = \begin{bmatrix} 2(\hat{y}^{(1)} - y^{(1)}) \\ 2(\hat{y}^{(2)} - y^{(2)}) \end{bmatrix}$$

We want to multiply and accumulate each sample's $k^{(i)}$ against its corresponding row $[1, x^{(i)}]$ in $X$ to obtain the summed gradient vector $\left[\sum_i k^{(i)} \cdot 1,\; \sum_i k^{(i)} \cdot x^{(i)}\right]^T$. Two matrix products perform this inner product over the $m$ sample indices:

- **Option 1 ($\mathbf{k}^T X$):** $(1 \times m) \cdot (m \times 2) \to (1 \times 2)$ **row vector**:
  $$\mathbf{k}^T X = \begin{bmatrix} \sum_i 2(\hat{y}^{(i)} - y^{(i)}) & \sum_i 2 x^{(i)}(\hat{y}^{(i)} - y^{(i)}) \end{bmatrix}$$
- **Option 2 ($X^T \mathbf{k}$):** $(2 \times m) \cdot (m \times 1) \to (2 \times 1)$ **column vector**:
  $$X^T \mathbf{k} = \begin{bmatrix} 1 & 1 \\ x^{(1)} & x^{(2)} \end{bmatrix} \begin{bmatrix} 2(\hat{y}^{(1)} - y^{(1)}) \\ 2(\hat{y}^{(2)} - y^{(2)}) \end{bmatrix} = \begin{bmatrix} \sum_i 2(\hat{y}^{(i)} - y^{(i)}) \\[4pt] \sum_i 2 x^{(i)}(\hat{y}^{(i)} - y^{(i)}) \end{bmatrix} = \begin{bmatrix} \sum_i \frac{\partial L^{(i)}}{\partial b} \\[6pt] \sum_i \frac{\partial L^{(i)}}{\partial w} \end{bmatrix}$$

Because our parameter tensor $\boldsymbol{\theta}$ is stored as a $(2 \times 1)$ **column vector**, we must choose **Option 2 ($L'_{\boldsymbol{\theta}} = X^T \mathbf{k}$)** so that the subtraction $\boldsymbol{\theta} - \frac{\eta}{m} L'_{\boldsymbol{\theta}}$ operates on matching `(d+1, 1)` shapes without accidental broadcasting!

#### Step 4 — Parameter Update

$$\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \frac{\eta}{m} L'_{\boldsymbol{\theta}} = \boldsymbol{\theta} - \frac{\eta}{m} X^T \mathbf{k}$$

### 2.3 Worked Numerical Trace ($m = 2$ Mini-Batch)

With $X = \begin{bmatrix} 1 & 6.7 \\ 1 & 4.6 \end{bmatrix}$, $\mathbf{y} = \begin{bmatrix} 9.1 \\ 5.9 \end{bmatrix}$, $\boldsymbol{\theta} = \begin{bmatrix} 0.049 \\ -0.34 \end{bmatrix}$, $\eta = 0.01$, and $m = 2$:

1. **Predictions:** $\hat{\mathbf{y}} = X\boldsymbol{\theta} = \begin{bmatrix} -2.229 \\ -1.515 \end{bmatrix}$
2. **Hadamard loss:** $\mathbf{L} = (\hat{\mathbf{y}} - \mathbf{y}) \odot (\hat{\mathbf{y}} - \mathbf{y}) = \begin{bmatrix} (-11.329)^2 \\ (-7.415)^2 \end{bmatrix} = \begin{bmatrix} 128.346241 \\ 54.982225 \end{bmatrix}$ (mean $= 91.6642$)
3. **Error vector:** $\mathbf{k} = 2(\hat{\mathbf{y}} - \mathbf{y}) = \begin{bmatrix} -22.658 \\ -14.830 \end{bmatrix}$
4. **Accumulated gradient:**
   $$L'_{\boldsymbol{\theta}} = X^T \mathbf{k} = \begin{bmatrix} 1 & 1 \\ 6.7 & 4.6 \end{bmatrix} \begin{bmatrix} -22.658 \\ -14.830 \end{bmatrix} = \begin{bmatrix} -37.488 \\ -220.0266 \end{bmatrix}$$
5. **Parameter update:**
   $$\boldsymbol{\theta}_{\text{new}} = \begin{bmatrix} 0.049 \\ -0.34 \end{bmatrix} - \frac{0.01}{2} \begin{bmatrix} -37.488 \\ -220.0266 \end{bmatrix} = \begin{bmatrix} 0.23644 \\ 0.760133 \end{bmatrix}$$

```python
import numpy as np


def train_minibatch(
    design_matrix: np.ndarray,
    targets: np.ndarray,
    theta: np.ndarray,
    batch_size: int = 2,
    lr: float = 0.01,
    epochs: int = 20,
) -> tuple[np.ndarray, list[float]]:
    """Train linear regression via vectorized mini-batch gradient descent."""
    n_samples = design_matrix.shape[0]
    losses: list[float] = []
    for _ in range(epochs):
        for i in range(0, n_samples, batch_size):
            x_batch = design_matrix[i : i + batch_size, :]
            y_batch = targets[i : i + batch_size, :]

            y_hat = x_batch.dot(theta)
            loss = np.multiply(y_hat - y_batch, y_hat - y_batch)
            losses.append(float(np.mean(loss)))

            k = 2.0 * (y_hat - y_batch)
            gradients = x_batch.T.dot(k)
            theta = theta - lr * (gradients / batch_size)
    return theta, losses
```

---

## 3. Full-Batch ($N$-Sample) Vectorization and Training Trade-Offs

### 3.1 Full-Batch Matrix Equations

Setting the batch size to $m = N$ eliminates the sample loop entirely. Every epoch executes a single matrix forward pass and a single matrix backward pass over all $N$ samples in $X \in \mathbb{R}^{N \times (d+1)}$ and $\mathbf{y} \in \mathbb{R}^{N \times 1}$:

$$\begin{aligned}
\hat{\mathbf{y}} &= X\boldsymbol{\theta} \\
\mathbf{L}(\hat{\mathbf{y}}, \mathbf{y}) &= (\hat{\mathbf{y}} - \mathbf{y}) \odot (\hat{\mathbf{y}} - \mathbf{y}) \\
\mathbf{k} &= 2(\hat{\mathbf{y}} - \mathbf{y}) \\
L'_{\boldsymbol{\theta}} &= X^T \mathbf{k} \\
\boldsymbol{\theta} &\leftarrow \boldsymbol{\theta} - \frac{\eta}{N} L'_{\boldsymbol{\theta}}
\end{aligned}$$

On the 4-sample house dataset (`data/data.csv`) starting from $\boldsymbol{\theta}_0 = [0.049, -0.34]^T$ with $\eta = 0.01$:

- **After 1 full-batch step:** $\hat{\mathbf{y}} = [-2.229, -1.515, -1.141, -1.821]^T$, mean loss $= 72.2237$, $\boldsymbol{\theta}_1 = [0.21403, 0.5448615]^T$.
- **After 20 epochs:**
  - Mini-batch ($m = 2$, 40 updates): $\boldsymbol{\theta} \approx [0.29253, 1.23014]^T$
  - Full-batch ($N = 4$, 20 updates): $\boldsymbol{\theta} \approx [0.32972, 1.23759]^T$

```python
import numpy as np


def train_full_batch(
    design_matrix: np.ndarray,
    targets: np.ndarray,
    theta: np.ndarray,
    lr: float = 0.01,
    epochs: int = 20,
) -> tuple[np.ndarray, list[float]]:
    """Train linear regression via vectorized full-batch gradient descent."""
    n_samples = design_matrix.shape[0]
    losses: list[float] = []
    for _ in range(epochs):
        y_hat = design_matrix.dot(theta)
        loss = (y_hat - targets) * (y_hat - targets)
        losses.append(float(np.mean(loss)))

        k = 2.0 * (y_hat - targets)
        gradients = design_matrix.T.dot(k) / n_samples
        theta = theta - lr * gradients
    return theta, losses
```

### 3.2 Comparing 1-Sample, $m$-Sample, and $N$-Sample Training

| Strategy | Update Rule | Advantages | Disadvantages |
| :--- | :--- | :--- | :--- |
| **1-Sample (SGD)** | $\boldsymbol{\theta} - \eta \cdot 2\mathbf{x}(\hat{y} - y)$ | Simple to understand and implement; faster initial progress on large datasets; gradient noise can help escape shallow local optima or saddle points | Computationally expensive per epoch (no batch matrix acceleration); noisy gradient signal; may oscillate rather than converge tightly |
| **$m$-Sample (Mini-Batch)** | $\boldsymbol{\theta} - \frac{\eta}{m} X_B^T \mathbf{k}_B$ | Balances the robustness and escape behavior of 1-sample SGD with the vectorized efficiency of $N$-sample batch updates; fits neatly in CPU/GPU caches | Introduces an extra hyperparameter (batch size $m$) to tune |
| **$N$-Sample (Full-Batch)** | $\boldsymbol{\theta} - \frac{\eta}{N} X^T \mathbf{k}$ | Computationally efficient via full BLAS matrix multiplication; smooth, low-variance gradient; trivial parallelization across all samples | High memory footprint when $N$ is large; risk of premature convergence to poor local minima; slower parameter updates per epoch on massive datasets |

---

## 4. Proofs of Fundamental Matrix Properties

To reason confidently about vectorized derivations such as $X^T \mathbf{k}$ and $(X\boldsymbol{\theta})^T = \boldsymbol{\theta}^T X^T$, we verify three foundational matrix identities entry-wise.

### 4.1 Commutativity of Matrix Addition: $A + B = B + A$

Let $A, B \in \mathbb{R}^{m \times n}$ with entries $a_{ij}, b_{ij} \in \mathbb{R}$. Because matrix addition is defined element-wise and real addition is commutative ($a_{ij} + b_{ij} = b_{ij} + a_{ij}$):

$$A + B = \begin{bmatrix} a_{11} + b_{11} & \dots & a_{1n} + b_{1n} \\ \vdots & \ddots & \vdots \\ a_{m1} + b_{m1} & \dots & a_{mn} + b_{mn} \end{bmatrix} = \begin{bmatrix} b_{11} + a_{11} & \dots & b_{1n} + a_{1n} \\ \vdots & \ddots & \vdots \\ b_{m1} + a_{m1} & \dots & b_{mn} + a_{mn} \end{bmatrix} = B + A$$

### 4.2 Double Transpose Identity: $(A^T)^T = A$

Let $A \in \mathbb{R}^{m \times n}$. By definition of the transpose, $(A^T)_{ji} = A_{ij}$ for all $1 \le i \le m$ and $1 \le j \le n$. Applying transposition a second time yields:

$$\bigl((A^T)^T\bigr)_{ij} = (A^T)_{ji} = A_{ij}$$

Explicitly in matrix form:

$$(A^T)^T = \left(\begin{bmatrix} a_{11} & \dots & a_{1n} \\ \vdots & \ddots & \vdots \\ a_{m1} & \dots & a_{mn} \end{bmatrix}^T\right)^T = \begin{bmatrix} a_{11} & \dots & a_{m1} \\ \vdots & \ddots & \vdots \\ a_{1n} & \dots & a_{mn} \end{bmatrix}^T = \begin{bmatrix} a_{11} & \dots & a_{1n} \\ \vdots & \ddots & \vdots \\ a_{m1} & \dots & a_{mn} \end{bmatrix} = A$$

### 4.3 Identity Matrix Multiplication: $I_m A = A = A I_n$

Let $A \in \mathbb{R}^{m \times n}$, and let $I_n \in \mathbb{R}^{n \times n}$ denote the $n \times n$ identity matrix whose diagonal entries are $1$ and off-diagonal entries are $0$ (i.e., $(I_n)_{lj} = \delta_{lj}$). Computing entry $(i, j)$ of $A I_n$:

$$(A I_n)_{ij} = \sum_{l=1}^{n} a_{il} (I_n)_{lj} = a_{i1} \cdot 0 + \dots + a_{ij} \cdot 1 + \dots + a_{in} \cdot 0 = a_{ij}$$

Writing out the full matrix product:

$$A I_n = \begin{bmatrix} a_{11} & a_{12} & \dots & a_{1n} \\ a_{21} & a_{22} & \dots & a_{2n} \\ \vdots & \vdots & \ddots & \vdots \\ a_{m1} & a_{m2} & \dots & a_{mn} \end{bmatrix} \begin{bmatrix} 1 & 0 & \dots & 0 \\ 0 & 1 & \dots & 0 \\ \vdots & \vdots & \ddots & \vdots \\ 0 & 0 & \dots & 1 \end{bmatrix} = \begin{bmatrix} a_{11} & a_{12} & \dots & a_{1n} \\ a_{21} & a_{22} & \dots & a_{2n} \\ \vdots & \vdots & \ddots & \vdots \\ a_{m1} & a_{m2} & \dots & a_{mn} \end{bmatrix} = A$$

By the symmetric index argument using the left identity $I_m \in \mathbb{R}^{m \times m}$:

$$(I_m A)_{ij} = \sum_{l=1}^{m} (I_m)_{il} a_{lj} = a_{ij} \implies I_m A = A$$

*(Note: when $A$ is rectangular with $m \neq n$, the left identity $I_m$ and right identity $I_n$ have different dimensions $m \times m$ and $n \times n$; when $A$ is square, $I_m = I_n = I$ and $IA = A = AI$.)*

---

## Session Artifacts

- **Study Data:** [data/data.csv](data/data.csv), [data/advertising.csv](data/advertising.csv), and [data/README.md](data/README.md)
- **Notebook 01:** [01_one_sample_vectorization.ipynb](notebooks/01_one_sample_vectorization.ipynb) — Single-sample vectorized linear regression (`predict`, `gradient`, `update_weight`) on `data/data.csv`.
- **Notebook 02:** [02_mini_batch_m_samples_vectorization.ipynb](notebooks/02_mini_batch_m_samples_vectorization.ipynb) — Mini-batch ($m = 2$) matrix-vectorized linear regression with Hadamard loss and $X^T \mathbf{k}$ gradient accumulation.
- **Notebook 03:** [03_full_batch_n_samples_vectorization.ipynb](notebooks/03_full_batch_n_samples_vectorization.ipynb) — Full-batch ($N = 4$) matrix-vectorized linear regression and convergence comparison.
- **Notebook 04:** [04_advertising_1d_vector_sgd.ipynb](notebooks/04_advertising_1d_vector_sgd.ipynb) — Multi-feature Advertising Sales regression using 1D parameter vector `(4,)` and train/test split evaluation.
- **Notebook 05:** [05_advertising_2d_column_vector_sgd.ipynb](notebooks/05_advertising_2d_column_vector_sgd.ipynb) — Multi-feature Advertising Sales regression using 2D column-vector representation `(4, 1)` and parameter trajectory tracking.

---

## References

- Deisenroth, M. P., Faisal, A. A., & Ong, C. S. *Mathematics for Machine Learning*, Chapter 2 (Linear Algebra) & Chapter 5 (Vector Calculus).
- Strang, G. *Introduction to Linear Algebra*, Chapter 1–2 (Vectors, Matrices, and Matrix Operations).
- NumPy Linear Algebra & Array Broadcasting Documentation: <https://numpy.org/doc/stable/user/basics.broadcasting.html>
- James, G., Witten, D., Hastie, T., & Tibshirani, R. *An Introduction to Statistical Learning*, Chapter 3 (Linear Regression & Advertising Dataset).
