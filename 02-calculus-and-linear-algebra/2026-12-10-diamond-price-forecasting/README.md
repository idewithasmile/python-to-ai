# Diamond Price Forecasting

[Back to Module 02](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-10 · **Module:** 02 — Mathematics for Machine Learning (Calculus & Linear Algebra)  
**Format:** Textbook-grade study guide, end-to-end tabular ML pipeline, ordinal feature encoding, quantile outlier filtering, vectorized mini-batch Linear Regression, Streamlit deployment walkthrough, and two executable Jupyter notebooks

---

## Overview

Diamond valuation combines physical measurements with graded domain attributes—the **4Cs** (**Carat**, **Cut**, **Color**, **Clarity**) alongside geometric proportions (`depth`, `table`, `x`, `y`, `z`). In a traditional appraisal workflow, a gemologist inspects these attributes and estimates a market price manually. This session builds a complete, end-to-end **Diamond Price Forecasting** pipeline using **Linear Regression trained with Mini-Batch Gradient Descent** from scratch in NumPy, progressing from raw tabular data to a deployable interactive web application:

1. **Problem Framing & Pipeline Architecture:** Understanding how diamond attributes map to market value, why an automated pricing assistant supports domain experts, and structuring the five-stage ML lifecycle: *Collect Data → Explore & Prepare Data → Build Model → Evaluate → Deploy App*.
2. **Exploratory Data Analysis & Data Cleaning:** Inspecting `53,940` diamond records (`10` usable columns after dropping `Unnamed: 0`), visualizing feature distributions with histograms and scatter matrices, removing `20` physically impossible zero-dimension samples (`x = 0`, `y = 0`, or `z = 0`), and filtering extreme upper-tail outliers above the 99th percentile (`51,130` clean samples).
3. **Ordinal Encoding & Standardization:** Mapping ordered categorical grades (`cut`, `color`, `clarity`) to rank-preserving integers and applying leak-free $z$-score standardization using only training-set statistics ($\mu_{\text{train}}, \sigma_{\text{train}}$).
4. **Vectorized Mini-Batch Linear Regression:** Formulating the affine hypothesis $\hat{\mathbf{y}} = X\boldsymbol{\theta}$ with an augmented bias column, deriving the mini-batch Mean Squared Error (MSE) gradient, training over `1,000` epochs with batch size $m = 1{,}000$, and avoiding shape-broadcasting bugs during MSE/MAE evaluation.
5. **Model Persistence & Interactive Deployment:** Saving learned parameters (`x_mean`, `x_std`, `theta`) into a portable `.npz` archive and building a clean prediction function and Streamlit UI for real-time diamond valuation.

---

## Learning outcomes

By the end of this session, you should be able to:

- Explain the 4Cs and geometric features of the `diamonds.csv` dataset and design an end-to-end tabular regression pipeline.
- Encode ordered categorical variables (`cut`, `color`, `clarity`) into numeric ranks while preserving domain ordering.
- Detect and remove invalid records (zero physical dimensions) and upper-tail outliers using quantile thresholding (`< quantile(0.99)`).
- Perform leak-free 80/20 train-test splitting and $z$-score standardization, fitting $\mu$ and $\sigma$ exclusively on the training split.
- Implement vectorized Mini-Batch Gradient Descent for Linear Regression in NumPy and evaluate predictions using MSE and MAE without broadcasting errors.
- Serialize model normalization statistics and weights (`weight.npz`) for reproducible offline inference and interactive Streamlit deployment.

---

## Session Map

| Notebook | Focus | Key Implementations & Datasets |
| :--- | :--- | :--- |
| [01 · Diamond Price Forecasting (EDA, Preprocessing & Training)](notebooks/01_diamond_price_forecasting.ipynb) | Slides 1–20 | EDA histograms & scatter matrix on `diamonds.csv`, ordinal encoding, zero-dimension & 99th-percentile filtering, $z$-score normalization, vectorized mini-batch gradient descent, MSE/MAE evaluation, and artifact export |
| [02 · Model Inference & Streamlit Deployment](notebooks/02_deployment_and_streamlit_app.ipynb) | Slides 21–25 | Portable `predict_diamond_price` inference function, `weight.npz` / `data.npz` schema, single-sample & batch valuation tests, and complete English Streamlit `app.py` reference |

---

## 1. Problem Framing & End-to-End Pipeline

### 1.1 Domain Context: The 4Cs and Physical Dimensions

Diamonds are used across jewelry, precision cutting tools, and industrial electronics. Their market price is primarily governed by the **4Cs**:

- **Carat:** Weight of the diamond ($1\text{ carat} = 0.2\text{ g}$). Larger diamonds are exponentially rarer.
- **Cut:** Quality of angles, proportions, and facets (`Fair < Good < Very Good < Premium < Ideal`).
- **Color:** Absence of tint, graded from `J` (noticeable tint) to `D` (colorless).
- **Clarity:** Absence of internal inclusions or surface blemishes (`I1 < SI2 < SI1 < VS2 < VS1 < VVS2 < VVS1 < IF`).

In addition, `diamonds.csv` records five geometric measurements: `x` (length in mm), `y` (width in mm), `z` (depth in mm), `depth` ($2z / (x + y)$ as a percentage), and `table` (top facet width relative to widest point, in %).

### 1.2 Five-Stage ML Workflow

| Stage | Objective | Implementation |
| :---: | :--- | :--- |
| **1. Collect Data** | Acquire labeled historical diamond transactions | `diamonds.csv` (`53,940` rows, `11` raw columns) |
| **2. Explore & Prepare** | Clean invalid rows, encode categories, split, and scale | Drop `Unnamed: 0`, ordinal map, remove $0$-dims & $>99\%$ tail, 80/20 split, $z$-score |
| **3. Build Model** | Fit parametric linear mapping $\hat{y} = \mathbf{x}^T \boldsymbol{\theta}$ | Mini-Batch Gradient Descent minimizing MSE ($m = 1{,}000$, $\eta = 0.001$) |
| **4. Evaluate** | Quantify generalization error on unseen test diamonds | Compute test MSE and MAE with aligned `(N, 1)` shapes |
| **5. Deploy App** | Serve real-time predictions to gemologists or buyers | Load `weight.npz` (`x_mean`, `x_std`, `theta`) in a Streamlit web UI |

---

## 2. Data Exploration & Preparation

### 2.1 Ordinal Encoding of Categorical Features

Unlike nominal categories (such as city names) that require one-hot encoding, `cut`, `color`, and `clarity` have a **strict domain ordering**. We map each level to an integer rank so that larger integers correspond to higher quality:

| Feature | Mapping (Low $\rightarrow$ High) |
| :--- | :--- |
| `cut` | `Fair`: 0, `Good`: 1, `Very Good`: 2, `Premium`: 3, `Ideal`: 4 |
| `color` | `J`: 0, `I`: 1, `H`: 2, `G`: 3, `F`: 4, `E`: 5, `D`: 6 |
| `clarity` | `I1`: 0, `SI2`: 1, `SI1`: 2, `VS2`: 3, `VS1`: 4, `VVS2`: 5, `VVS1`: 6, `IF`: 7 |

### 2.2 Noise & Outlier Removal

Raw tabular datasets often contain measurement errors and extreme outliers that distort squared-error gradients:

1. **Zero-dimension records:** `20` rows have `x == 0`, `y == 0`, or `z == 0`, which is physically impossible for a 3D gemstone. Dropping them leaves `53,920` rows.
2. **Upper-tail quantile filtering:** Sequential filtering with `< quantile(0.99)` on `depth`, `table`, `x`, `y`, and `z` removes extreme measurement spikes (such as `y = 58.9 mm` or `z = 31.8 mm`), leaving **`51,130`** clean samples.

### 2.3 Train/Test Split & Leak-Free Standardization

We split the cleaned dataset 80/20 into **`40,904` training samples** and **`10,226` test samples**. Because features span vastly different scales (`carat` $\approx 0.8$ vs. `depth` $\approx 61.7$), gradient descent converges slowly without feature scaling. We apply **$z$-score standardization** using only training statistics:

$$x_{i, j}^{\text{norm}} = \frac{x_{i, j} - \mu_j}{\sigma_j}, \qquad \mu_j = \frac{1}{N_{\text{train}}} \sum_{i=1}^{N_{\text{train}}} x_{i, j}, \qquad \sigma_j = \sqrt{\frac{1}{N_{\text{train}}} \sum_{i=1}^{N_{\text{train}}} (x_{i, j} - \mu_j)^2}$$

> [!IMPORTANT]
> Both `X_train` and `X_test` must be standardized using $\mu_{\text{train}}$ and $\sigma_{\text{train}}$—never using test-set statistics—and the same $(\mu_{\text{train}}, \sigma_{\text{train}})$ vectors must be saved alongside $\boldsymbol{\theta}$ for inference.

---

## 3. Vectorized Mini-Batch Linear Regression

### 3.1 Hypothesis & Loss Function

Prepending a column of ones $1$ to each standardized 9-feature vector gives $X \in \mathbb{R}^{N \times 10}$ and parameter vector $\boldsymbol{\theta} \in \mathbb{R}^{10 \times 1}$ (where $\theta_0$ is the bias/intercept). For a mini-batch $(X_b, \mathbf{y}_b)$ of size $m$:

$$\hat{\mathbf{y}}_b = X_b \boldsymbol{\theta}, \qquad \mathcal{L}_{\text{MSE}}(\boldsymbol{\theta}) = \frac{1}{m} \sum_{i=1}^{m} (\hat{y}_i - y_i)^2 = \frac{1}{m} \| X_b \boldsymbol{\theta} - \mathbf{y}_b \|_2^2$$

Taking the matrix gradient with respect to $\boldsymbol{\theta}$:

$$\nabla_{\boldsymbol{\theta}} \mathcal{L}_{\text{MSE}}(\boldsymbol{\theta}) = \frac{2}{m} X_b^T (X_b \boldsymbol{\theta} - \mathbf{y}_b)$$

At each mini-batch step with learning rate $\eta = 0.001$, the parameters update via:

$$\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta \nabla_{\boldsymbol{\theta}} \mathcal{L}_{\text{MSE}}(\boldsymbol{\theta})$$

### 3.2 Engineering Pitfall: Silent NumPy Broadcasting in Evaluation

When computing `test_predictions = X_test.dot(theta)`, the output has shape `(10226, 1)`. If `y_test` is a 1D array of shape `(10226,)`, then `test_predictions - y_test` silently broadcasts into a `(10226, 10226)` pairwise difference matrix instead of an element-wise `(10226, 1)` residual vector! Always align target shapes explicitly (`y_test.reshape(-1, 1)` or `test_predictions.ravel()`) before computing MSE and MAE:

$$\text{MSE} = \frac{1}{N_{\text{test}}} \sum_{i=1}^{N_{\text{test}}} (\hat{y}_i - y_i)^2, \qquad \text{MAE} = \frac{1}{N_{\text{test}}} \sum_{i=1}^{N_{\text{test}}} |\hat{y}_i - y_i|$$

---

## 4. Model Persistence & Streamlit Deployment

To deploy the trained model in a lightweight web application (`app.py`), we save three NumPy arrays into `weight.npz`:

- `x_mean` — shape `(9,)`, training feature means
- `x_std` — shape `(9,)`, training feature standard deviations
- `theta` — shape `(10, 1)`, learned intercept + 9 feature weights

At inference time, a user's raw inputs `(carat, cut, color, clarity, depth, table, x, y, z)` undergo the exact same ordinal mapping, $z$-score scaling with `(x_mean, x_std)`, and bias concatenation `[1.0, ...]` before computing `input_vec.dot(theta)`.

---

## References

- [diamonds.csv Dataset Schema](data/README.md)
- [Notebook 01 · Diamond Price Forecasting](notebooks/01_diamond_price_forecasting.ipynb)
- [Notebook 02 · Model Inference & Streamlit Deployment](notebooks/02_deployment_and_streamlit_app.ipynb)
