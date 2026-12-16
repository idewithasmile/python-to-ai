# Tabular Data Project: Sales Prediction (Linear and Non-Linear Regressions)

[Back to Module 02](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-16 · **Module:** 02 — Mathematics for Machine Learning (Calculus & Linear Algebra)  
**Format:** Textbook-grade study guide covering linear regression limitations, nonlinear basis transformations, univariate and multivariable polynomial regression (with and without interaction terms), categorical encoding, and degree selection via cross-validation, paired with two executable notebooks and real tabular datasets (`Salaries.csv` and `Fish.csv`).

---

## Overview

A standard linear regression model predicts a target as a weighted linear combination of the raw input features. While simple, interpretable, and convex under mean squared error (MSE), strict linearity fails whenever real-world targets curve exponentially, saturatively, or multiplicatively with respect to inputs—such as executive compensation across seniority levels or fish body mass scaling with cubic length dimensions.

**Polynomial regression** resolves this limitation without abandoning the clean optimization geometry of linear regression. By mapping raw features $\mathbf{x}$ through a **nonlinear basis function** $\psi(\mathbf{x})$ (powers and cross-product interaction terms), the model becomes **nonlinear in the inputs** yet remains **linear in the parameters $\boldsymbol{\theta}$**.

This session walks from first principles through:

1. **Linear Regression & Gradient Descent Recap:** Hypothesis formulation, MSE loss, analytical gradients, and learning-rate sensitivity.
2. **Nonlinear & Polynomial Basis Expansion:** Constructing degree-$d$ design matrices $\mathbf{X}_{\text{poly}}$ and fitting exponential compensation curves (`Salaries.csv`).
3. **Model Selection & Boundary Sensitivity:** Recognizing underfitting vs. overfitting as degree $d$ increases and using $K$-fold cross-validation to select optimal degree.
4. **Multivariable Polynomial Regression:** Comparing pure-power expansions (simple approach) with full interaction-term expansions (advanced approach) on the multi-species `Fish.csv` dataset with one-hot encoding.

---

## Learning outcomes

By the end of this session, you should be able to:

- Explain why polynomial regression is **nonlinear in the features** yet still **linear in the parameters**, enabling the same MSE gradient descent and closed-form solvers as ordinary linear regression.
- Derive the vectorized MSE loss and gradient $\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}) = \frac{2}{N}\mathbf{X}^\top(\mathbf{X}\boldsymbol{\theta} - \mathbf{y})$ and diagnose slow, optimal, and diverging learning rates.
- Engineer univariate and multivariable polynomial features both with pure powers and with cross-feature interaction terms (e.g., $a^2, b^2, ab, a, b, 1$).
- Encode categorical variables using **one-hot encoding** vs. **label encoding**, explaining why nominal categories should not introduce spurious ordinal relationships.
- Evaluate regression fits using the coefficient of determination $R^2$ and select polynomial degree via **$K$-fold cross-validation** to balance bias, variance, and boundary instability.

---

## Session Map

```mermaid
flowchart LR
    A["Raw Tabular Features (X)"] --> B["EDA & Categorical Encoding\n(One-Hot Encoding)"]
    B --> C["Basis Expansion psi(X)\n(Pure Powers vs. Interactions)"]
    C --> D["Linear-in-Parameters Model\ny_hat = X_poly theta"]
    D --> E["MSE Gradient Descent &\nR^2 Evaluation"]
    E --> F["Degree Selection\n(K-Fold Cross-Validation)"]
```

| Artifact | Focus | Description |
| :--- | :--- | :--- |
| [01 · Nonlinear Regression (`Salaries`)](notebooks/01_nonlinear_regression_salaries.ipynb) | Univariate polynomial regression | Compares linear ($d=1$), quadratic ($d=2$), and cubic ($d=3$) gradient descent fits with $R^2$ and curve plots |
| [02 · Multivariate Nonlinear Regression (`Fish`)](notebooks/02_multivariate_nonlinear_regression_fish.ipynb) | Multivariable & categorical features | EDA correlation heatmap, one-hot vs. label encoding, pure-power vs. full-interaction degree-2 expansion, train/test $R^2$ |
| [Dataset Schema Card](data/README.md) | Data documentation | Schemas, row counts, and notes for `Salaries.csv` (10 rows) and `Fish.csv` (159 rows) |

---

## 1. Linear Regression Recap and Limitations

### 1.1 Vectorized Model and Gradient Descent

Given $N$ observations $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^{N}$ with design matrix $\mathbf{X} \in \mathbb{R}^{N \times (m+1)}$ (including a leading column of ones for the intercept $\theta_0$), target vector $\mathbf{y} \in \mathbb{R}^N$, and parameter vector $\boldsymbol{\theta} \in \mathbb{R}^{m+1}$:

$$
\hat{\mathbf{y}} = \mathbf{X}\boldsymbol{\theta}, \qquad
J(\boldsymbol{\theta}) = \frac{1}{N}\sum_{i=1}^{N}\bigl(\hat{y}^{(i)} - y^{(i)}\bigr)^2 = \frac{1}{N}\|\mathbf{X}\boldsymbol{\theta} - \mathbf{y}\|_2^2.
$$

Differentiating with respect to $\boldsymbol{\theta}$ gives the gradient and batch gradient descent update with learning rate $\eta > 0$:

$$
\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}) = \frac{2}{N}\mathbf{X}^\top(\mathbf{X}\boldsymbol{\theta} - \mathbf{y}), \qquad
\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta\,\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}).
$$

**Learning-rate regimes:**
- **Too small ($\eta$):** Steady loss reduction, but excessively slow convergence.
- **Well-tuned ($\eta$):** Rapid, smooth convergence toward the global minimum.
- **Too large ($\eta$):** Overshooting oscillations or divergence.

**Evaluation metric ($R^2$ score):**

$$
R^2 = 1 - \frac{\mathrm{RSS}}{\mathrm{TSS}} = 1 - \frac{\sum_{i=1}^N (\hat{y}^{(i)} - y^{(i)})^2}{\sum_{i=1}^N (y^{(i)} - \bar{y})^2}.
$$

### 1.2 Fundamental Limitation

Ordinary linear regression assumes the target responds linearly to each input feature. On curved data—such as position level vs. salary rising from \$45,000 at level 1 to \$1,000,000 at level 10—a straight line systematically underfits both the middle and the extremes.

---

## 2. Nonlinear & Polynomial Regression

### 2.1 Basis Function Transformation

Nonlinear regression captures curves using flexible model families (polynomials, exponentials, sinusoids, step functions). In **polynomial regression** of degree $d$, a scalar input $\varphi(i)$ is transformed by the polynomial **basis function**:

$$
\psi\bigl(\varphi(i)\bigr) = \begin{bmatrix} 1 & \varphi(i) & \varphi(i)^2 & \cdots & \varphi(i)^d \end{bmatrix}^\top.
$$

The prediction becomes:

$$
\hat{y}^{(i)} = \theta_0 + \theta_1\,\varphi(i) + \theta_2\,\varphi(i)^2 + \cdots + \theta_d\,\varphi(i)^d = \boldsymbol{\theta}^\top \psi\bigl(\varphi(i)\bigr).
$$

> [!IMPORTANT]
> **Key insight:** Even though $\hat{y}$ is a degree-$d$ *nonlinear* curve of the raw feature $x$, it remains strictly **linear in $\boldsymbol{\theta}$**. Once the polynomial design matrix $\mathbf{X}_{\text{poly}}$ is constructed, standard linear regression training (gradient descent or the normal equations) applies unchanged.

### 2.2 Degree Selection, Overfitting, and Boundary Instability

| Degree Regime | Typical Behavior | Training Error | Out-of-Sample Error |
| :--- | :--- | :---: | :---: |
| **Too low ($d = 1$)** | Underfitting; cannot bend to follow trend | High | High |
| **Appropriate ($d = 2, 3$)** | Captures underlying signal cleanly | Low | Lowest |
| **Too high ($d = 9+$)** | Overfitting; oscillates through noise | Near zero | Very high |

The recommended strategy is **$K$-fold cross-validation**: fit each candidate degree on training folds and select the degree with the lowest validation error.

> [!WARNING]
> **Boundary sensitivity:** Higher-degree polynomials are inherently sensitive to stochastic noise—especially near the edges of the training domain where data is sparser—and extrapolate dangerously outside observed feature ranges. Also, raw powers $x^d$ span vastly different scales, so feature standardization (or tiny learning rates) is essential for stable gradient descent.

---

## 3. Multivariable Polynomial Regression & Encoding

When predicting a target from $m$ features simultaneously (e.g., fish `Weight` from body measurements and `Species`), two expansion strategies arise for degree $d = 2$:

| Approach | Example for Two Features $(a, b)$ | Feature Count for $m$ Features ($d=2$, excl. bias) | Captures Cross-Feature Interactions? |
| :--- | :--- | :---: | :---: |
| **Simple (pure powers)** | $1, a, b, a^2, b^2$ | $2m$ | No |
| **Advanced (full expansion)** | $1, a, b, a^2, ab, b^2$ | $\binom{m+2}{2} - 1 = \frac{m(m+3)}{2}$ | Yes ($ab$ terms) |

For physical quantities such as mass (which scales with $\text{length} \times \text{height} \times \text{width}$), **interaction terms** provide far stronger inductive alignment than pure powers alone.

### 3.1 Encoding Categorical Features

For nominal categories like fish species (`Bream`, `Parkki`, `Perch`, `Pike`, `Roach`, `Smelt`, `Whitefish`):

- **Label encoding** assigns arbitrary integers (`0, 1, 2, ...`), which falsely implies ordering and equal spacing (`Perch - Parkki = Parkki - Bream`) inside a linear/polynomial model.
- **One-hot encoding** creates binary indicator columns (e.g., `[1, 0, 0]`, `[0, 1, 0]`, `[0, 0, 1]`), allowing the regression model to fit a separate intercept shift per species without spurious ordering.

---

## 4. Summary & References

- **Basis expansion unlocks nonlinearity:** Mapping inputs through $\psi(\mathbf{x})$ transforms curved relationships into a linear-in-parameters regression problem.
- **Interactions and encoding matter:** One-hot encoding handles nominal categories cleanly, while full polynomial interactions model multiplicative physical effects at the cost of faster feature growth.
- **Always validate degree:** Use train/test splits or $K$-fold cross-validation to prevent overfitting and watch for boundary instability.
- **References:**
  - Bishop, C. M. *Pattern Recognition and Machine Learning*, Chapter 3 (Linear Models for Regression).
  - James, G., Witten, D., Hastie, T., & Tibshirani, R. *An Introduction to Statistical Learning*, Chapter 7 (Moving Beyond Linearity).
  - scikit-learn `PolynomialFeatures` documentation: <https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html>
