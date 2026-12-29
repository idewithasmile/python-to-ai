# Statistics, Correlation, and Stereo Matching Practice Lab

[Back to Module 03](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-29 · **Module:** 03 — Probability & Mathematical Statistics for Data Science  
**Format:** Comprehensive review and hands-on practice lab covering descriptive statistics exercises (Mean, Median, Variance & Standard Deviation, Pearson Correlation Coefficient), the Correlation vs. Regression conceptual matrix, progressive stereo matching implementations (pixel-wise AD, vectorized AD, window-based SAD, Cosine Similarity, and Pearson Correlation costs), and a case study on stereo data costs under challenging weather and lighting—paired with an executable verification notebook.

---

## Overview

This practice lab turns the statistical foundations of Week 2 into tested Python implementations and evaluates them on stereo depth estimation:

1. **Exercises 1–4 — Core Descriptive Statistics:** Implement `compute_mean`, `compute_median`, `compute_std`, and `compute_correlation_coefficient` from scratch, verify against exact benchmark arrays, and review Bessel's correction ($n - 1$) plus the full **Correlation vs. Regression** distinction.
2. **Exercises 5–6 — Stereo Matching Pipeline (AD $\rightarrow$ SAD $\rightarrow$ Cosine $\rightarrow$ Correlation):** Build a stereo disparity matcher step by step—first pixel-wise and vectorized Absolute Difference (AD), then window-based SAD, then illumination-robust **Cosine Similarity**, and finally **Pearson Correlation Coefficient** matching cost.
3. **Case Study — Stereo Matching Under Difficult Conditions:** Examine why handcrafted costs degrade under glare, cast shadows, night scenes, and snow, and how learned feature transformations fused with Census/Rank costs and Guided Filtering (`DLP+Census+GF`) overcome those failure modes.

---

## Learning outcomes

By the end of this lab, you should be able to:

- Implement **mean**, **median** (odd and even lengths), **population/sample standard deviation**, and **Pearson correlation coefficient** from first principles and verify exact numerical outputs.
- Contrast **correlation** and **regression** across ten concrete dimensions (symmetry, randomness of $X$ and $Y$, equation fitting, curvilinear extension, and causal interpretation).
- Implement **vectorized AD** stereo cost-volume construction ($C_d = |L[:, d:W] - R[:, 0:W-d]|$) alongside **window-based SAD**, **Cosine**, and **Correlation** disparity estimators.
- Explain why **Cosine Similarity** is scale-invariant but offset-sensitive whereas **Pearson Correlation** is invariant to full positive affine illumination shifts ($ax + b$).
- Diagnose stereo failure modes under adverse driving conditions (glare, shadows, night, snow) and describe the offline/online workflow of learned stereo data costs.

---

## Session Map

```mermaid
flowchart LR
    Q12["1. Ex 1–2:\nMean & Median"] --> Q3["2. Ex 3:\nVariance, Std & Bessel"]
    Q3 --> Q4["3. Ex 4:\nPearson r & Corr vs. Reg"]
    Q4 --> Q56["4. Ex 5–6:\nAD / SAD / Cosine / Corr Stereo"]
    Q56 --> CS["5. Case Study:\nAdverse Lighting & Weather"]
```

| Artifact | Focus | Key Implementations |
| :--- | :--- | :--- |
| [01 · Statistics, Correlation & Stereo Lab](notebooks/01_statistics_correlation_stereo_lab.ipynb) | Worked exercises & stereo lab | Exact solutions & assertions for Q1–Q4 (`1.8`, `4.5`, `8.33`, `0.42`), vectorized AD, window SAD/Cosine/Correlation stereo disparity benchmark on synthetic stereo pairs with affine illumination distortion |

---

## 1. Worked Exercises 1–4: Descriptive Statistics & Correlation

### Exercise 1 — Mean

Given $X = \{2, 0, 2, 2, 7, 4, -2, 5, -1, -1\}$ ($N = 10$):

$$
\mu = \frac{1}{N}\sum_{i=1}^{N} x_i = \frac{18}{10} = \mathbf{1.8}.
$$

### Exercise 2 — Median

Given $X = \{1, 5, 4, 4, 9, 13\}$, sort ascending into $S = [1, 4, 4, 5, 9, 13]$ ($N = 6$, even):

$$
m = \frac{1}{2}\left(S_{N/2} + S_{N/2 + 1}\right) = \frac{4 + 5}{2} = \mathbf{4.5}.
$$

### Exercise 3 — Variance & Standard Deviation

Given $X = \{171, 176, 155, 167, 169, 182\}$ ($\mu = 170.0$, $N = 6$):

$$
\mathrm{Var}(X) = \frac{1}{N}\sum_{i=1}^{N}(x_i - \mu)^2 = \frac{416}{6} \approx 69.33, \qquad
\sigma = \sqrt{\mathrm{Var}(X)} \approx \mathbf{8.33}.
$$

*(Recall **Bessel's correction**: when estimating unknown population variance from a sample of size $n$ using $\bar{x}$, divide by $n - 1$ rather than $n$ so that $E[S^2] = \sigma^2$.)*

### Exercise 4 — Pearson Correlation Coefficient

Given $X = \{-2, -5, -11, 6, 4, 15, 9\}$ and $Y = \{4, 25, 121, 36, 16, 225, 81\}$ (notice $y_i = x_i^2$, a *non-linear* quadratic relationship):

$$
\rho_{XY} = \frac{N\sum x_i y_i - (\sum x_i)(\sum y_i)}{\sqrt{N\sum x_i^2 - (\sum x_i)^2}\,\sqrt{N\sum y_i^2 - (\sum y_i)^2}} \approx \mathbf{0.42}.
$$

Even though $Y$ is an exact deterministic function of $X$, Pearson's $r$ is only $0.42$ because $r$ measures **linear** association, not quadratic dependence!

### Correlation vs. Regression Comparison

| Dimension | Correlation | Regression |
| :--- | :--- | :--- |
| **When to use** | Summarize direction and strength of linear association | Predict, optimize, or explain response $Y$ from predictor $X$ |
| **Quantifies direction & strength** | Yes | Yes |
| **$X$ and $Y$ interchangeable?** | **Yes** | **No** |
| **Is $Y$ random? Is $X$ random?** | Both $X$ and $Y$ random | $Y$ random; $X$ treated as fixed/controlled predictor |
| **Prediction / Equation** | No | Yes ($y = \hat{f}(x)$) |
| **Curvilinear extension** | No (Pearson $r$ is strictly linear) | Yes (polynomial / non-linear regression) |
| **Cause and effect** | No | Attempts to model directional effect under design assumptions |

---

## 2. Worked Exercises 5–6: Stereo Matching with Cosine & Correlation Costs

Given rectified left and right views $L, R$ of size $H \times W$ and disparity range $D$:

1. **Method 1 — Pixel-wise & Vectorized AD:**
   $$C_1(\mathbf{p}, d) = |L(\mathbf{p}) - R(\mathbf{p} - d)|, \qquad d^* = \arg\min_{d \in \{0,\dots,D-1\}} C_1(\mathbf{p}, d).$$
   Vectorizing plane-by-plane computes $C_d = |L[:, d:W] - R[:, 0:W-d]|$ in a single NumPy slice per disparity level, eliminating nested $(y, x)$ loops.
2. **Method 2 — Window-based SAD:**
   $$C_2(\mathbf{p}, d) = \sum_{\mathbf{u} \in W_p} |L(\mathbf{u}) - R(\mathbf{u} - d)|.$$
3. **Method 3 — Cosine Similarity Matching Cost (Ex. 5):**
   $$C_3(\mathbf{p}, d) = \mathrm{cs}\bigl(L(W_p),\, R(W_{p-d})\bigr) = \frac{L(W_p) \cdot R(W_{p-d})}{\|L(W_p)\|\,\|R(W_{p-d})\|}, \qquad d^* = \arg\max_d C_3(\mathbf{p}, d).$$
   Invariance check: $\mathrm{cs}(a\mathbf{x}, b\mathbf{y}) = \mathrm{cs}(\mathbf{x}, \mathbf{y})$ for $ab > 0$, but $\mathrm{cs}(\mathbf{x}, \mathbf{y}) \neq \mathrm{cs}(\mathbf{x} + c, \mathbf{y} + d)$.
4. **Method 4 — Pearson Correlation Matching Cost (Ex. 6):**
   $$C_4(\mathbf{p}, d) = \rho\bigl(L(W_p),\, R(W_{p-d})\bigr), \qquad d^* = \arg\max_d C_4(\mathbf{p}, d).$$
   Mean-centering each patch before normalizing grants invariance to *both* brightness scaling and additive offset.

---

## 3. Case Study: Stereo Matching Under Difficult Conditions

Standard brightness-constancy assumptions break down in real outdoor driving environments (KITTI, Middlebury, HCI benchmarks) due to:

- **Headlight glare and blinking traffic arrows** creating asymmetric local saturation.
- **Deep cast shadows** (e.g., behind trucks or tunnels) suppressing contrast in one region while nearby asphalt stays bright.
- **Nighttime and heavy snow** introducing severe impulse noise and low signal-to-noise ratio.

To handle these factors without brittle hand-crafted thresholds, Nguyen, Nguyen, & Jeon (2017) proposed a hybrid **offline–online learned stereo data cost**:
- **Offline training:** Train an unsupervised multi-layer autoencoder on $9 \times 9$ image patches from unlabeled driving scenes to learn an illumination-robust transformation $\Psi^{(m)}(I)$.
- **Online matching:** Transform left and right images via $\Psi^{(m)}(I)$, compute $9 \times 9$ **Rank Transform** and **Census Transform** costs, fuse them into a combined data cost, and apply **Guided Filtering (`DLP+Census+GF`)** to preserve sharp object boundaries across shadows, glare, night, and snow.

---

## 4. Summary & References

- **Summary:** Always inspect distribution shape before summarizing (median resists outliers, sample variance needs $n-1$, Pearson $r$ captures linear—not quadratic—structure), and match stereo cost functions to the expected lighting physics.
- **References:**
  - Nguyen, V. D., Nguyen, H. V., & Jeon, J. W. (2017). *Robust Stereo Data Cost With a Learning Strategy*. IEEE Transactions on Intelligent Transportation Systems, 18(2), 248–258.
  - Scharstein, D. & Szeliski, R. *Middlebury Stereo Vision Benchmark*: <https://vision.middlebury.edu/stereo/>
