# Statistics

[Back to Module 03](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-24 · **Module:** 03 — Probability & Mathematical Statistics for Data Science  
**Format:** Textbook-grade study guide covering distributions and histograms, population vs. sample statistics (Bessel's correction), expectation, variance and local-std image texture, covariance and Pearson correlation, and **information theory** (Shannon entropy, cross-entropy, KL-divergence, and cross-entropy loss in deep learning), paired with an executable verification notebook.

---

## Overview

Descriptive statistics summarizes what data looks like; **information theory** quantifies how much surprise, uncertainty, or mismatch exists between probability distributions. Together, they supply both the exploratory diagnostics (histograms, mean, variance, correlation) and the primary optimization objective (**cross-entropy loss**) used across modern machine learning classifiers.

This session develops four connected pillars:

1. **Distributions & Sampling:** Moving from overlapping dot plots to histograms, refining bin widths, and distinguishing **population parameters** ($\mu, \sigma^2$) from **sample statistics** ($\bar{x}, s^2$).
2. **Center & Spread:** Arithmetic mean / expectation $E[X]$, variance $\mathrm{Var}(X) = E[X^2] - (E[X])^2$, standard deviation $\sigma$, and applying local standard deviation to extract image texture maps.
3. **Association:** Covariance $\mathrm{Cov}(X, Y)$ and scale-normalized **Pearson correlation coefficient** $r \in [-1, 1]$.
4. **Information Theory for ML:** Shannon **Entropy** $H(p)$, **Cross-Entropy** $H(p, q)$, **Kullback–Leibler (KL) Divergence** $D_{\mathrm{KL}}(p \| q) = H(p, q) - H(p)$, and why supervised classification collapses Cross-Entropy to **Negative Log-Likelihood (NLL)**.

---

## Learning outcomes

By the end of this session, you should be able to:

- Construct and interpret **histograms**, explain how bin width controls resolution vs. noise, and distinguish **population parameters** ($\mu, \sigma^2$) from **sample estimates** ($\bar{x}, s^2$ with Bessel's $n - 1$ denominator).
- Compute **mean** ($E[X]$), **variance** (both definition and shortcut $E[X^2] - (E[X])^2$), and **standard deviation**, and use local standard deviation to highlight textured regions in an image.
- Compute **covariance** and **Pearson correlation coefficient ($r$)** on paired observations (worked height–weight example) and explain why correlation removes unit dependence.
- Derive and compute **Shannon Entropy ($H(p)$)**, **Cross-Entropy ($H(p, q)$)**, and **KL-Divergence ($D_{\mathrm{KL}}(p \| q)$)**, explaining non-negativity ($D_{\mathrm{KL}} \ge 0$) and asymmetry ($D_{\mathrm{KL}}(p \| q) \ne D_{\mathrm{KL}}(q \| p)$).
- Show why minimizing Cross-Entropy on one-hot supervised labels is mathematically equivalent to minimizing **Negative Log-Likelihood ($-\log q_{\text{target}}$)**.

---

## Session Map

```mermaid
flowchart LR
    D["Histograms &\nPopulation vs. Sample"] --> M["Mean E[X], Variance Var(X)\n& Local-Std Image Texture"]
    M --> C["Covariance &\nPearson Correlation (r)"]
    C --> I["Information Theory:\nEntropy H(p) -> Cross-Entropy H(p, q)\n-> KL-Divergence D_KL(p || q)"]
```

| Notebook | Focus | Key Implementations |
| :--- | :--- | :--- |
| [01 · Descriptive Statistics & Information Theory](notebooks/01_descriptive_statistics_and_information_theory.ipynb) | Statistics + ML loss theory | Histogram bin comparison, population vs. sample variance, local-std texture map on a synthetic image, worked height–weight covariance/correlation, Entropy, Cross-Entropy, KL-Divergence asymmetry check, and NLL loss |

---

## 1. Distributions, Histograms, and Sampling

Suppose we measure the heights of 30 students in a classroom. Plotting raw points on a 1D line causes overlaps; grouping values into equal-width **bins** and stacking counts yields a **histogram**.

- **Bin-width trade-off:** Bins that are too wide hide structure across large populations (e.g., 500 or millions of students); bins that are too narrow yield noisy spikes on small samples.
- **Estimating probabilities:** With total count $N = 30$ and $3$ students taller than `1.80 m`, $P(X > 1.80) = 3/30 = 0.10$. For continuous Gaussian curves, probability equals the **area under the curve** (CDF integral).
- **Population vs. sample:** Because measuring an entire population is usually infeasible, we estimate unknown **population parameters** ($\mu, \sigma^2$) from **sample statistics** ($\bar{x}, s^2$).

---

## 2. Mean, Variance, Standard Deviation & Image Texture

### 2.1 Mean and Expectation

For equally weighted observations $X = \{x_1, \dots, x_N\}$ (or discrete PMF $P_X$):

$$
\mu = \frac{1}{N}\sum_{i=1}^{N} x_i, \qquad E[X] = \sum_{i} x_i\,P_X(x_i).
$$

**Worked example:** $X = \{2, 8, 5, 4, 1, 4\}$ has $\mu = 24/6 = 4$, identical to $E[X] = 2(1/6) + 8(1/6) + 5(1/6) + 4(2/6) + 1(1/6) = 4$.

### 2.2 Population vs. Sample Variance (Bessel's Correction)

$$
\sigma^2 = \frac{1}{N}\sum_{i=1}^{N}(x_i - \mu)^2 \quad (\text{population}), \qquad
s^2 = \frac{1}{n - 1}\sum_{i=1}^{n}(x_i - \bar{x})^2 \quad (\text{sample, unbiased}).
$$

Expanding the expectation gives the classic computational identity:

$$
\mathrm{Var}(X) = E\!\left[(X - E[X])^2\right] = E[X^2] - \bigl(E[X]\bigr)^2, \qquad \sigma = \sqrt{\mathrm{Var}(X)}.
$$

**Worked example:** For $X = \{5, 3, 6, 7, 4\}$ ($\mu = 5$), population variance is $\frac{0 + 4 + 1 + 4 + 1}{5} = 2.0$ and standard deviation is $\sigma = \sqrt{2} \approx 1.414$.

> [!TIP]
> **Image texture detection:** Computing the local **standard deviation** inside a sliding window (e.g., $7 \times 7$) around every pixel separates **flat/smooth regions** (low $\sigma$) from **edges and rich textures** (high $\sigma$).

---

## 3. Covariance and Pearson Correlation

To measure whether two variables $(x, y)$ move together linearly:

$$
\mathrm{Cov}(x, y) = \frac{1}{n - 1}\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y}), \qquad
r = \mathrm{Corr}(x, y) = \frac{\mathrm{Cov}(x, y)}{\sqrt{s_x^2}\,\sqrt{s_y^2}} \in [-1, 1].
$$

- **Why Pearson $r$ beats raw covariance:** Covariance carries units (e.g., `cm × kg`), making magnitude hard to interpret. Dividing by the product of standard deviations normalizes $r$ to $[-1, 1]$:
  - $r \approx +1$: strong positive linear relationship.
  - $r \approx 0$: no linear relationship.
  - $r \approx -1$: strong negative linear relationship.
- **Worked example (Height vs. Weight):** With Heights `[155, 160, 165, 170, 175]` ($\bar{x} = 165$, $s_x^2 = 62.5$) and Weights `[63, 68, 71, 77, 80]` ($\bar{y} = 71.8$, $s_y^2 = 46.7$), $\mathrm{Cov}(x, y) = 53.75$ and $r = \frac{53.75}{\sqrt{62.5 \times 46.7}} \approx \mathbf{0.995}$.

---

## 4. Information Theory: Entropy, Cross-Entropy & KL-Divergence

### 4.1 Shannon Entropy

**Entropy** $H(p)$ measures the average number of bits of information (or uncertainty) gained from a sample drawn from distribution $p$:

$$
H(p) = -\sum_{i} p_i \log_2(p_i).
$$

- **2 equiprobable classes** ($0.5, 0.5$): $H(p) = 1$ bit.
- **8 equiprobable classes** ($1/8$ each): $H(p) = \log_2(8) = 3$ bits.
- **Skewed binary distribution** ($0.75, 0.25$): $H(p) = -0.75\log_2(0.75) - 0.25\log_2(0.25) \approx 0.811$ bits (more predictable $\Rightarrow$ lower entropy).

### 4.2 Cross-Entropy

If the true distribution is $p$ but we encode (or model) outcomes assuming predicted distribution $q$, the average message length is the **Cross-Entropy**:

$$
H(p, q) = -\sum_{i} p_i \log_2(q_i).
$$

With an 8-class true distribution $p = [0.35, 0.35, 0.10, 0.10, 0.04, 0.04, 0.01, 0.01]$ ($H(p) \approx 2.23$ bits):
- A naive uniform 3-bit code yields $H(p, q) = 3.00$ bits.
- A well-matched variable-length code (`2, 2, 3, 3, 4, 4, 5, 5` bits) achieves $H(p, q) = 2.42$ bits.
- A **reversed** mismatched code pays $H(p, q) = 4.58$ bits!

### 4.3 Kullback–Leibler (KL) Divergence

The excess bits paid by using $q$ instead of $p$ is the **KL-Divergence**:

$$
D_{\mathrm{KL}}(p \| q) = H(p, q) - H(p) = \sum_{i} p_i \log\!\left(\frac{p_i}{q_i}\right).
$$

**Two critical properties:**
1. **Non-negativity (Gibbs' inequality):** $D_{\mathrm{KL}}(p \| q) \ge 0$, with equality iff $p = q$.
2. **Asymmetry:** In general, $D_{\mathrm{KL}}(p \| q) \ne D_{\mathrm{KL}}(q \| p)$.

### 4.4 Cross-Entropy Loss in Supervised Classification

In single-label classification, the ground-truth distribution $p$ is **one-hot** ($p_k = 1$ for the true class $k$, and $0$ everywhere else), so $H(p) = 0$. Therefore, Cross-Entropy simplifies directly to **Negative Log-Likelihood (NLL)**:

$$
\mathcal{L}_{\mathrm{CE}}(p, q) = -\sum_{i} p_i \log(q_i) = -\log(q_k).
$$

*(Note: ML frameworks use the natural logarithm $\ln$ rather than $\log_2$; both differ only by the constant factor $1/\ln 2$ and have identical minima.)*

---

## 5. Summary & References

- **Descriptive statistics:** Histograms visualize distributions; sample variance uses $n - 1$; Pearson $r$ normalizes covariance to $[-1, 1]$.
- **Information theory powers training:** $H(p, q) = H(p) + D_{\mathrm{KL}}(p \| q)$, so minimizing Cross-Entropy directly minimizes the KL-divergence between predicted probabilities $q$ and true targets $p$.
- **References:**
  - Shannon, C. E. (1948). *A Mathematical Theory of Communication*. Bell System Technical Journal.
  - Goodfellow, I., Bengio, Y., & Courville, A. *Deep Learning*, Chapter 3 (Information Theory).
  - Wasserman, L. *All of Statistics*. Springer.
