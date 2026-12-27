# Template Matching (Cosine Similarity vs. Correlation Coefficient)

[Back to Module 03](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-27 · **Module:** 03 — Probability & Mathematical Statistics for Data Science  
**Format:** Textbook-grade study guide covering population vs. sample variance (with Bessel's correction proof), covariance vs. correlation, Pearson's correlation coefficient (invariance proofs and implementation), Normalized Cross-Correlation (NCC) template matching and tracking, and binocular stereo depth matching comparing AD/SAD, Cosine Similarity, and Pearson Correlation under illumination changes—paired with three clean, portable notebooks and local image assets.

---

## Overview

When matching an image patch across video frames or finding corresponding pixels between left and right stereo cameras, raw pixel differences ($L_1$ or $L_2$) break down immediately whenever lighting, exposure, or camera gain differs between views.

This session builds the statistical machinery that makes visual matching robust to illumination shifts:

1. **Sample Variance & Bessel's Correction:** Why sample variance divides by $n - 1$ instead of $n$, proven rigorously from $E[S_*^2] = \frac{n-1}{n}\sigma^2$.
2. **Covariance vs. Correlation Coefficient:** Why raw covariance detects trend direction ($\mathrm{Cov} > 0$, $< 0$, $= 0$) but fails on scale interpretability, and how Pearson's $r$ normalizes covariance into $[-1, +1]$.
3. **Invariance Properties & Template Matching (NCC):** Proving why Pearson correlation is invariant to *both* scaling and offset ($u = ax + b, v = cy + d$ for $a, c > 0$) and applying `cv2.TM_CCOEFF_NORMED` to patch matching and live object tracking.
4. **Stereo Matching (Cosine vs. Correlation):** Deriving stereo depth triangulation $Z = \frac{Bf}{x_l - x_r}$, implementing vectorized AD, SAD, Cosine Similarity, and Pearson Correlation cost volumes, and contrasting their sensitivity to multiplicative gain versus additive brightness offsets.

---

## Learning outcomes

By the end of this session, you should be able to:

- Prove why dividing sample variance by $n$ underestimates true population variance $\sigma^2$ and derive **Bessel's correction** ($n - 1$).
- Distinguish **correlation** (symmetric linear strength $r \in [-1, 1]$) from **regression** (directional predictive modeling $y = f(x)$) and select among Pearson, Spearman, Point-biserial, Cramér's $V$, and Kendall's $\tau$.
- Explain the scale sensitivity of **covariance** and prove that **Pearson correlation** satisfies $-1 \le \rho_{xy} \le 1$ and affine invariance $\rho_{xy} = \rho_{ax+b,\,cy+d}$ ($a, c > 0$).
- Implement **Normalized Cross-Correlation (NCC)** template matching (`cv2.matchTemplate` with `TM_CCOEFF_NORMED`) and real-time bounding-box tracking.
- Derive binocular depth $Z = \frac{Bf}{d}$ from rectified stereo geometry and compare **AD/SAD**, **Cosine Similarity**, and **Pearson Correlation** matching costs under brightness shifts.

---

## Session Map

```mermaid
flowchart LR
    V["1. Variance & Bessel\n(n - 1 Unbiased Proof)"] --> C["2. Covariance -> Pearson r\n(Scale & Shift Invariance)"]
    C --> T["3. Patch & Template Matching\n(NCC / TM_CCOEFF_NORMED)"]
    T --> S["4. Stereo Depth Matching\n(AD -> SAD -> Cosine -> Corr)"]
```

| Artifact | Focus | Key Implementations |
| :--- | :--- | :--- |
| [01 · Pearson Correlation & Invariance](notebooks/01_pearson_correlation_and_invariance.ipynb) | Summary stats & proofs | Mean, median, range, Bessel's correction simulation, from-scratch Pearson $r$ vs. `np.corrcoef` & `scipy.stats.pearsonr`, and affine-invariance verification |
| [02 · Patch & Template Matching](notebooks/02_patch_and_template_matching.ipynb) | NCC & object tracking | Pairwise correlation on `../data/images/patch1..4.png`, linear intensity invariance, `cv2.matchTemplate` on `../data/scene.png` & `../data/template.png`, and webcam NCC tracking template |
| [03 · Stereo Matching: Cosine vs. Correlation](notebooks/03_stereo_matching_cosine_vs_correlation.ipynb) | Depth disparity estimation | Vectorized AD, window SAD, Cosine Similarity, and Pearson Correlation cost volumes on `../data/stereo_left.png` & `../data/stereo_right.png` |
| [Dataset Schema Card](data/README.md) | Asset documentation | Descriptions of all traffic-sign patches, template matching scene, and stereo test pair |

---

## 1. Mean, Variance, and Bessel's Correction

For a population of size $N$ with mean $\mu$ and a sample of size $n$ with sample mean $\bar{x}$:

$$
\sigma^2 = \frac{1}{N}\sum_{i=1}^{N}(x_i - \mu)^2, \qquad
S^2 = \frac{1}{n - 1}\sum_{i=1}^{n}(x_i - \bar{x})^2.
$$

**Why divide by $n - 1$ instead of $n$?**  
Sample points are always slightly closer to their own sample mean $\bar{x}$ than to the true population mean $\mu$: $\sum_{i=1}^n (x_i - \bar{x})^2 \le \sum_{i=1}^n (x_i - \mu)^2$. Expanding the uncorrected sample estimator $S_*^2 = \frac{1}{n}\sum_{i=1}^n (X_i - \bar{X})^2$ yields:

$$
E[S_*^2] = \frac{1}{n}\sum_{i=1}^{n} E[X_i^2] - E[\bar{X}^2] = \left(\mu^2 + \sigma^2\right) - \left(\mu^2 + \frac{\sigma^2}{n}\right) = \frac{n - 1}{n}\sigma^2.
$$

Multiplying by $\frac{n}{n - 1}$ removes the bias, giving $E[S^2] = \sigma^2$.

---

## 2. Correlation vs. Regression & Covariance

- **Correlation ($r$):** Symmetric measure of linear association direction and strength between two random variables $X$ and $Y$. Swapping $X$ and $Y$ does not change $r$.
- **Regression ($R^2$):** Asymmetric model describing how an independent variable $X$ predicts a dependent variable $Y$ via a fitted equation.

### Choosing the Right Correlation Coefficient

| Coefficient | Relationship | Measurement Levels | Distribution Assumption |
| :--- | :--- | :--- | :--- |
| **Pearson's $r$** | Linear | Two quantitative (interval/ratio) variables | Roughly normal / linear |
| **Spearman's $\rho$** | Monotonic (non-linear) | Two ordinal, interval, or ratio variables | Distribution-free |
| **Point-biserial** | Linear | One binary + one quantitative variable | Roughly normal |
| **Cramér's $V$ ($\phi$)** | Association | Two nominal variables | Distribution-free |
| **Kendall's $\tau$** | Monotonic (concordance) | Two ordinal, interval, or ratio variables | Distribution-free |

### Covariance Limitation

Sample covariance $\mathrm{Cov}(X, Y) = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})$ reveals trend sign ($\mathrm{Cov} > 0$ upward, $\mathrm{Cov} < 0$ downward, $\mathrm{Cov} = 0$ no linear trend), but its magnitude scales arbitrarily with measurement units and cannot distinguish tight points from noisy scatter.

---

## 3. Pearson Correlation Coefficient & Invariance Proofs

Dividing covariance by the product of standard deviations produces the dimensionless **Pearson correlation coefficient**:

$$
\rho_{xy} = \frac{\mathrm{cov}(X, Y)}{\sigma_X \sigma_Y} = \frac{E[(x - \mu_x)(y - \mu_y)]}{\sqrt{\mathrm{Var}(x)}\sqrt{\mathrm{Var}(y)}} = \frac{n\sum x_i y_i - (\sum x_i)(\sum y_i)}{\sqrt{n\sum x_i^2 - (\sum x_i)^2}\,\sqrt{n\sum y_i^2 - (\sum y_i)^2}}.
$$

1. **Cauchy–Schwarz bound:** $-1 \le \rho_{xy} \le +1$.
2. **Scale invariance ($a, b > 0$):**
   $$\rho_{xy}(ax, by) = \frac{ab\bigl[n\sum x_i y_i - (\sum x_i)(\sum y_i)\bigr]}{a\sqrt{n\sum x_i^2 - (\sum x_i)^2}\;b\sqrt{n\sum y_i^2 - (\sum y_i)^2}} = \rho_{xy}.$$
3. **Shift invariance ($c, d \in \mathbb{R}$):** Since $\mu_{x+c} = \mu_x + c$ and $\mathrm{Var}(x + c) = \mathrm{Var}(x)$,
   $$\rho_{xy}(x + c, y + d) = \frac{E\bigl[((x + c) - (\mu_x + c))((y + d) - (\mu_y + d))\bigr]}{\sqrt{\mathrm{Var}(x)}\sqrt{\mathrm{Var}(y)}} = \rho_{xy}.$$

Combining both gives full **positive affine invariance**: $\rho_{xy}(x, y) = \rho_{xy}(ax + b, cy + d)$ for $a, c > 0$.

---

## 4. Template Matching (NCC) & Stereo Depth Estimation

### 4.1 Normalized Cross-Correlation (NCC) Template Matching

In OpenCV, `cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)` evaluates the Pearson correlation between `template` and every candidate window of `gray`:
- The correlation map ranges in $[-1, +1]$ and can be rescaled to `[0, 255]` via `((corr_map + 1.0) * 127.5).astype(np.uint8)` for visualization.
- `cv2.minMaxLoc(corr_map)` returns `max_loc`, giving the top-left corner of the best matching bounding box.

### 4.2 Stereo Geometry & Triangulation

Given a rectified stereo pair (epipolar scanlines aligned so $v_L = v_R$) with camera focal length $f$ and baseline $B$, similar triangles yield depth $Z$ from horizontal disparity $d = x_l - x_r$:

$$
\frac{Z}{f} = \frac{x}{x_l}, \qquad \frac{Z}{f} = \frac{x - B}{x_r} \quad\Longrightarrow\quad Z = \frac{B f}{x_l - x_r} = \frac{B f}{d}.
$$

### 4.3 Matching Cost Comparison: AD/SAD vs. Cosine vs. Correlation

| Matching Cost | Formula (Window $W_p$, Disparity $d$) | Scale Invariant ($a \cdot I$)? | Offset Invariant ($I + b$)? | Typical Behavior Under Lighting Shift |
| :--- | :--- | :---: | :---: | :--- |
| **Pixel AD** | $\|L(p) - R(p - d)\|$ | No | No | Very noisy; breaks completely under gain or offset |
| **Window SAD** | $\sum_{u \in W_p} \|L(u) - R(u - d)\|$ | No | No | Smoother than AD, still fails when exposure differs |
| **Cosine Similarity** | $\dfrac{L(W_p) \cdot R(W_{p-d})}{\|L(W_p)\|\|R(W_{p-d})\|}$ | **Yes** ($ab > 0$) | **No** | Robust to multiplicative brightness scaling, sensitive to additive offset |
| **Pearson Correlation** | $\rho\bigl(L(W_p),\, R(W_{p-d})\bigr)$ | **Yes** ($a, c > 0$) | **Yes** | Mean-centered and norm-normalized; invariant to both gain and offset |

---

## 5. Summary & References

- **Correlation bridges statistics and computer vision:** Mean-centering and variance normalization turn raw dot products into an illumination-invariant similarity metric powering both template tracking and stereo depth estimation.
- **References:**
  - OpenCV Template Matching (`TM_CCOEFF_NORMED`): <https://docs.opencv.org/4.x/d4/dc6/tutorial_py_template_matching.html>
  - Scharstein, D. & Szeliski, R. (2002). *A Taxonomy and Evaluation of Dense Two-Frame Stereo Correspondence Algorithms*. IJCV (Middlebury Stereo).
  - Gonzalez, R. C. & Woods, R. E. *Digital Image Processing*, Chapter 12 (Object Recognition & Template Matching).
