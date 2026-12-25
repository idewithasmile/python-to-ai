# Basic Statistics and Correlation Coefficient (Basic Tracking)

[Back to Module 03](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-25 · **Module:** 03 — Probability & Mathematical Statistics for Data Science  
**Format:** Textbook-grade study guide applying core descriptive statistics—Central Limit Theorem, Mean, Median, Variance/Standard Deviation, and Pearson Correlation Coefficient (Normalized Cross-Correlation)—directly to practical computer vision tasks (box blurring, face anonymization, impulse denoising, texture/edge analysis, and template-matching object tracking), paired with six clean, portable notebooks and image datasets.

---

## Overview

Descriptive statistics is far more than summarizing spreadsheets: every classic spatial filter and matching operator in image processing is a direct application of **mean**, **median**, **variance**, or **correlation** computed over local pixel neighborhoods.

This session connects five statistical foundations to visual computing:

1. **Central Limit Theorem (CLT):** Watching repeated sample means of grayscale pixels and 2D distances converge to a Gaussian bell curve.
2. **Mean & Box Filtering:** Computing $\mu_X = \frac{1}{N}\sum X_i = E[X]$, applying normalized $k \times k$ averaging kernels via `cv2.filter2D`, ROI/face blurring with Haar cascades, and vectorized NumPy slicing.
3. **Median & Salt-and-Pepper Denoising:** Why sorting-based medians reject extreme impulse outliers (`0`/`255`) without smearing edges like mean filters do.
4. **Variance & Standard Deviation:** Computing local spread across sliding patches to distinguish textureless flat regions from high-frequency edges and textures.
5. **Pearson Correlation Coefficient (NCC) & Basic Tracking:** Proving affine invariance ($\rho_{x,y} = \rho_{ax+b, cy+d}$ for $a, c > 0$) and applying `cv2.TM_CCOEFF_NORMED` for patch matching and template-based object tracking.

---

## Learning outcomes

By the end of this session, you should be able to:

- Verify the **Central Limit Theorem** empirically on image intensities and random geometric distances using vectorized NumPy sampling and `seaborn.histplot`.
- Implement **mean (box) filtering** using normalized $k \times k$ convolution kernels (`np.ones((k, k)) / k**2`) and apply ROI blurring for privacy/face anonymization with Haar cascades.
- Compute the **median** for odd and even sample counts, explain why it resists extreme outliers, and apply `cv2.medianBlur` to remove **salt-and-pepper noise**.
- Compute local **variance** and **standard deviation** maps to detect textured regions and edges in grayscale imagery.
- Derive the **Pearson correlation coefficient** $\rho_{xy}$, prove its invariance to positive affine intensity shifts, and implement **Normalized Cross-Correlation (NCC)** template matching for basic object tracking.

---

## Session Map

```mermaid
flowchart LR
    CLT["1. CLT\n(Sample Mean -> Normal)"] --> M["2. Mean\n(Box Blur & Face ROI)"]
    M --> Med["3. Median\n(Salt-and-Pepper Denoise)"]
    Med --> Std["4. Variance / Std\n(Texture & Edge Maps)"]
    Std --> NCC["5. Pearson Corr / NCC\n(Patch Matching & Tracking)"]
```

| Artifact | Focus | Key Implementations |
| :--- | :--- | :--- |
| [01 · Central Limit Theorem](notebooks/01_central_limit_theorem.ipynb) | CLT & summary stats | Sample-mean histograms on `../data/mrbean.jpg` pixels and 2D distances in a $500 \times 500$ square |
| [02 · Mean Filtering & Blurring](notebooks/02_mean_filtering.ipynb) | Convolution & ROI blur | Normalized $5\times 5$ / $9\times 9$ box kernels, NumPy slice mutability, ROI & Haar-cascade face blurring on `../data/mrbean.jpg` |
| [03 · Mean Face Blur & Tracking Demo](notebooks/03_mean_face_blur_demo.ipynb) | Real-time webcam scripts | Portable `cv2.VideoCapture` reference templates for live face blurring and NCC template tracking |
| [04 · Median Filtering](notebooks/04_median_filtering.ipynb) | Impulse denoising | Salt-and-pepper noise generation and `cv2.medianBlur` vs. box blur on `../data/mrbean.jpg` & `../data/mrbean_noise.jpg` |
| [05 · Standard Deviation: Texture & Edges](notebooks/05_standard_deviation_texture_and_edges.ipynb) | Local spread maps | Manual variance/std verification and sliding-window `np.std` texture map on `../data/img.jpg` and `../data/region1.jpg` |
| [06 · NCC Template Matching](notebooks/06_ncc_template_matching.ipynb) | Correlation & tracking | From-scratch Pearson $r$, affine invariance proof, patch comparison (`../data/images/patch1..4.png`), and `cv2.matchTemplate` (`TM_CCOEFF_NORMED`) |
| [Dataset Schema Card](data/README.md) | Asset documentation | Descriptions of all image assets, patches, and `haarcascade_frontalface_default.xml` |

---

## 1. Mean & Linear Convolution (Box Filtering)

The **mean** $\mu_X = \frac{1}{N}\sum_{i=1}^N X_i = E[X]$ provides the simplest smoothing operator in image processing. Replacing each pixel with the average of its $k \times k$ neighborhood is equivalent to correlating the image with a uniform kernel whose entries sum to $1$:

$$
K_{3\times 3} = \frac{1}{9}\begin{bmatrix}1&1&1\\1&1&1\\1&1&1\end{bmatrix}, \qquad
K_{5\times 5} = \frac{1}{25}\mathbf{1}_{5\times 5}.
$$

For an image of shape $(32, 32)$ convolved with a $(5, 5)$ kernel without padding (`valid` mode), the output shrinks to $(28, 28)$. In OpenCV, `cv2.filter2D(image, cv2.CV_8U, kernel)` preserves shape using border reflection by default.

> [!NOTE]
> **NumPy view mutability:** Slicing a NumPy array (`b = a[:, 1:3]`) returns a **view**, not a copy. Modifying `b` in-place mutates `a` directly—use `.copy()` whenever you need an independent ROI buffer.

---

## 2. Median Filtering vs. Mean Filtering

Given sorted values $S = (S_1 \le S_2 \le \dots \le S_N)$:

$$
\text{median}(X) = \begin{cases}
S_{(N+1)/2} & \text{if } N \text{ is odd}, \\[4pt]
\dfrac{S_{N/2} + S_{N/2 + 1}}{2} & \text{if } N \text{ is even}.
\end{cases}
$$

**Why Median beats Mean on salt-and-pepper noise:** Random extreme impulse pixels (`0` or `255`) severely drag the arithmetic mean toward black or white, smearing artifacts into neighbors. Because the median depends only on rank order, isolated impulses sit at the extremes of the sorted window and are completely discarded while sharp edges remain intact.

---

## 3. Variance & Standard Deviation for Texture Analysis

$$
\mathrm{Var}(X) = \frac{1}{n}\sum_{i=1}^{n}(x_i - \mu)^2 = E[X^2] - \bigl(E[X]\bigr)^2, \qquad \sigma = \sqrt{\mathrm{Var}(X)}.
$$

Applying `np.std` across a sliding window (e.g., $7 \times 7$) around every pixel produces a **local texture map**:
- **Flat / sky / wall regions:** Pixel intensities barely vary $\Rightarrow$ low local $\sigma$ (dark).
- **Edges / foliage / patterns:** Pixel intensities vary sharply $\Rightarrow$ high local $\sigma$ (bright).

---

## 4. Pearson Correlation Coefficient & Template Matching (NCC)

For paired samples $\{(x_i, y_i)\}_{i=1}^{n}$, the **Pearson correlation coefficient** is:

$$
\rho_{xy} = \frac{E[(x - \mu_x)(y - \mu_y)]}{\sqrt{\mathrm{Var}(x)}\,\sqrt{\mathrm{Var}(y)}} = \frac{n\sum x_i y_i - (\sum x_i)(\sum y_i)}{\sqrt{n\sum x_i^2 - (\sum x_i)^2}\,\sqrt{n\sum y_i^2 - (\sum y_i)^2}}.
$$

**Key mathematical properties:**
1. **Bounded range:** $-1 \le \rho_{xy} \le +1$ (`+1` perfect positive, `0` uncorrelated, `-1` perfect negative).
2. **Affine invariance:** For $u = ax + b$ and $v = cy + d$ with $a, c > 0$,
   $$\rho_{uv} = \rho_{xy}.$$

**Worked numerical check:**
- $x = [7, 18, 29, 2, 10, 9, 9]$, $y = [1, 6, 12, 8, 6, 21, 10] \implies \rho_{xy} \approx \mathbf{0.149}$.
- Transformed $u = 2x - 14$, $v = y + 2 \implies \rho_{uv} \approx \mathbf{0.149}$ (exact invariance!).

Sliding a template patch across a target frame and evaluating $\rho$ at every location produces a **Normalized Cross-Correlation (NCC)** response map (`cv2.matchTemplate(..., cv2.TM_CCOEFF_NORMED)`). The peak location `max_loc` from `cv2.minMaxLoc(corr_map)` identifies the tracked object even under global brightness shifts or contrast scaling.

---

## 5. Summary & References

- **Statistics powers classic CV:** Mean blurs and averages cost planes; Median removes impulse noise; local Std detects texture and edges; Pearson correlation (NCC) enables illumination-robust template matching and tracking.
- **References:**
  - OpenCV Template Matching Tutorial: <https://docs.opencv.org/4.x/d4/dc6/tutorial_py_template_matching.html>
  - OpenCV Haar Cascade Classifiers: <https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html>
  - Gonzalez, R. C. & Woods, R. E. *Digital Image Processing*, Chapter 3 (Spatial Filtering).
