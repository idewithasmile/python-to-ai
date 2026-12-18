# Image Project: Depth Information Reconstruction

[Back to Module 02](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-18 · **Module:** 02 — Mathematics for Machine Learning (Calculus & Linear Algebra)  
**Format:** Textbook-grade study guide covering stereo vision geometry, disparity-to-depth estimation, pixel-wise matching (L1/L2), window-based block matching (SAD/SSD), illumination-change failure analysis, and illumination-invariant Cosine Similarity / Pearson Correlation matching, paired with an executable NumPy stereo-matching notebook.

---

## Overview

A single photograph collapses a three-dimensional scene onto a flat 2D sensor, discarding distance information. **Stereo vision** recovers that missing third dimension using two horizontally separated cameras separated by a known **baseline** $B$ (analogous to human binocular vision). Because nearby objects shift horizontally further between the left and right views than distant objects, estimating this horizontal shift—the **disparity** $d$—yields a dense **depth map** for 3D reconstruction, robotics navigation, and obstacle avoidance.

This session builds stereo matching progressively across four engineering iterations:

1. **Problem 01 — Pixel-Wise Matching (L1 / L2):** Compare individual intensities along the same epipolar scanline (`left[h, w]` vs. `right[h, w - d]`).
2. **Problem 02 — Window-Based Block Matching (SAD / SSD):** Aggregate matching costs over a local $k \times k$ neighborhood window to suppress single-pixel noise.
3. **Problem 03 — Illumination Shift Failure Analysis:** Demonstrate mathematically why additive brightness offsets break L1 and L2 costs.
4. **Problem 04 — Cosine Similarity & Correlation Coefficient Matching:** Replace absolute differences with vector-angle and mean-centered correlation metrics that remain robust under linear illumination changes.

---

## Learning outcomes

By the end of this session, you should be able to:

- Explain rectified **stereo camera geometry**, **baseline ($B$)**, **disparity ($d$)**, and the inverse depth relationship $Z = fB / d$.
- Explain why image arrays must be cast from `np.uint8` to `np.float32` before computing pixel differences (avoiding unsigned integer underflow wrap-around).
- Formulate and implement **pixel-wise L1/L2** and **window-based SAD/SSD** stereo matching along horizontal scanlines with proper boundary handling and visualization scaling.
- Prove with a concrete counterexample why **L1** and **L2** fail under additive brightness shifts ($R' = R + c$).
- Implement **cosine similarity** and **Pearson correlation coefficient (NCC)** window matching and explain why maximizing correlation improves robustness to illumination variations.

---

## Session Map

```mermaid
flowchart LR
    L["Left & Right\nRectified Grayscale\n(float32)"] --> P1["Problem 01\nPixel-Wise L1 / L2\n(Fast, Noisy)"]
    P1 --> P2["Problem 02\nWindow-Based SAD / SSD\n(k x k Local Support)"]
    P2 --> P3["Problem 03\nBrightness Shift Failure\n(L1/L2 Not Invariant)"]
    P3 --> P4["Problem 04\nCosine Similarity & NCC\n(Illumination-Robust)"]
    P4 --> D["Scaled Disparity /\nDepth Map"]
```

| Notebook | Focus | Key Implementations |
| :--- | :--- | :--- |
| [01 · Stereo Depth Reconstruction](notebooks/01_stereo_depth_reconstruction.ipynb) | End-to-end stereo matching | Synthetic stereo pair with known ground-truth disparity, `uint8` underflow demo, pixel-wise L1/L2, window-based SAD/SSD, brightness-shift stress test, and cosine-similarity / NCC matching |

---

## 1. Stereo Vision Geometry & Disparity

Consider two rectified pinhole cameras sharing identical focal length $f$, aligned along the horizontal axis with center-to-center distance (**baseline**) $B$. A 3D point at depth $Z$ projects to horizontal coordinate $x_L$ in the left image and $x_R$ in the right image. The **disparity** is $d = x_L - x_R \ge 0$, and similar triangles give:

$$
Z = \frac{f \cdot B}{d}.
$$

- **Large disparity ($d$):** Object is **close** to the cameras (appears brighter in scaled disparity visualizations).
- **Small disparity ($d$):** Object is **far** from the cameras (appears darker).

> [!IMPORTANT]
> **Critical dtype trap (`uint8` vs. `float32`):** Images loaded from disk default to unsigned 8-bit integers (`np.uint8`, range $[0, 255]$). Subtracting `10 - 200` in `np.uint8` wraps around to `66` instead of `-190`, silently corrupting every L1/L2 cost! Always convert both images to `np.float32` before computing matching costs.

---

## 2. Problem 01: Pixel-Wise Matching (L1 / L2)

For each pixel $(h, w)$ in the left image $L$, search along the same horizontal row in the right image $R$ over candidate disparities $d \in \{0, 1, \dots, D - 1\}$:

$$
C_{L1}(h, w, d) = \bigl|L[h, w] - R[h, w - d]\bigr|, \qquad
C_{L2}(h, w, d) = \bigl(L[h, w] - R[h, w - d]\bigr)^2.
$$

If $w - d < 0$ (out of image bounds), assign maximum penalty `max_cost` (`255` for L1, `255**2` for L2). Select the disparity minimizing cost and scale for display:

$$
d^*(h, w) = \arg\min_{d \in \{0, \dots, D-1\}} C(h, w, d), \qquad
\text{depth}[h, w] = d^*(h, w) \times \text{scale}.
$$

**Typical reference parameters:** `disparity_range = 16`, `scale = 16` (for Tsukuba-style narrow-baseline pairs, $288 \times 384$).

**Scaling purpose:** Raw integer disparities $0 \dots 15$ appear nearly black in an 8-bit $[0, 255]$ image; multiplying by `scale` maps them into the visible grayscale range.

**Limitation:** Matching a single scalar intensity is highly ambiguous—many unrelated pixels share identical brightness—producing noisy, speckled disparity maps.

---

## 3. Problem 02: Window-Based Block Matching (SAD / SSD)

Instead of comparing isolated pixels, compare square windows $W_k(h, w)$ of odd size $k \times k$ with half-width $r = (k - 1)/2$:

- **Sum of Absolute Differences (SAD / Window L1):**

$$
C_{\mathrm{SAD}}(h, w, d) = \sum_{v=-r}^{r}\sum_{u=-r}^{r} \bigl|L[h+v, w+u] - R[h+v, w+u-d]\bigr|.
$$

- **Sum of Squared Differences (SSD / Window L2):**

$$
C_{\mathrm{SSD}}(h, w, d) = \sum_{v=-r}^{r}\sum_{u=-r}^{r} \bigl(L[h+v, w+u] - R[h+v, w+u-d]\bigr)^2.
$$

**Typical reference parameters:** `disparity_range = 64`, `scale = 3`, `kernel_size = 5` (for Aloe-style wider-baseline pairs, $370 \times 427$).

**Trade-off:** Larger windows drastically suppress noise by aggregating local texture context, but slightly blur sharp depth discontinuities (object boundaries) and increase computation unless implemented with vectorized NumPy operations.

---

## 4. Problem 03: Why L1 and L2 Fail Under Illumination Changes

Real stereo pairs often exhibit exposure differences, shadows, glare, or rain blur—meaning one camera records shifted intensity values relative to the other.

### Worked Counterexample

Suppose a left-image patch is $\mathbf{x} = [1, 2, 3, 4]$, the true matching right-image patch is $\mathbf{y} = [1, 1, 2, 5]$, and an unrelated patch is $\mathbf{z} = [0, 0, 1, 0]$:

| Illumination Condition | Right Candidates | L1 Cost to True Match | L1 Cost to Wrong Match | Selected Patch |
| :--- | :--- | :---: | :---: | :---: |
| **Matched exposure** | $\mathbf{y}, \mathbf{z}$ | $0 + 1 + 1 + 1 = \mathbf{3}$ | $1 + 2 + 2 + 4 = 9$ | $\mathbf{y}$ (Correct) |
| **Brightened by $+50$** | $\mathbf{y} + 50, \mathbf{z} + 50$ | $50 + 49 + 49 + 51 = 199$ | $49 + 48 + 48 + 46 = \mathbf{191}$ | $\mathbf{z}$ (Wrong!) |

**Conclusion:** Neither L1 nor L2 is invariant to linear (additive or multiplicative) intensity transformations.

---

## 5. Problem 04: Cosine Similarity & Correlation Coefficient Matching

Flattening each $k \times k$ window into a vector $\mathbf{x}, \mathbf{y} \in \mathbb{R}^{k^2}$, we switch from minimizing distance to **maximizing similarity**:

### 5.1 Cosine Similarity (Scale-Invariant)

$$
\mathrm{cosine\_similarity}(\mathbf{x}, \mathbf{y}) = \frac{\mathbf{x} \cdot \mathbf{y}}{\|\mathbf{x}\|_2\,\|\mathbf{y}\|_2} = \frac{\sum_i x_i y_i}{\sqrt{\sum_i x_i^2}\,\sqrt{\sum_i y_i^2}}.
$$

Cosine similarity is strictly invariant to **positive multiplicative scaling** ($\mathbf{y} \mapsto \alpha \mathbf{y}, \alpha > 0$) and far less sensitive to mild exposure drift than L1/L2.

### 5.2 Pearson Correlation Coefficient / Zero-Mean NCC (Affine-Invariant)

Subtracting each window's mean ($\tilde{\mathbf{x}} = \mathbf{x} - \bar{x}$, $\tilde{\mathbf{y}} = \mathbf{y} - \bar{y}$) before taking the cosine yields **Normalized Cross-Correlation (NCC)**:

$$
\mathrm{NCC}(\mathbf{x}, \mathbf{y}) = \frac{(\mathbf{x} - \bar{x}) \cdot (\mathbf{y} - \bar{y})}{\|\mathbf{x} - \bar{x}\|_2\,\|\mathbf{y} - \bar{y}\|_2} \in [-1, 1].
$$

NCC is strictly invariant to **both additive brightness offsets and positive contrast scaling** ($\mathbf{y} \mapsto \alpha \mathbf{y} + \beta, \alpha > 0$).

| Metric | Objective | Additive Shift Invariant? | Multiplicative Scale Invariant? |
| :--- | :---: | :---: | :---: |
| **Pixel L1 / L2** | Minimize | No | No |
| **Window SAD / SSD** | Minimize | No | No |
| **Cosine Similarity** | Maximize | Approximate | Yes ($\alpha > 0$) |
| **Zero-Mean NCC (Pearson)** | Maximize | Yes ($\beta \in \mathbb{R}$) | Yes ($\alpha > 0$) |

---

## 6. Summary & References

- **Stereo depth from disparity:** $Z = fB/d$ maps horizontal pixel shift between rectified views to physical depth.
- **Window context matters:** Aggregating over $k \times k$ patches dramatically reduces matching ambiguity over isolated pixels.
- **Similarity beats raw difference under illumination drift:** Cosine similarity handles gain changes, while zero-mean NCC handles full linear gain-and-offset shifts.
- **References:**
  - OpenCV Depth Map from Stereo Images Tutorial: <https://docs.opencv.org/4.x/dd/d53/tutorial_py_depthmap.html>
  - Middlebury Stereo Vision Datasets (Tsukuba, Aloe): <https://vision.middlebury.edu/stereo/>
  - Szeliski, R. *Computer Vision: Algorithms and Applications*, Chapter 12 (Depth Estimation).
