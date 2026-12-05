# Basic Linear Algebra and its Applications

[Back to Module 02](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-05 · **Module:** 02 — Mathematics for Machine Learning (Calculus & Linear Algebra)  
**Format:** Textbook-grade study guide covering numerical stability in Softmax, neural network activation functions and derivatives, list vs. `ndarray` slicing, image region manipulation, `uint8`-safe brightness adjustment, Hadamard vs. dot products, Rec. 709 grayscale projection, 2D reflection matrices, background replacement, and three executable Jupyter notebooks.

---

## Overview

Linear algebra provides both the data model and the computational primitives of modern machine learning and computer vision. A neural network layer evaluates nonlinear **activation functions** element-wise over vectors and normalizes logits into probability distributions with **Softmax**, while a computer vision pipeline represents images as rank-2 `(H, W)` or rank-3 `(H, W, 3)` tensors whose spatial transformations, color projections, and foreground masks are expressed as matrix multiplications, inner products, and vectorized array operations.

Replacing explicit Python loops with contiguous NumPy array operations unifies mathematical notation and fast execution: a single slice assignment draws a bounding box, a vector dot product projects RGB color channels to luminance, a $2 \times 2$ matrix reflects coordinates across an axis, and `np.where` composites a foreground subject onto a new backdrop.

This session develops those foundations across five interconnected topics:

1. **Numerical Stability & Activation Functions:** Diagnosing floating-point overflow in naive Softmax (`exp(x)`), applying the max-shift identity for numerical stability, and implementing six core neural activation functions (`ELU`, `PReLU`, `ReLU`, `Sigmoid`, `Softplus`, `Tanh`) alongside their analytical derivatives.
2. **In-Place Slicing in Python Lists vs. NumPy `ndarray`:** Contrasting single-element, contiguous slice, strided slice, and scalar-broadcast assignments between Python `list` and NumPy `ndarray`.
3. **Application 1 — Region Manipulation (`image.jpg`):** Drawing bounding boxes directly with slice assignment and cropping Regions of Interest (ROIs) as $O(1)$ zero-copy views while keeping `(row, col)` and `(x, y)` coordinates unambiguous.
4. **Application 2 — Image Brightness Adjustment (`nature.png`):** Using `np.zeros`, `np.where`, and scalar/array-bounded `np.clip` to shift pixel intensities (`+50`, `-80`) in `float64` without `uint8` modular overflow.
5. **Application 3 & 4 — Vector/Matrix Operations, Grayscale Projection, Flipping, and Background Replacement:** Distinguishing the Hadamard product ($\mathbf{v} \odot \mathbf{u}$) from the dot product ($\mathbf{v} \cdot \mathbf{u}$), contracting `(H, W, 3)` tensors to `(H, W)` grayscale via Rec. 709 weights, formulating vertical and horizontal flips as $2 \times 2$ affine matrix transformations, and building a background subtraction and compositing pipeline (`background.png`, `StillImage.png`, `FakeBackground.png`).

---

## Learning outcomes

By the end of this session, you should be able to:

- Explain why naive Softmax overflows for large logits (for example, $[1000, 1001, 1002]$) and implement the shift-invariant stabilized Softmax $f(x_i) = e^{x_i - m} / \sum_j e^{x_j - m}$ with $m = \max(\mathbf{x})$.
- Implement **Sigmoid**, **Tanh**, **ReLU**, **PReLU**, **ELU**, and **Softplus** together with their analytical derivatives in NumPy, and explain the vanishing-gradient and dying-ReLU trade-offs.
- Compare Python `list` slice assignment with NumPy `ndarray` slice and scalar-broadcast assignment (`data[0:3] = 1`).
- Crop sub-regions and draw bounding boxes onto `(H, W, 3)` tensors using NumPy slice indexing while reconciling `(row, col)` array indexing with `(x, y)` image coordinates.
- Adjust image brightness safely by casting `uint8` arrays to `float64`, shifting by $\Delta \in \{+50, -80\}$, clamping to $[0, 255]$ with `np.clip` or `np.where`, and casting back to `uint8`.
- Distinguish the element-wise Hadamard product $\mathbf{v} \odot \mathbf{u}$ from the inner (dot) product $\mathbf{v} \cdot \mathbf{u} = \mathbf{v}^T \mathbf{u}$ and Euclidean norm $\|\mathbf{x}\|_2 = \sqrt{\mathbf{x} \cdot \mathbf{x}}$.
- Project a `(H, W, 3)` BGR image onto `(H, W)` luminance via `img @ w` and `img.dot(w)` using Rec. 709 weights, and verify how channel order affects the projection.
- Implement vertical and horizontal image flips both via explicit $2 \times 2$ reflection matrices and via vectorized negative-stride slicing (`[::-1]`).
- Build an offline background subtraction and replacement pipeline using `cv2.absdiff`, `cv2.threshold`, and `np.where`, and compare per-channel vs. grayscale-collapsed foreground masks.

---

## Session Map

```mermaid
flowchart TD
    subgraph S1["1. Activations & Array Foundations"]
        A["Logits x"] -->|"Shift m = max(x)"| B["Stable Softmax"]
        C["Sigmoid, Tanh, ReLU, PReLU, ELU, Softplus"] --> D["Function & Derivative Analysis"]
        E["list vs. ndarray"] --> F["Slice & Broadcast Assignment"]
    end

    subgraph S2["2. Region & Intensity Processing"]
        G["image.jpg (858, 1400, 3)"] --> H["ROI Crop & Bounding Box Slice"]
        I["nature.png (500, 1200, 3)"] -->|"Cast float64 -> +50 / -80"| J["Clamp [0, 255] via clip / where"]
    end

    subgraph S3["3. Linear Algebra & Background Replacement"]
        K["Hadamard vs. Dot Product"] --> L["Rec. 709 Grayscale: img @ w"]
        M["2x2 Reflection Matrices Ax, Ay"] --> N["Vertical & Horizontal Flips"]
        O["|I - B| via cv2.absdiff"] -->|"Threshold tau = 15"| P["Mask M -> np.where(M == 0, F, I)"]
    end

    S1 --> S2 --> S3
```

| Notebook | Focus | Key Topics & Implementations |
| :--- | :--- | :--- |
| [01 · Activation Functions & Numerical Stability](notebooks/01_activations_and_numerical_stability.ipynb) | Softmax stability and neural activations | Naive vs. max-shifted Softmax (`nan` prevention), ELU, PReLU, ReLU, Sigmoid, Softplus, and Tanh implementations with analytical derivative plots |
| [02 · Region Manipulation, Brightness & Linear Transforms](notebooks/02_region_manipulation_brightness_and_linear_transforms.ipynb) | Applications 1, 2, and 3 | `list` vs. `ndarray` assignment, bounding box & ROI crop (`image.jpg`), `np.clip` & `np.where` brightness `+50` / `-80` (`nature.png`), Hadamard vs. dot product, Rec. 709 grayscale (`@` and `.dot()`), and $2 \times 2$ flip matrices vs. `::-1` slicing |
| [03 · Background Subtraction & Replacement](notebooks/03_background_subtraction_and_replacement.ipynb) | Application 4 | Frame resizing to `(640, 480)`, `cv2.absdiff`, `cv2.threshold` ($\tau = 15$), `np.where` compositing (`background.png`, `StillImage.png`, `FakeBackground.png`), channel-wise vs. grayscale mask comparison, and live-capture reference |

---

## 1. Numerical Stability and Activation Functions

### 1.1 Naive vs. Numerically Stable Softmax

The **Softmax** function maps a real-valued logit vector $\mathbf{x} = [x_1, x_2, \dots, x_K]^T \in \mathbb{R}^K$ onto the $(K-1)$-dimensional probability simplex:

$$
f(x_i) = \frac{e^{x_i}}{\sum_{j=1}^{K} e^{x_j}}, \qquad 0 \le f(x_i) \le 1, \qquad \sum_{i=1}^{K} f(x_i) = 1.
$$

For small inputs such as $\mathbf{x} = [1.0, 2.0, 3.0]^T$, direct evaluation gives $[0.0900, 0.2447, 0.6652]$. However, $e^x$ grows exponentially and exceeds IEEE 754 `float64` maximum finite precision ($\approx 1.797 \times 10^{308}$) whenever $x \gtrsim 709.78$. On $\mathbf{x} = [1000.0, 1001.0, 1002.0]^T$, `np.exp(x)` evaluates to `[inf, inf, inf]`, and dividing `inf / inf` produces `[nan, nan, nan]`.

To prevent overflow without changing the mathematical output, factor out $e^m$ where $m = \max_j x_j$:

$$
f(x_i) = \frac{e^{x_i}}{\sum_{j=1}^{K} e^{x_j}} = \frac{e^{-m} e^{x_i}}{e^{-m} \sum_{j=1}^{K} e^{x_j}} = \frac{e^{x_i - m}}{\sum_{j=1}^{K} e^{x_j - m}}.
$$

Because $x_i - m \le 0$ for every $i$ and equals $0$ for at least one index, every exponent satisfies $e^{x_i - m} \in (0, 1]$ and the denominator satisfies $\sum_j e^{x_j - m} \ge 1$. Evaluating on $[1000.0, 1001.0, 1002.0]^T$ shifts the vector to $[-2.0, -1.0, 0.0]^T$ and cleanly returns $[0.0900, 0.2447, 0.6652]$.

### 1.2 Core Neural Activation Functions and Derivatives

| Activation | Formula $f(x)$ | Output Range | Analytical Derivative $f'(x)$ | Key Behavior |
| :--- | :--- | :---: | :--- | :--- |
| **Sigmoid** | $\frac{1}{1 + e^{-x}}$ | $(0, 1)$ | $f(x)\bigl(1 - f(x)\bigr)$ | Smooth probability gate; saturates with $f'(x) \to 0$ when $|x| \gg 0$ (max derivative $0.25$ at $x=0$) |
| **Tanh** | $\frac{e^x - e^{-x}}{e^x + e^{-x}} = \frac{2}{1 + e^{-2x}} - 1$ | $(-1, 1)$ | $1 - f(x)^2$ | Zero-centered output; steeper gradient near $0$ ($f'(0) = 1$), still saturates in tails |
| **ReLU** | $\max(0, x) = \frac{|x| + x}{2}$ | $[0, \infty)$ | $\begin{cases} 1 & x > 0 \\ 0 & x < 0 \end{cases}$ | Non-saturating for $x > 0$; zero gradient for $x < 0$ can cause "dying ReLU" units |
| **PReLU** | $\begin{cases} x & x > 0 \\ \alpha x & x \le 0 \end{cases}$ | $(-\infty, \infty)$ | $\begin{cases} 1 & x > 0 \\ \alpha & x \le 0 \end{cases}$ | Non-zero negative slope $\alpha > 0$ preserves gradient flow for negative pre-activations |
| **ELU** | $\begin{cases} x & x \ge 0 \\ \alpha(e^x - 1) & x < 0 \end{cases}$ | $(-\alpha, \infty)$ | $\begin{cases} 1 & x \ge 0 \\ f(x) + \alpha & x < 0 \end{cases}$ | Smooth everywhere when $\alpha = 1$; pushes mean activations closer to zero |
| **Softplus** | $\ln(1 + e^x)$ | $(0, \infty)$ | $\frac{1}{1 + e^{-x}} = \sigma(x)$ | Smooth, strictly positive approximation to ReLU |

---

## 2. Updating Python Lists vs. NumPy `ndarray`

Both Python `list` and NumPy `ndarray` support indexed assignment (`data[1] = 4`) and equal-length slice assignment (`data[0:3] = [1, 1, 1]`), as well as strided slice assignment (`data[::2] = [1, 1, 1]`). However, only `ndarray` supports **scalar broadcasting** over a slice:

| Operation | Python `list` (`[6, 5, 7, 1, 9, 2]`) | NumPy `ndarray` (`np.array([6, 5, 7, 1, 9, 2])`) |
| :--- | :--- | :--- |
| `data[1] = 4` | Mutates index 1 in place | Mutates index 1 in place |
| `data[0:3] = [1, 1, 1]` | Replaces slice `[0, 1, 2]` (can also resize if RHS length differs) | Replaces slice `[0, 1, 2]` (RHS shape must broadcast to `(3,)`) |
| `data[::2] = [1, 1, 1]` | Assigns strided elements `[0, 2, 4]` (RHS length must match) | Assigns strided elements `[0, 2, 4]` |
| `data[0:3] = 1` | Raises `TypeError: must assign iterable to extended slice` | **Broadcasts** scalar `1` to `[1, 1, 1]` |

Scalar broadcasting onto multi-dimensional slices is what enables writing an entire RGB border color `np.array([0, 0, 255])` across hundreds of pixels in a single statement.

---

## 3. Application 1: Image Tensors and Region Manipulation

### 3.1 Grayscale vs. Color Image Representation

A digital image of height $H$ rows and width $W$ columns is stored in memory as:

- **Grayscale:** a 2D matrix $I \in \{0, 1, \dots, 255\}^{H \times W}$ with resolution $H \times W$ pixels.
- **Color:** a 3D tensor $I \in \{0, 1, \dots, 255\}^{H \times W \times 3}$, where each pixel location $(i, j)$ stores a 3-element channel vector $[c_0, c_1, c_2]^T$.

OpenCV loads color images in **BGR** channel order (`channel 0 = Blue`, `channel 1 = Green`, `channel 2 = Red`), whereas Matplotlib expects **RGB** order. Converting with `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` or `img[:, :, ::-1]` ensures accurate color rendering.

### 3.2 Cropping and Drawing Bounding Boxes via Slicing

Given bounding box coordinates in image $(x, y)$ convention—top-left $(x_0, y_0) = (470, 120)$ and bottom-right $(x_1, y_1) = (800, 850)$ on `image.jpg` `(858, 1400, 3)`—remember that NumPy indexes **rows ($y$) first and columns ($x$) second**:

- **Cropping an ROI:** `region = img[y0:y1, x0:x1, :]` extracts a `(730, 330, 3)` zero-copy view (`np.shares_memory(img, region)` is `True`).
- **Drawing a 1-pixel bounding box:** Writing the BGR red vector `color = np.array([0, 0, 255], dtype=np.uint8)` onto the four perimeter slices draws the rectangle in place without loops:

```python
img[y0, x0:x1, :] = color  # Top edge
img[y1, x0:x1, :] = color  # Bottom edge
img[y0:y1, x0, :] = color  # Left edge
img[y0:y1, x1, :] = color  # Right edge
```

---

## 4. Application 2: Brightness Adjustment with `np.clip` and `np.where`

### 4.1 Primitives: `np.zeros`, `np.where`, and `np.clip`

- `np.zeros(shape, dtype=...)` allocates an array initialized to zero, used as a blank canvas for loop-based image transforms.
- `np.where(condition, x, y)` evaluates element-wise selection:

$$
\text{out}_k = \begin{cases} x_k & \text{if } \text{condition}_k \text{ is True}, \\ y_k & \text{if } \text{condition}_k \text{ is False}. \end{cases}
$$

- `np.clip(a, a_min, a_max)` clamps every entry into $[a_{\min}, a_{\max}]$. Both `a_min` and `a_max` may be scalars (e.g., `np.clip(data, 0, 255)`) or array-like bounds that broadcast element-wise (e.g., `np.clip(data, min_list, 9)`).

### 4.2 Safe Brightness Shifting ($\Delta = +50$ and $\Delta = -80$)

Adding $+50$ or subtracting $80$ directly on a `uint8` tensor causes modulo-$256$ wrap-around: $230 + 50 \equiv 24 \pmod{256}$ turns bright sky dark, and $30 - 80 \equiv 206 \pmod{256}$ turns shadows bright. The safe transformation promotes the tensor to `float64`, applies the shift, saturates to $[0, 255]$, and casts back to `uint8`:

$$
I_{\text{out}} = \text{uint8}\Bigl(\min\bigl(255,\; \max\bigl(0,\; \text{float64}(I_{\text{in}}) + \Delta\bigr)\bigr)\Bigr).
$$

Using `np.clip(img, 0, 255)` and cascading two `np.where` calls (`np.where(img < 0.0, 0.0, img)` followed by `np.where(img > 255.0, 255.0, img)`) yield bit-identical `uint8` output images.

---

## 5. Linear Algebra Operations, Grayscale Projection, and 2D Image Flipping

### 5.1 Hadamard Product, Dot Product, and Vector Norm

For two vectors $\mathbf{v}, \mathbf{u} \in \mathbb{R}^n$:

- **Hadamard (element-wise) product:** $(\mathbf{v} \odot \mathbf{u})_i = v_i u_i$ (`v * u` in NumPy), returning a vector in $\mathbb{R}^n$.
- **Dot (inner) product:** $\mathbf{v} \cdot \mathbf{u} = \mathbf{v}^T \mathbf{u} = \sum_{i=1}^n v_i u_i$ (`v @ u` or `np.dot(v, u)`), returning a scalar.
- **Euclidean ($L_2$) norm:** $\|\mathbf{x}\|_2 = \sqrt{\mathbf{x} \cdot \mathbf{x}} = \sqrt{\sum_{i=1}^n x_i^2}$.

### 5.2 Color-to-Grayscale Projection via Dot Product

Converting a 3-channel color image $I \in \mathbb{R}^{H \times W \times 3}$ to a 1-channel grayscale matrix $G \in \mathbb{R}^{H \times W}$ takes the dot product of every pixel's color vector with the ITU-R BT.709 luminance weights:

$$
G[i, j] = 0.213\,R[i, j] + 0.715\,G_{\text{ch}}[i, j] + 0.072\,B[i, j].
$$

Because `cv2.imread` stores channels in **BGR** order, the matching weight vector is $\mathbf{w}_{\text{BGR}} = [0.072, 0.715, 0.213]^T$ (green receives the highest weight $0.715$ because human cone cells are most sensitive to green wavelengths). Both `img @ w` and `img.dot(w)` contract the last axis `(H, W, 3) @ (3,) -> (H, W)`.

> [!NOTE]
> Mixing RGB vs. BGR channel order in the weight vector (for example, using `[0.072, 0.213, 0.715]`) swaps the green and red contributions, darkening foliage and brightening red regions. Always verify channel ordering alongside luminance weights.

### 5.3 Matrix-Vector Multiplication and 2D Image Flipping

A $2 \times 2$ matrix $A$ linearly maps a 2D coordinate vector $\mathbf{x} = [x_1, x_2]^T$ to $\mathbf{b} = A\mathbf{x}$:

$$
\begin{bmatrix} a_{11} & a_{12} \\ a_{21} & a_{22} \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \end{bmatrix} = \begin{bmatrix} a_{11}x_1 + a_{12}x_2 \\ a_{21}x_1 + a_{22}x_2 \end{bmatrix}.
$$

Representing each pixel coordinate as $\mathbf{x} = [j, i]^T$ (column $j \in [0, W-1]$, row $i \in [0, H-1]$):

1. **Vertical Flip (reflection across horizontal axis):**

$$
A_x = \begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix}, \qquad \begin{bmatrix} j' \\ i' \end{bmatrix} = A_x \begin{bmatrix} j \\ i \end{bmatrix} + \begin{bmatrix} 0 \\ H - 1 \end{bmatrix} = \begin{bmatrix} j \\ H - 1 - i \end{bmatrix}.
$$

2. **Horizontal Flip (reflection across vertical axis):**

$$
A_y = \begin{bmatrix} -1 & 0 \\ 0 & 1 \end{bmatrix}, \qquad \begin{bmatrix} j' \\ i' \end{bmatrix} = A_y \begin{bmatrix} j \\ i \end{bmatrix} + \begin{bmatrix} W - 1 \\ 0 \end{bmatrix} = \begin{bmatrix} W - 1 - j \\ i \end{bmatrix}.
$$

While the nested coordinate loop illustrates the exact affine transformation, NumPy negative-stride slicing computes the identical mappings in $O(1)$ view creation without loops: `img[::-1, :, :]` for vertical flipping and `img[:, ::-1, :]` for horizontal flipping.

---

## 6. Application 4: Background Subtraction and Replacement

Given a static reference background $B$, an incoming frame $I$ containing a foreground subject, and a replacement backdrop $F$—all aligned to identical spatial dimensions $(H, W, 3)$ (e.g., $480 \times 640 \times 3$)—background replacement proceeds in three vectorized steps:

1. **Absolute Difference:** Compute the per-pixel unsigned difference $A = |I - B|$ using `cv2.absdiff(bg, img)` (which avoids `uint8` underflow wrap-around).
2. **Foreground Mask Thresholding:** Binarize $A$ at threshold $\tau = 15$ (`cv2.threshold(difference, 15, 255, cv2.THRESH_BINARY)`):

$$
M = \begin{cases} 0 & \text{if } A < \tau \quad (\text{background pixel}), \\ 255 & \text{if } A \ge \tau \quad (\text{foreground pixel}). \end{cases}
$$

3. **Compositing with `np.where`:** Select the replacement backdrop $F$ wherever the mask is zero, and retain the incoming frame $I$ otherwise:

$$
O = \begin{cases} F & \text{if } M = 0, \\ I & \text{otherwise}, \end{cases}
\qquad \texttt{output = np.where(M == 0, new\_bg, img)}.
$$

### Channel-Wise vs. Channel-Averaged Masking

Applying `cv2.threshold` directly to a 3-channel `(H, W, 3)` difference array creates a 3-channel mask where each RGB channel is thresholded independently—which can leave minor color fringes if a pixel changes in one channel but not another. Averaging the difference across channels first (`diff_gray = np.sum(diff, axis=2) / 3.0`), thresholding the 2D map, and stacking it back to 3 channels (`np.stack([mask, mask, mask], axis=2)`) yields a unified spatial mask across all three color channels.

---

## Self-Check Exercises

1. **Log-Sum-Exp Stability:** Verify why adding any constant $c$ to all logits leaves Softmax unchanged ($f(\mathbf{x} + c) = f(\mathbf{x})$), and check what happens if $\mathbf{x} = [-1000.0, -1001.0, -1002.0]^T$ with and without max-shifting.
2. **Activation Gradient Check:** Use finite differences $\frac{f(x + \varepsilon) - f(x - \varepsilon)}{2\varepsilon}$ with $\varepsilon = 10^{-6}$ to verify your analytical derivative formulas for Sigmoid, Tanh, ELU, and Softplus.
3. **2D Diagonal Flip:** Compose the vertical and horizontal reflection matrices $A_{xy} = A_x A_y$. What offset vector shifts $[j', i']^T$ back into $[0, W-1] \times [0, H-1]$, and what NumPy slice expression produces the same result?
4. **Foreground Mask Sensitivity:** Experiment with thresholds $\tau \in \{5, 15, 35, 60\}$ on `background.png` and `StillImage.png`. How do shadows and sensor noise behave as $\tau$ varies?

---

## References

- Margalit, D., & Rabinoff, J., *Interactive Linear Algebra*, Georgia Institute of Technology: <https://textbooks.math.gatech.edu/ila/index.html>
- Deisenroth, M. P., Faisal, A. A., & Ong, C. S., *Mathematics for Machine Learning*, Cambridge University Press: <https://mml-book.github.io/>
- NumPy Documentation (`np.clip`, `np.where`, `np.dot`): <https://numpy.org/doc/stable/>
- OpenCV Documentation (`cv2.absdiff`, `cv2.threshold`, `cv2.cvtColor`): <https://docs.opencv.org/>
