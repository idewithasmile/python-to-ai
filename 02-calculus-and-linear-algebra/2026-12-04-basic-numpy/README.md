# Basic NumPy: Tensor Image Representation, Vectorized Operations, and Computer Vision Pipelines

[Back to Module 02](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-04 · **Module:** 02 — Mathematics for Machine Learning (Calculus & Linear Algebra)  
**Format:** Textbook-grade study guide, mathematical formulations for image tensors and 2D linear transformations, `uint8` modular vs. saturated arithmetic analysis, brightness control, Rec. 709 grayscale projection, background replacement, and three executable Jupyter notebooks.

---

## Overview

In computer vision and multimodal deep learning, images are structured numerical tensors rather than opaque media files. A grayscale image of height $H$ and width $W$ is a rank-2 matrix $I \in \{0, 1, \dots, 255\}^{H \times W}$, while a three-channel color image is a rank-3 tensor $I \in \{0, 1, \dots, 255\}^{H \times W \times 3}$. Every image-processing operation—cropping, rotating, adjusting exposure, converting to luminance, or compositing a foreground subject onto a new backdrop—reduces to elementary NumPy indexing, broadcasting, matrix-vector contraction, and universal functions (`ufunc`).

Because high-resolution images contain hundreds of thousands to millions of scalar channel values (for instance, a $400 \times 650 \times 3$ image holds $780{,}000$ entries), iterating over pixels with triple nested Python `for`-loops creates severe interpreter overhead. Replacing pixel loops with contiguous NumPy array operations delegates execution to compiled C loops and CPU SIMD instructions, producing identical mathematical results in orders-of-magnitude less time.

This session bridges foundational NumPy array mechanics and practical image processing through five interconnected pillars:

1. **Digital Image Tensor Anatomy & OpenCV I/O:** Understanding grayscale `(H, W)` and color `(H, W, C)` representations, BGR vs. RGB channel orderings, resolution arithmetic, and `uint8` memory bounds.
2. **Spatial Slicing, Rotation & Axis Transposition:** Extracting regions of interest with zero-copy slice views, comparing counter-clockwise 90-degree rotation (`np.rot90`) against axis permutation (`transpose(1, 0, 2)`), and diagnosing `uint8` modular wrap-around during image addition.
3. **Branchless Primitives (`np.zeros`, `np.where`, `np.clip`) & Brightness Control:** Formalizing element-wise conditional selection and interval clamping to implement brightness increase ($\Delta = +50$) and decrease ($\Delta = -80$) via loops, `np.clip`, and `np.where`.
4. **Linear Transformations & Luminance Contraction:** Formulating vertical and horizontal image flips as $2 \times 2$ affine matrix transformations, and projecting 3-channel BGR tensors onto 1-channel Rec. 709 grayscale matrices via `@` and `.dot()`.
5. **Element-Wise Ufuncs & Background Replacement:** Applying arithmetic and transcendental ufuncs (`*`, `+`, `-`, `np.sqrt`, `np.sin`, ReLU) across aligned images, and building a background subtraction and compositing pipeline while diagnosing signed vs. unsigned difference artifacts.

---

## Learning outcomes

By the end of this session, you should be able to:

- Represent grayscale and color images as 2D `(H, W)` and 3D `(H, W, C)` NumPy tensors and reconcile OpenCV's **BGR** channel convention with Matplotlib's **RGB** convention.
- Crop sub-regions with NumPy slicing and distinguish the coordinate mapping of `np.rot90` from `img.transpose(1, 0, 2)`.
- Explain why direct `uint8` arithmetic wraps modulo $256$ on overflow or underflow, and prevent wrap-around artifacts by casting to `float64` or `int16` before clamping.
- Apply `np.clip` (with both scalar and array-like bounds) and `np.where` to implement branchless piecewise pixel transformations.
- Implement brightness adjustment ($I_{\text{out}} = \text{clip}(I_{\text{in}} + \Delta, 0, 255)$) using three equivalent paradigms (nested loops, `np.clip`, `np.where`) and quantify the vectorization speedup.
- Derive and implement vertical and horizontal image flips using $2 \times 2$ coordinate transformation matrices and show their equivalence to negative-stride slicing (`[::-1]`).
- Contract a `(H, W, 3)` color image into a `(H, W)` grayscale image using Rec. 709 BGR luminance weights $\mathbf{w} = [0.072, 0.213, 0.715]^T$ via `img @ w` and `img.dot(w)`.
- Build a background subtraction and replacement pipeline $D = |F - B|$, contrast `uint8` wrap-around in `np.subtract` against signed/absolute differences, and vectorize pixel-wise compositing with `np.where`.

---

## Session Map

```mermaid
flowchart TD
    subgraph S1["1. Image Tensors & Spatial Manipulation"]
        A["Image File (JPEG/PNG)"] -->|cv2.imread| B["ndarray: (H, W) or (H, W, 3) uint8"]
        B --> C["Slicing Crop: img[r0:r1, c0:c1]"]
        B --> D["Rotation vs Transpose: np.rot90 vs transpose(1,0,2)"]
        B --> E["Image Addition & uint8 Saturation"]
    end

    subgraph S2["2. Primitives & Brightness Control"]
        F["np.zeros, np.where, np.clip"] --> G["Cast uint8 -> float64"]
        G --> H["Shift I + Delta (+50 or -80)"]
        H --> I["Clamp [0, 255] -> uint8"]
    end

    subgraph S3["3. Linear Algebra & Background Replacement"]
        J["2x2 Flip Matrices (Tx, Ty)"]
        K["Rec. 709 Grayscale Projection: img @ w"]
        L["Foreground F - Static Background B"] --> M["Mask Diff < Threshold"]
        M --> N["Composite New Background via np.where"]
    end

    S1 --> S2 --> S3
```

| Notebook | Focus | Key Topics & Implementations |
| :--- | :--- | :--- |
| [01 · NumPy Image Fundamentals & Transforms](notebooks/01_numpy_image_fundamentals_and_transforms.ipynb) | Tensor anatomy, slicing, rotation, addition, and ufuncs | Grayscale vs. BGR/RGB loading (`nature.jpg`), slicing crops, `np.rot90` vs. `transpose(1, 0, 2)`, `uint8` overflow vs. `np.clip` addition (`colorfull-1.jpg`, `colorfull-2.jpg`), aligned ufuncs (`*`, `+`, `-`, `sqrt`, `sin`, ReLU) with transposed `whale.png` |
| [02 · Brightness Adjustment with `np.clip` & `np.where`](notebooks/02_brightness_adjustment_clip_and_where.ipynb) | Primitives and Application 1 | `np.zeros`, `np.where`, scalar/vector `np.clip`, brightness `+50` and `-80` across triple-loop, `np.clip`, and `np.where` implementations, numerical equivalence checks, and timing benchmarks |
| [03 · Geometric Transforms, Grayscale & Background Replacement](notebooks/03_geometric_transforms_grayscale_and_background_replacement.ipynb) | Affine flips, luminance projection, and Application 2 | $2 \times 2$ coordinate flip matrices $T_x, T_y$ vs. `::-1` slicing, Rec. 709 `img @ w` & `img.dot(w)` grayscale conversion, background subtraction (`maxresdefault.jpg`, `background.jpg`, `colorfull-2.jpg`), `uint8` wrap-around diagnostics, and live camera capture pattern |

---

## 1. Digital Image Tensor Representations

### 1.1 Grayscale vs. Color Tensors

A digital image sampled onto a rectangular pixel lattice of height $H$ rows and width $W$ columns is represented numerically as a discrete tensor:

- **Grayscale Image:** A 2D matrix $I \in \{0, \dots, 255\}^{H \times W}$ with `shape = (H, W)` and `ndim = 2`. Each scalar entry $p = I[i, j]$ encodes light intensity from $0$ (pure black) to $255$ (pure white). The total pixel count (spatial resolution) is $H \times W$.
- **Color Image:** A 3D tensor $I \in \{0, \dots, 255\}^{H \times W \times 3}$ with `shape = (H, W, 3)` and `ndim = 3`. Each pixel location $(i, j)$ stores a 3-element vector $\mathbf{p} = [c_0, c_1, c_2]^T$ spanning the additive Red–Green–Blue color cube.

| Property | Grayscale (`cv2.imread(path, 0)`) | Color (`cv2.imread(path, 1)`) |
| :--- | :--- | :--- |
| **Array Rank (`ndim`)** | `2` | `3` |
| **Tensor Shape** | `(Height, Width)` — e.g., `(400, 650)` | `(Height, Width, Channel)` — e.g., `(400, 650, 3)` |
| **Data Type (`dtype`)** | `uint8` (1 byte per element) | `uint8` (1 byte per channel element) |
| **Element Value Range** | $0 \le p \le 255$ | $0 \le r, g, b \le 255$ |
| **Memory Footprint (`nbytes`)** | $H \cdot W$ bytes ($260{,}000$ bytes for `nature.jpg`) | $3 \cdot H \cdot W$ bytes ($780{,}000$ bytes for `nature.jpg`) |

### 1.2 OpenCV BGR vs. Matplotlib RGB Convention

OpenCV (`cv2.imread`) loads 3-channel images in **BGR** order (`channel 0 = Blue`, `channel 1 = Green`, `channel 2 = Red`) for historical hardware compatibility, whereas Matplotlib (`plt.imshow`) and standard deep learning frameworks expect **RGB** order. Displaying an unmodified OpenCV array with `plt.imshow` swaps the red and blue channels. Reversing the last axis (`img[:, :, ::-1]`) or calling `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` restores standard RGB order without copying or altering pixel intensities:

```python
import cv2

img_bgr = cv2.imread("data/nature.jpg", cv2.IMREAD_COLOR)  # shape: (400, 650, 3)
img_gray = cv2.imread("data/nature.jpg", cv2.IMREAD_GRAYSCALE)  # shape: (400, 650)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
```

---

## 2. Spatial Slicing, Rotation, and Axis Transposition

### 2.1 Cropping via NumPy Slicing

Because image rows correspond to the vertical axis ($y \in [0, H)$) and columns correspond to the horizontal axis ($x \in [0, W)$), cropping a rectangular region of interest (ROI) from row $r_0$ to $r_1$ and column $c_0$ to $c_1$ uses standard half-open slice syntax:

$$I_{\text{crop}} = I[r_0:r_1,\; c_0:c_1]$$

For `nature.jpg` of shape `(400, 650, 3)`, slicing `image[50:150, 500:700]` produces a `(100, 150, 3)` sub-image (note that NumPy automatically clamps the upper slice bound `700` to the axis length `650`, yielding width $650 - 500 = 150$). Crucially, basic slicing returns a **memory view** sharing the underlying data buffer with `image` in $O(1)$ time—mutating `img_crop` directly mutates the parent image unless `.copy()` is invoked.

### 2.2 Rotation (`np.rot90`) vs. Axis Transposition (`transpose(1, 0, 2)`)

Both `np.rot90(img)` and `img.transpose(1, 0, 2)` swap the spatial dimensions from `(H, W, C)` to `(W, H, C)`, turning a `(400, 650, 3)` landscape image into a `(650, 400, 3)` portrait image. However, their coordinate mappings are geometrically distinct:

| Operation | Output Shape | Exact Index Mapping $(i', j', c') \leftarrow (i, j, c)$ | Geometric Effect |
| :--- | :---: | :--- | :--- |
| **`np.rot90(img, k=1)`** | `(W, H, C)` | $I'[W - 1 - j,\; i,\; c] = I[i,\; j,\; c]$ | Pure $90^\circ$ counter-clockwise rotation (preserves orientation/handedness) |
| **`img.transpose(1, 0, 2)`** | `(W, H, C)` | $I'[j,\; i,\; c] = I[i,\; j,\; c]$ | Reflection across the main diagonal $i = j$ (swaps height and width axes without reversing rows) |

Notice that `transpose(1, 0, 2)` leaves the channel axis `2` untouched—if you mistakenly call `img.T` (which reverses *all* axes to `(2, 1, 0)`), the output shape becomes `(3, 650, 400)` instead of `(650, 400, 3)`.

### 2.3 Image Addition and `uint8` Overflow Arithmetic

Adding two aligned images $I_1$ and $I_2$ of identical shape `(400, 600, 3)` demonstrates the critical difference between **modular unsigned arithmetic** and **saturated floating-point arithmetic**:

- **Raw `uint8` addition (`img1 + img2`):** NumPy preserves the `uint8` dtype and computes $(I_1 + I_2) \bmod 256$. Any pixel sum exceeding $255$ wraps around to dark values (for example, $200 + 100 = 300 \equiv 44 \pmod{256}$), introducing dark color-inversion speckles.
- **Saturated float addition (`np.clip(img1.astype(float) + img2.astype(float), 0, 255).astype(np.uint8)`):** Computing the sum in 64-bit floating point and clamping to $[0, 255]$ ensures bright highlights saturate cleanly to $255$ without wrap-around.

---

## 3. Core Vectorization Primitives (`np.zeros`, `np.where`, `np.clip`)

### 3.1 Pre-Allocation with `np.zeros`

`np.zeros(shape, dtype=np.float64)` allocates a contiguous zero-initialized buffer of arbitrary rank—for example, `np.zeros((2, 3))` creates a $2 \times 3$ zero matrix, while `np.zeros((height, width, depth))` allocates an empty output image canvas before filling pixels.

### 3.2 Conditional Selection with `np.where`

`np.where(condition, x, y)` implements a branchless, element-wise ternary operator:

$$\text{out}[i] = \begin{cases} x[i] & \text{if } \text{condition}[i] \text{ is True}, \\ y[i] & \text{if } \text{condition}[i] \text{ is False}. \end{cases}$$

For example, given `arr = np.arange(5)` (`[0, 1, 2, 3, 4]`), `np.where(arr < 3, arr, arr * 2)` evaluates the boolean mask `[True, True, True, False, False]` and returns `[0, 1, 2, 6, 8]`.

### 3.3 Interval Clamping with `np.clip`

`np.clip(data, a_min, a_max)` enforces lower and upper bounds element-wise:

$$\text{clip}(x, a_{\min}, a_{\max}) = \min\big(\max(x, a_{\min}),\; a_{\max}\big) = \begin{cases} a_{\min} & \text{if } x < a_{\min}, \\ x & \text{if } a_{\min} \le x \le a_{\max}, \\ a_{\max} & \text{if } x > a_{\max}. \end{cases}$$

Both `a_min` and `a_max` may be scalars (e.g., `np.clip(data, 3, 6)`) or broadcast-compatible arrays (e.g., per-element minimum thresholds `min_list = [3, 4, 1, 1, 1, 4, 4, 4, 4, 4]`).

---

## 4. Application 1: Image Brightness Adjustment

### 4.1 Mathematical Formulation

Changing an image's brightness shifts every intensity value across all spatial coordinates $(i, j)$ and channels $c \in \{0, 1, 2\}$ by a constant offset $\Delta \in \mathbb{R}$ and clamps the result to the valid 8-bit dynamic range $[0, 255]$:

$$I_{\text{out}}(i, j, c) = \text{clip}\big(\text{float}(I_{\text{in}}(i, j, c)) + \Delta,\; 0,\; 255\big)$$

- **Increase brightness ($\Delta > 0$, e.g., $\Delta = +50$):** Shifts all intensities upward; pixels where $I_{\text{in}} + 50 > 255$ saturate at $255$ (pure white).
- **Decrease brightness ($\Delta < 0$, e.g., $\Delta = -80$):** Shifts all intensities downward; pixels where $I_{\text{in}} - 80 < 0$ clamp at $0$ (pure black).

Casting `img = img.astype(float)` *before* adding $\Delta$ is mandatory: if `img` remains `uint8`, adding `-80` to a pixel of value `30` wraps to `206` ($30 - 80 \equiv 206 \pmod{256}$) instead of clamping to `0`!

### 4.2 Three Equivalent Implementations Compared

For an image `img` cast to `float64` with shape `(H, W, C)`:

| Approach | Implementation Pattern | Execution Mechanism | Typical Latency (`400 × 650 × 3`) |
| :--- | :--- | :--- | :--- |
| **1. Triple Nested Loop** | `for i in range(h): for j in range(w): for k in range(c): ...` | $780{,}000$ Python bytecode loop iterations + scalar boxing | Hundreds of milliseconds |
| **2. Vectorized `np.clip`** | `np.clip(img + delta, 0, 255).astype(np.uint8)` | Single-pass C ufunc with SIMD clamping | $\sim 1\text{--}3\text{ ms}$ ($\sim 100\times$ faster) |
| **3. Vectorized `np.where`** | `np.where(shifted > 255., 255., np.where(shifted < 0., 0., shifted))` | Two branchless C mask-and-select passes | $\sim 2\text{--}5\text{ ms}$ |

All three methods produce bit-for-bit identical `uint8` output tensors, while `np.clip` is both the most concise and the fastest.

---

## 5. Geometric Image Flipping via 2D Linear Transformations

In `Applications.ipynb`, image flipping is formulated using $2 \times 2$ coordinate transformation matrices acting on pixel coordinates $(x, y) = (j, i)$ (column index $j$, row index $i$):

### 5.1 Vertical Flip (Reflection Across Horizontal $x$-Axis)

To mirror an image top-to-bottom, negate the vertical coordinate $i$ and translate by $H - 1$ so coordinates remain in $[0, H - 1]$:

$$\begin{bmatrix} j' \\ i' \end{bmatrix} = \underbrace{\begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix}}_{T_x} \begin{bmatrix} j \\ i \end{bmatrix} + \begin{bmatrix} 0 \\ H - 1 \end{bmatrix} = \begin{bmatrix} j \\ H - 1 - i \end{bmatrix}$$

In vectorized NumPy, this coordinate map is achieved in $O(1)$ time as a zero-copy negative-stride view:

```python
flipped_vertical = img[::-1, :, :]  # Equivalent to np.flip(img, axis=0)
```

### 5.2 Horizontal Flip (Reflection Across Vertical $y$-Axis)

To mirror an image left-to-right, negate the horizontal coordinate $j$ and translate by $W - 1$:

$$\begin{bmatrix} j' \\ i' \end{bmatrix} = \underbrace{\begin{bmatrix} -1 & 0 \\ 0 & 1 \end{bmatrix}}_{T_y} \begin{bmatrix} j \\ i \end{bmatrix} + \begin{bmatrix} W - 1 \\ 0 \end{bmatrix} = \begin{bmatrix} W - 1 - j \\ i \end{bmatrix}$$

In vectorized NumPy, this is simply:

```python
flipped_horizontal = img[:, ::-1, :]  # Equivalent to np.flip(img, axis=1)
```

---

## 6. Color-to-Grayscale Conversion via Weighted Dot Product

### 6.1 Rec. 709 Luminance Projection

Human vision is substantially more sensitive to green light than to red or blue light. Consequently, perceptual grayscale conversion computes a weighted linear combination of color channels according to the ITU-R BT.709 standard:

$$Y = 0.2126\,R + 0.7152\,G + 0.0722\,B \approx 0.213\,R + 0.715\,G + 0.072\,B$$

Wait—notice the order in `Applications.ipynb`! Because OpenCV stores pixels in **BGR** order (`[Blue, Green, Red]`), the weight vector used with `cv2.imread` is:

$$\mathbf{w}_{\text{BGR}} = \begin{bmatrix} 0.072 \\ 0.213 \\ 0.715 \end{bmatrix}$$

Look carefully at the subtle bug in the naive triple-loop baseline (`Applications.ipynb` cell 11): initializing `output = np.zeros((height, width, depth))` and accumulating `output[i, j] += img[i, j, k] * transform[k]` broadcasts the scalar sum across all 3 channels of `output[i, j]`, returning a `(400, 650, 3)` redundant RGB-duplicated array instead of a true `(400, 650)` grayscale matrix!

### 6.2 Vectorized Tensor Contraction (`@` and `.dot()`)

Contracting the last axis of `img` of shape `(H, W, 3)` against `w_bgr` of shape `(3,)` directly yields a rank-2 `(H, W)` grayscale image:

$$I_{\text{gray}}[i, j] = \sum_{k=0}^{2} I[i, j, k] \cdot w_k \quad \Longleftrightarrow \quad \texttt{(img @ transform).astype(np.uint8)}$$

Both `img @ transform` and `img.dot(transform)` execute the exact same BLAS-backed contraction over axis `-1`, reducing `(400, 650, 3) @ (3,) -> (400, 650)` with zero Python loops.

---

## 7. Element-Wise NumPy Ufunc Operations on Aligned Images

When two color images $I_1, I_2$ share the same `(400, 650, 3)` shape (for example, `nature.jpg` and `whale.png` after transposing `(650, 400, 3)` $\xrightarrow{\texttt{transpose(1, 0, 2)}}$ `(400, 650, 3)`), NumPy ufuncs operate element-by-element across all $780{,}000$ entries simultaneously:

- **Arithmetic blending & masking:** `img1 * img2`, `img1 + img2`, `img1 - img2`.
- **Nonlinear point-wise transforms:** `np.sqrt(img1)` (dynamic-range compression / gamma-like scaling) and `np.sin(img1)` (periodic intensity modulation).
- **Piecewise activation functions:** `np.where(img1 > 0, img1, 0)` (Rectified Linear Unit, $\text{ReLU}(x) = \max(0, x)$, applied identically in neural network feature maps).

---

## 8. Application 2: Background Subtraction and Replacement

### 8.1 Pipeline Architecture

Background subtraction isolates moving or newly introduced foreground objects from a static scene $B$ (`background.jpg`) given an incoming frame $F$ (`maxresdefault.jpg`), then composites the extracted foreground onto a replacement background $B_{\text{new}}$ (`colorfull-2.jpg`), with all frames resized to `(400, 600, 3)`:

```mermaid
flowchart LR
    F["Incoming Frame F (400x600x3)"] --> Diff["Difference D = |F - B|"]
    B["Static Background B (400x600x3)"] --> Diff
    Diff --> Mask{"D < threshold tau ?"}
    Mask -->|"True (Background)"| NewBG["New Background B_new"]
    Mask -->|"False (Foreground)"| FG["Foreground Pixel F"]
    NewBG --> Out["Composited Output"]
    FG --> Out
```

### 8.2 Signed Absolute Difference vs. `uint8` Subtraction Pitfall

In `Applications.ipynb`, computing `diff = np.subtract(img1, background)` directly on `uint8` arrays triggers unsigned modular wrap-around whenever a background pixel is brighter than the corresponding incoming pixel ($F_{ijc} < B_{ijc}$). For example, in `diff[0, 0, 1]`, a small negative difference of `-3` wraps to `253` ($256 - 3 = 253$). Because `253 >= 100`, that background pixel fails the `diff < 100` test and is falsely classified as foreground!

The mathematically sound foreground detector computes the **absolute intensity difference** in signed `int16` precision (or via `cv2.absdiff`):

$$D(i, j, c) = \big|\text{int16}(F(i, j, c)) - \text{int16}(B(i, j, c))\big|$$

Compositing with a vectorized mask—either per-channel `np.where(abs_diff < tau, fake_background, img1)` or unified across RGB channels via `np.all(abs_diff < tau, axis=-1, keepdims=True)`—eliminates the triple `for`-loop and avoids color-fringing artifacts where one channel falls below $\tau$ while another exceeds it.

---

## References and Further Reading

- NumPy Developers. *NumPy Fundamentals: Array Creation, Indexing, Broadcasting, and Ufuncs*. [https://numpy.org/doc/stable/user/basics.html](https://numpy.org/doc/stable/user/basics.html)
- Bradski, G. & Kaehler, A. *Learning OpenCV 3: Computer Vision in C++ with the OpenCV Library* (BGR memory layout and basic image arithmetic).
- Gonzalez, R. C. & Woods, R. E. *Digital Image Processing* (4th ed., Chapters 2–3: Digital Image Fundamentals & Intensity Transformations).
- International Telecommunication Union. *ITU-R Recommendation BT.709: Parameter values for the HDTV standards for production and international programme exchange* (Rec. 709 luminance coefficients).
