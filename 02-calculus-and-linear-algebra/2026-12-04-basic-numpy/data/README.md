# Session Data: Image Processing Fixtures (`2026-12-04-basic-numpy`)

This directory stores the local image assets used across the three notebooks in [Basic NumPy & Image Processing](../README.md). Every file is loaded via relative paths from `../data/` so all notebooks execute offline without Google Drive or external URLs.

---

## Directory Contents

| File | Format | Native Shape (`H × W × C`) | `dtype` | Primary Usage |
| :--- | :--- | :---: | :---: | :--- |
| `nature.jpg` | RGB/BGR JPEG | `(400, 650, 3)` | `uint8` | Reading/writing, slicing (`[50:150, 500:700]`), `np.rot90`, `transpose(1, 0, 2)`, brightness adjustment (`+50`, `-80`), geometric flipping, and Rec. 709 grayscale conversion |
| `colorfull-1.jpg` | RGB/BGR JPEG | `(495, 743, 3)` | `uint8` | Resized to `(400, 600, 3)` for pixel-wise image addition and saturation demonstrations |
| `colorfull-2.jpg` | RGB/BGR JPEG | `(1372, 2484, 3)` | `uint8` | Resized to `(400, 600, 3)` as the second operand in image addition and as the replacement background (`fake_background`) in background subtraction |
| `background.jpg` | RGB/BGR JPEG | `(2000, 3000, 3)` | `uint8` | Resized to `(400, 600, 3)` as the static reference background $B$ for background subtraction |
| `maxresdefault.jpg` | RGB/BGR JPEG | `(720, 1280, 3)` | `uint8` | Resized to `(400, 600, 3)` as the foreground-plus-background input frame $F$ for background subtraction |
| `whale.png` | Lossless PNG | `(650, 400, 3)` | `uint8` | Procedurally generated portrait-oriented `(650, 400, 3)` image transposed via `(1, 0, 2)` to match `nature.jpg` `(400, 650, 3)` for element-wise NumPy ufunc operations (`*`, `+`, `-`, `np.sqrt`, `np.sin`, ReLU) |

---

## Pixel Tensor Conventions

- **Color Channel Order (OpenCV vs. Matplotlib):** `cv2.imread(path, 1)` returns a 3D `numpy.ndarray` of shape `(Height, Width, 3)` in **BGR** channel order, whereas `matplotlib.pyplot.imshow` expects **RGB** channel order. Notebooks convert BGR to RGB via `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` or slice reversal `img[:, :, ::-1]` before plotting.
- **Grayscale Loading:** `cv2.imread(path, 0)` returns a 2D `numpy.ndarray` of shape `(Height, Width)` with intensity values in $[0, 255]$.
- **Arithmetic Safety:** All `uint8` images store unsigned 8-bit integers in $[0, 255]$. Adding, subtracting, or multiplying directly on `uint8` wraps modulo $256$; arithmetic notebooks cast to `float64` or `int16` before applying `np.clip(..., 0, 255)` or `np.where(...)` and casting back to `uint8`.
