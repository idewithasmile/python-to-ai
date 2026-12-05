# Session Data: Image and Background Subtraction Fixtures (`2026-12-05-basic-linear-algebra-and-applications`)

This directory stores the local image assets used across the notebooks in [Basic Linear Algebra and its Applications](../README.md). Every file is loaded via relative paths from `../data/` so all notebooks execute offline without Google Drive or external URLs.

---

## Directory Contents

| File | Format | Native Shape (`H x W x C`) | `dtype` | Primary Usage |
| :--- | :--- | :---: | :---: | :--- |
| `nature.png` | Lossless PNG | `(500, 1200, 3)` | `uint8` | Brightness increase (`+50`) and decrease (`-80`) with `np.clip` and `np.where`, 2D reflection matrix flipping, and Rec. 709 grayscale projection |
| `image.jpg` | RGB/BGR JPEG | `(858, 1400, 3)` | `uint8` | Region manipulation: drawing a bounding box via slice assignment and cropping a region of interest (`[120:850, 470:800, :]`) |
| `background.png` | Lossless PNG | `(480, 640, 3)` | `uint8` | Static reference background $B$ (resized to $640 \times 480$) for foreground mask extraction |
| `StillImage.png` | Lossless PNG | `(480, 640, 3)` | `uint8` | Incoming foreground-plus-background frame $I$ (resized to $640 \times 480$) for background subtraction |
| `FakeBackground.png` | Lossless PNG | `(801, 1601, 3)` | `uint8` | Replacement backdrop $F$ (resized to $640 \times 480$) composited onto static background pixels via `np.where` |

---

## Pixel Tensor Conventions

- **Color Channel Order (OpenCV vs. Matplotlib):** `cv2.imread(path, cv2.IMREAD_COLOR)` returns a 3D `numpy.ndarray` of shape `(Height, Width, 3)` in **BGR** channel order, whereas `matplotlib.pyplot.imshow` expects **RGB** channel order. Notebooks convert BGR to RGB via `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` or slice reversal `img[:, :, ::-1]` before plotting.
- **Coordinate Indexing:** NumPy arrays index spatial dimensions as `img[row, col, channel]` (vertical axis $y$ first, horizontal axis $x$ second), whereas `cv2.resize(img, (width, height))` specifies `(width, height)` in $(x, y)$ order.
- **Arithmetic Safety:** All `uint8` images store unsigned 8-bit integers in $[0, 255]$. Arithmetic adjustments (`+50`, `-80`, or difference computations) cast arrays to `float64` or use `cv2.absdiff` before clamping and casting back to `uint8` to avoid modulo-$256$ wrap-around.
