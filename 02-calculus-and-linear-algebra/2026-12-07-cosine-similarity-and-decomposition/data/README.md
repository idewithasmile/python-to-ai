# Session Data: Traffic Sign and Stereo Image Matching Assets (`2026-12-07-cosine-similarity-and-decomposition`)

This directory stores the local image fixtures used in [Cosine Similarity and Decomposition](../README.md). All notebooks load files via relative paths from `../data/` so every experiment runs offline without Google Drive or external URLs.

---

## Directory Contents

| File | Format | Native Shape (`H x W x C`) | `dtype` | Size (bytes) | Primary Usage |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `sign1.png` | Lossless PNG | `(55, 54, 3)` | `uint8` | 4,113 | Reference speed-limit `60` traffic sign (bright lighting) |
| `sign2.png` | Lossless PNG | `(107, 104, 3)` | `uint8` | 11,776 | Target speed-limit `60` traffic sign (darker lighting, different native resolution) |
| `sign3.png` | Lossless PNG | `(50, 50, 3)` | `uint8` | 5,150 | Negative class `STOP` traffic sign for L1 vs. cosine similarity comparison |
| `query.png` | Lossless PNG | `(1110, 1282, 3)` | `uint8` | 2,465,063 | Stereo query image of a potted aloe plant against a patterned backdrop; also used for SVD image compression |
| `data1.png` | Lossless PNG | `(1110, 1282, 3)` | `uint8` | 2,452,351 | Matching stereo viewpoint of the same aloe plant (horizontally shifted perspective) |
| `data2.png` | Lossless PNG | `(1110, 1252, 3)` | `uint8` | 2,394,892 | Non-matching scene showing only the patterned cloth backdrop without the aloe plant |

---

## Pixel Tensor & Numerical Conventions

- **Channel Order:** `cv2.imread(path, cv2.IMREAD_COLOR)` loads images in **BGR** channel order as `uint8` arrays of shape `(H, W, 3)`. Before displaying with Matplotlib, convert channels via `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` or slice reversal `img[:, :, ::-1]`.
- **Resizing for Vector Comparison:** Vectorized inner products and L1 pixel differences require matching tensor dimensions. Traffic sign pairs are resized to `(100, 100, 3)` (30,000-element vectors), and stereo image pairs are resized to `(200, 200, 3)` (120,000-element vectors). Note that `cv2.resize(img, (width, height))` takes `(width, height)` in $(x, y)$ order.
- **Unsigned Integer Underflow Warning:** Subtracting two `uint8` arrays directly (`img1 - img2`) wraps negative differences modulo 256 (for example, `10 - 20 == 246` in `uint8`). Always cast to `np.float64` (or use `cv2.absdiff`) before computing L1 distances or cosine similarities.
