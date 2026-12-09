# Session Data: Linear Algebra, Background Subtraction, and Cross-Validation (`2026-12-09`)

This directory stores the local tabular and image datasets used across the notebooks in [Cosine Similarity, Background Subtraction, and K-Fold CV Practice Lab](../README.md). Every file is loaded via relative paths from `../data/` so all notebooks run cleanly offline without Google Drive or external downloads.

---

## File Inventory

| File | Format | Shape / Size | `dtype` / Header | Primary Usage |
| :--- | :--- | :---: | :--- | :--- |
| `advertising.csv` | CSV (tabular) | `200` rows $\times$ `4` columns | Header: `TV,Radio,Newspaper,Sales` | Training and evaluating Batch Gradient Descent under 5-Fold Cross-Validation |
| `background.png` | Lossless PNG | `(480, 640, 3)` | `uint8` (BGR via OpenCV) | Static green-screen reference background $B$ |
| `StillImage.png` | Lossless PNG | `(480, 640, 3)` | `uint8` (BGR via OpenCV) | Observed foreground-plus-background frame $I$ |
| `FakeBackground.png` | Lossless PNG | `(801, 1601, 3)` | `uint8` (BGR via OpenCV) | Replacement backdrop $F$ (resized to `(640, 480)`) |

---

## Tabular Schema: `advertising.csv`

| Column Index | Column Name | Type | Units | Description | Range | Mean (Std) |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: |
| `0` | `TV` | Float | Thousands of USD | TV advertising spend | $[0.70, 296.40]$ | $147.04$ ($85.64$) |
| `1` | `Radio` | Float | Thousands of USD | Radio advertising spend | $[0.00, 49.60]$ | $23.26$ ($14.81$) |
| `2` | `Newspaper` | Float | Thousands of USD | Newspaper advertising spend | $[0.30, 114.00]$ | $30.55$ ($21.72$) |
| `3` | `Sales` | Float | Thousands of units | Target product sales $y$ | $[1.60, 27.00]$ | $15.13$ ($5.27$) |

---

## Local Loading Examples

### Tabular Data (`advertising.csv`)

```python
from pathlib import Path
import numpy as np

data = np.genfromtxt(Path("../data/advertising.csv"), delimiter=",", skip_header=1)
X = data[:, :3]  # (200, 3)
y = data[:, 3:]  # (200, 1)
```

### Image Data (`cv2.imread`)

```python
from pathlib import Path
import cv2

DATA_DIR = Path("../data")
target_size = (640, 480)  # (width, height)

bg1 = cv2.resize(cv2.imread(str(DATA_DIR / "background.png"), cv2.IMREAD_COLOR), target_size)
obs = cv2.resize(cv2.imread(str(DATA_DIR / "StillImage.png"), cv2.IMREAD_COLOR), target_size)
bg2 = cv2.resize(cv2.imread(str(DATA_DIR / "FakeBackground.png"), cv2.IMREAD_COLOR), target_size)
```
