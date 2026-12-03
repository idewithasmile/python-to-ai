# Session Dataset (`advertising.csv`)

## Overview

This directory contains `advertising.csv`, the 200-sample multi-channel advertising dataset used across the vectorized gradient descent, Normal Equation, and cross-validation notebooks in this practice lab.

## File Inventory

| File | Format | Rows (excl. header) | Columns | Header Present |
| :--- | :--- | :---: | :---: | :---: |
| `advertising.csv` | Comma-separated values | 200 | 4 | Yes (`TV,Radio,Newspaper,Sales`) |

## Schema: `advertising.csv`

| Column Index | Column Name | Data Type | Units | Description | Observed Range | Mean (Std) |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: |
| `0` | `TV` | Float | Thousands of USD | TV advertising budget | $[0.70, 296.40]$ | $147.04$ ($85.64$) |
| `1` | `Radio` | Float | Thousands of USD | Radio advertising budget | $[0.00, 49.60]$ | $23.26$ ($14.81$) |
| `2` | `Newspaper` | Float | Thousands of USD | Newspaper advertising budget | $[0.30, 114.00]$ | $30.55$ ($21.72$) |
| `3` | `Sales` | Float | Thousands of units | Product sales volume (regression target $y$) | $[1.60, 27.00]$ | $15.13$ ($5.27$) |

## Local Loading & Bias Augmentation

```python
from pathlib import Path

import numpy as np

data = np.genfromtxt(Path("../data/advertising.csv"), delimiter=",", skip_header=1)
X = data[:, :3]  # shape: (200, 3)
y = data[:, 3:]  # shape: (200, 1)

# Mean normalization and bias column augmentation
maxi, mini, avg = np.max(X), np.min(X), np.mean(X)
X_norm = (X - avg) / (maxi - mini)
X_b = np.c_[np.ones((X.shape[0], 1)), X_norm]  # shape: (200, 4)
```
