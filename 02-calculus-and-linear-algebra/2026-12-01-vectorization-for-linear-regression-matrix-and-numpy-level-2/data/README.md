# Session Datasets (`data.csv` and `advertising.csv`)

## Overview

This directory holds the two regression datasets used across the Level 2 vectorization notebooks:

1. **`data.csv`**: A 4-sample residential house area-and-price table used to trace 1-sample, mini-batch ($m = 2$), and full-batch ($N = 4$) vectorized gradient descent step-by-step.
2. **`advertising.csv`**: A 200-sample multi-feature tabular dataset mapping advertising channel budgets (`TV`, `Radio`, `Newspaper`) to product `Sales`, demonstrating how vectorized linear regression scales seamlessly from $1$ feature to $d$ features.

## File Inventory

| File | Format | Rows (excl. header) | Columns | Header Present |
| :--- | :--- | :---: | :---: | :---: |
| `data.csv` | Comma-separated values | 4 | 2 | No |
| `advertising.csv` | Comma-separated values | 200 | 4 | Yes |

## Schema 1: `data.csv` (House Area vs. Price)

| Column Index | Logical Field | Data Type | Units | Description | Observed Range |
| :---: | :--- | :--- | :--- | :--- | :--- |
| `0` | `area` | Float | $100\text{ m}^2$ | Residential floor area | $[3.5, 6.7]$ |
| `1` | `price` | Float | $10\text{ taels of gold}$ | Sale price of the property | $[4.6, 9.1]$ |

### Complete Records (`data.csv`)

| Sample Index ($i$) | Area ($x_i$) | Price ($y_i$) |
| :---: | :---: | :---: |
| `0` | `6.7` | `9.1` |
| `1` | `4.6` | `5.9` |
| `2` | `3.5` | `4.6` |
| `3` | `5.5` | `6.7` |

## Schema 2: `advertising.csv` (Multi-Channel Advertising vs. Sales)

| Column Index | Column Name | Data Type | Units | Description | Observed Range | Mean (Std) |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `0` | `TV` | Float | Thousands of USD | TV advertising budget | $[0.7, 296.4]$ | $147.04$ ($85.64$) |
| `1` | `Radio` | Float | Thousands of USD | Radio advertising budget | $[0.0, 49.6]$ | $23.26$ ($14.81$) |
| `2` | `Newspaper` | Float | Thousands of USD | Newspaper advertising budget | $[0.3, 114.0]$ | $30.55$ ($21.72$) |
| `3` | `Sales` | Float | Thousands of units | Product sales volume (target $y$) | $[1.6, 27.0]$ | $15.13$ ($5.27$) |

## Ingestion and Bias-First Augmentation with NumPy

```python
import numpy as np

# 1. Single-feature dataset (headerless)
house_raw = np.genfromtxt("../data/data.csv", delimiter=",")
areas = house_raw[:, 0:1]
prices = house_raw[:, 1:]
x_house = np.hstack([np.ones((areas.shape[0], 1)), areas])  # shape: (4, 2)

# 2. Multi-feature dataset (skip header row)
adv_raw = np.genfromtxt("../data/advertising.csv", delimiter=",", skip_header=1)
features = adv_raw[:, :3]
sales = adv_raw[:, 3:]
x_adv = np.hstack([np.ones((features.shape[0], 1)), features])  # shape: (200, 4)
```
