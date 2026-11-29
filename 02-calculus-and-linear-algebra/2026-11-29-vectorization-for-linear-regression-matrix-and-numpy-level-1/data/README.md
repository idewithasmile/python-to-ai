# House Area and Price Dataset (`data.csv`)

## Overview

This dataset contains four paired observations of residential house floor area and corresponding sale price. It serves as an analytically transparent benchmark for practicing 2D array loading (`np.genfromtxt`), rank-preserving column slicing (`[:, 0:1]` vs. `[:, 1]`), bias-column augmentation (`np.hstack`), and single-sample vectorized stochastic gradient descent (SGD) for linear regression.

## File Inventory

- `data.csv`: Headerless comma-separated values (CSV) file containing 4 sample rows and 2 numerical columns.

## Data Schema

| Column Index | Logical Field | Data Type | Units | Description | Observed Range |
| :---: | :--- | :--- | :--- | :--- | :--- |
| `0` | `area` | Float | $100\text{ m}^2$ | Residential floor area | $[3.5, 6.7]$ |
| `1` | `price` | Float | $10\text{ taels of gold}$ | Sale price of the property | $[4.6, 9.1]$ |

## Complete Dataset Records

| Sample Index ($i$) | Area ($x_i$) | Price ($y_i$) |
| :---: | :---: | :---: |
| `0` | `6.7` | `9.1` |
| `1` | `4.6` | `5.9` |
| `2` | `3.5` | `4.6` |
| `3` | `5.5` | `6.7` |

## Ingestion and Bias Augmentation with NumPy

```python
import numpy as np

# Load headerless CSV into a (4, 2) float64 array
raw_data = np.genfromtxt("../data/data.csv", delimiter=",")

# Preserve 2D column-vector shape (4, 1) via slice 0:1, and 1D target vector (4,)
areas = raw_data[:, 0:1]
prices = raw_data[:, 1]

# Augment feature matrix with a bias column of ones -> shape (4, 2)
n_samples = areas.shape[0]
design_matrix = np.hstack([areas, np.ones((n_samples, 1))])
```
