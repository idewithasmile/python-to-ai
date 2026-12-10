# Session Data: Diamond Price Forecasting (`2026-12-10`)

This directory stores the local tabular dataset used across the notebooks in [Diamond Price Forecasting](../README.md). Every file is loaded via relative paths from `../data/` so all notebooks run cleanly offline without Google Drive or external downloads.

---

## File Inventory

| File | Format | Shape / Size | Header | Primary Usage |
| :--- | :--- | :---: | :--- | :--- |
| `diamonds.csv` | CSV (tabular) | `53,940` rows $\times$ `11` columns (`1` index + `9` features + `1` target) | `"",carat,cut,color,clarity,depth,table,price,x,y,z` | Exploratory data analysis, ordinal encoding, outlier filtering, and training/evaluating mini-batch Linear Regression |

---

## Tabular Schema: `diamonds.csv`

| Column Index | Column Name | Type | Description | Values / Range |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `Unnamed: 0` | Integer | 1-based row index from source export (dropped before modeling) | `1` to `53940` |
| `1` | `carat` | Float | Weight of the diamond in carats | `[0.20, 5.01]` |
| `2` | `cut` | Categorical (Ordinal) | Quality of the diamond's cut | `Fair` (0), `Good` (1), `Very Good` (2), `Premium` (3), `Ideal` (4) |
| `3` | `color` | Categorical (Ordinal) | Diamond color grade, from worst (`J`) to best (`D`) | `J` (0), `I` (1), `H` (2), `G` (3), `F` (4), `E` (5), `D` (6) |
| `4` | `clarity` | Categorical (Ordinal) | Measurement of how clear/clean the diamond is | `I1` (0), `SI2` (1), `SI1` (2), `VS2` (3), `VS1` (4), `VVS2` (5), `VVS1` (6), `IF` (7) |
| `5` | `depth` | Float | Total depth percentage: $2z / (x + y)$ | `[43.0, 79.0]` |
| `6` | `table` | Float | Width of top of diamond relative to widest point (%) | `[43.0, 95.0]` |
| `7` | `price` | Integer | Target price in US dollars (USD) | `[326, 18823]` |
| `8` | `x` | Float | Length in mm (20 rows in raw data have `0` in `x`, `y`, or `z`) | `[0.00, 10.74]` |
| `9` | `y` | Float | Width in mm | `[0.00, 58.90]` |
| `10` | `z` | Float | Depth in mm | `[0.00, 31.80]` |

---

## Preprocessing Summary

1. Drop the redundant `Unnamed: 0` index column (`53,940` $\times$ `10`).
2. Map ordinal categorical columns (`color`, `clarity`, `cut`) to integer ranks.
3. Remove `20` physically invalid rows where `x == 0`, `y == 0`, or `z == 0` (`53,920` rows remaining).
4. Sequentially filter extreme upper-tail outliers above the 99th percentile (`< quantile(0.99)`) on `depth`, `table`, `x`, `y`, and `z` (`51,130` rows remaining).
5. Split 80/20 into `40,904` training samples and `10,226` test samples, then standardize features using training-set mean and standard deviation (`z`-score normalization).

---

## Local Loading Example

```python
from pathlib import Path
import pandas as pd

DATA_PATH = Path("../data/diamonds.csv")
diamond_df = pd.read_csv(DATA_PATH).drop(columns=["Unnamed: 0"])
print(diamond_df.shape)  # (53940, 10)
```
