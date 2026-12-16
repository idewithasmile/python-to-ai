# Session Datasets

This directory contains the two tabular datasets used in the nonlinear and multivariable polynomial regression notebooks.

## 1. `Salaries.csv`

- **Rows:** 10 observations (plus 1 header row)
- **Task:** Univariate regression — predict compensation (`Salary`) from career level (`Level`)

| Column | Type | Description |
| :--- | :--- | :--- |
| `Position` | `string` | Job title (e.g., `Business Analyst`, `Manager`, `CEO`) |
| `Level` | `integer` | Seniority rank from `1` to `10` |
| `Salary` | `integer` | Annual compensation in USD (`45000` to `1000000`) |

## 2. `Fish.csv`

- **Rows:** 159 observations (plus 1 header row)
- **Task:** Multivariable regression — predict fish `Weight` from species and five body measurements

| Column | Type | Description |
| :--- | :--- | :--- |
| `Species` | `string` | Fish species (`Bream`, `Parkki`, `Perch`, `Pike`, `Roach`, `Smelt`, `Whitefish`) |
| `Weight` | `float` | Target weight in grams (`0.0` outlier present in one `Roach` record) |
| `VerticalLen` | `float` | Vertical length in cm |
| `DiagonalLen` | `float` | Diagonal length in cm |
| `CrossLen` | `float` | Cross length in cm |
| `Height` | `float` | Body height in cm |
| `Width` | `float` | Diagonal body width in cm |

> **Data quality note:** `Fish.csv` contains one `Roach` entry with `Weight = 0.0`. Consider inspecting or filtering invalid measurements when reporting production metrics.
