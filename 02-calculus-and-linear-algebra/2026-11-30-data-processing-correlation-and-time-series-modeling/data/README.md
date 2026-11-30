# Cryptocurrency Hourly OHLCV & Quantitative Forecasting Datasets

## Overview

This directory contains three hourly cryptocurrency market datasets (`1INCHUSDT.csv`, `AAVEUSDT.csv`, and `ADAUSDT.csv`) formatted for quantitative time-series modeling and exploratory data analysis (NestQuant benchmark). Each row represents a 1-hour candlestick bar (`OPEN`, `HIGH`, `LOW`, `CLOSE`), base and quote trading volumes, order-flow aggression metrics (taker buy volumes and trade counts), and a normalized continuous target `LABEL` in $[0.0, 1.0]$.

All three files are complete with zero missing values (`0` nulls) and follow an identical 13-column schema.

---

## File Inventory

| File | Trading Pair | Rows | Columns | Time Range (UTC) | `CLOSE` Range | `LABEL` Mean | Size |
| :--- | :--- | :---: | :---: | :--- | :--- | :---: | :---: |
| `1INCHUSDT.csv` | `1INCH/USDT` | 18,362 | 13 | `2021-01-24 05:00` – `2023-02-28 23:00` | $[0.373, 7.7105]$ | `0.356193` | ~2.10 MB |
| `AAVEUSDT.csv` | `AAVE/USDT` | 20,062 | 13 | `2020-11-14 03:00` – `2023-02-28 23:00` | $[46.50, 656.26]$ | `0.463870` | ~2.30 MB |
| `ADAUSDT.csv` | `ADA/USDT` | 41,873 | 13 | `2018-05-17 04:00` – `2023-02-28 23:00` | $[0.02069, 3.08]$ | `0.488058` | ~5.13 MB |

---

## Data Schema

| Column | Data Type | Units / Domain | Description |
| :--- | :--- | :--- | :--- |
| `OPEN_TIME` | `float64` | Unix milliseconds (UTC) | Opening timestamp of the 1-hour candlestick interval |
| `OPEN` | `float64` | Quote currency (USDT) | Opening price at the start of the hourly bar |
| `HIGH` | `float64` | Quote currency (USDT) | Maximum traded price during the hourly bar |
| `LOW` | `float64` | Quote currency (USDT) | Minimum traded price during the hourly bar |
| `CLOSE` | `float64` | Quote currency (USDT) | Closing price at the end of the hourly bar |
| `VOLUME` | `float64` | Base asset units | Total base asset volume traded during the hour |
| `QUOTE_ASSET_VOLUME` | `float64` | Quote currency (USDT) | Total quote asset (USDT) volume traded during the hour |
| `NUMBER_OF_TRADES` | `int64` | Integer count | Total number of executed trades in the interval |
| `TAKER_BUY_BASE_ASSET_VOLUME` | `float64` | Base asset units | Base volume executed by market-buy (taker) orders |
| `TAKER_BUY_QUOTE_ASSET_VOLUME` | `float64` | Quote currency (USDT) | Quote volume executed by market-buy (taker) orders |
| `YEAR_AND_MONTH` | `int64` | `YYYYMM` integer | Calendar year and month tag (e.g., `202302`) |
| `SYMBOL` | `str` | Trading pair ticker | Asset identifier (`1INCHUSDT`, `AAVEUSDT`, or `ADAUSDT`) |
| `LABEL` | `float64` | $[0.0, 1.0]$ | Normalized continuous quantitative forecast target |

---

## Ingestion Examples

### Loading with `pandas`

```python
import pandas as pd

df = pd.read_csv("../data/ADAUSDT.csv")
df["TIMESTAMP"] = pd.to_datetime(df["OPEN_TIME"], unit="ms", utc=True)
df = df.sort_values("TIMESTAMP").reset_index(drop=True)
print(df.shape, df["TIMESTAMP"].min(), df["TIMESTAMP"].max())
```

### Loading Multi-Asset Panels with `polars`

```python
from pathlib import Path
import polars as pl

csv_paths = sorted(Path("../data").glob("*.csv"))
panel = pl.concat([pl.read_csv(path) for path in csv_paths]).with_columns(
    pl.from_epoch(pl.col("OPEN_TIME").cast(pl.Int64), time_unit="ms").alias("TIMESTAMP")
)
print(panel.group_by("SYMBOL").len())
```
