# Data Processing, Correlation, and Time-Series Modeling

[Back to Module 02](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-11-30 · **Module:** 02 — Mathematics for Machine Learning (Calculus & Linear Algebra)  
**Format:** Textbook-grade study guide, multimodal preprocessing & financial microstructure derivations, pipeline architecture diagrams, and three executable Jupyter notebooks.

---

## Overview

Real-world machine learning systems rarely start with clean, ready-to-fit tensors. Before any model can optimize a loss surface, practitioners must understand the statistical geometry of raw data across modalities—**images**, **text**, and **tabular time series**—and align feature engineering with both mathematical properties (skewness, collinearity, stationarity, temporal ordering) and domain mechanics.

This session bridges **multimodal data preprocessing** with an end-to-end **quantitative cryptocurrency forecasting pipeline** (modeled on the NestQuant benchmark over hourly OHLCV bars for `1INCHUSDT`, `AAVEUSDT`, and `ADAUSDT`):

1. **Multimodal Data Processing:** Extracting local gradient descriptors in computer vision (**HOG** and **SIFT**), structuring **NLP** preprocessing pipelines (segmentation, normalization, grammatical tagging, and pretrained embeddings), and diagnosing tabular distributions via **log transformations**, **histograms/KDEs**, **scatter plots**, **boxplots**, and **correlation heatmaps**.
2. **Quantitative Forecasting & Candlestick Structure:** Interpreting hourly Open-High-Low-Close-Volume (**OHLCV**) bars, order-flow attributes (`TAKER_BUY_BASE_ASSET_VOLUME`, `NUMBER_OF_TRADES`), macro context (CPI, GDP, interest rates), and hourly multi-horizon evaluation schedules.
3. **Correlation & Three-Pillar Evaluation:** Formalizing **Pearson correlation** ($r \in [-1, 1]$), **Spearman rank correlation** ($\rho$), **directional (up/down) accuracy**, and regression error metrics (`MAE`, `MSE`, `RMSE`), and explaining why raw price levels exhibit strong internal collinearity yet weak direct linear correlation with normalized forecast targets.
4. **Market Microstructure & Domain Features:** Deriving actionable features from economic **supply and demand**, **aggressive market orders vs. passive limit orders**, **accumulation vs. distribution regimes**, **candlestick body/wick geometry**, and **volume-weighted order-flow imbalance**.
5. **Reproducible Time-Series Engineering:** Designing a modular forecasting pipeline with **chronological grid alignment**, **cyclical sinusoidal time encodings**, **sliding-window lag tensors**, **leak-free chronological train/validation/test splits**, and **train-only Min-Max scaling**.

---

## Learning outcomes

By the end of this session, you should be able to:

- Compute 2D image finite-difference gradients ($G_x$, $G_y$), gradient magnitude, and orientation histograms (**HOG** intuition), and explain why scale-invariant keypoints (**SIFT**) capture local structure.
- Outline the core stages of an **NLP** preprocessing pipeline (sentence/word segmentation, normalization, stemming/lemmatization, POS/dependency tagging, and contextual vector representations).
- Diagnose right-skewed tabular targets and apply $\log(1 + x)$ transformations to stabilize variance and approximate normality.
- Interpret **distribution plots**, **scatter plots**, **boxplots**, and **correlation matrices** to identify outliers, nonlinearities, and multicollinear feature blocks.
- Compute and interpret **Pearson correlation** ($r$), **Spearman rank correlation** ($\rho$), **directional accuracy**, `MAE`, `MSE`, and `RMSE` between forecasts $\hat{y}$ and targets $y$.
- Translate **market microstructure** principles (law of supply and demand, market-order aggression, candle body/shadow ratios, close-location value, and taker buy ratio) into quantitative features.
- Implement leak-free **chronological sliding-window datasets**, **cyclical time encodings**, and **train-only feature scaling** for linear and gradient-boosted time-series baselines.

---

## Session Map

```mermaid
flowchart TD
    subgraph S1["1. Multimodal Data Processing"]
        A["Vision: HOG Gradients & SIFT Keypoints"] --> D["Unified Vector Representations"]
        B["Text: Tokenization, Cleaning & Embeddings"] --> D
        C["Tabular: Log Transform, Boxplot, Scatter & Heatmap"] --> D
    end

    subgraph S2["2. Correlation & Domain Microstructure"]
        E["OHLCV Candlestick Bars & Taker Flow"] --> F["Collinearity vs Target Correlation"]
        F --> G["Supply/Demand & Institutional Footprint Features"]
    end

    subgraph S3["3. End-to-End Time-Series Pipeline"]
        H["Chronological Sort & Cyclical Sin/Cos Encoding"] --> I["Sliding-Window Lag Tensors"]
        I --> J["Strict Time Split + Train-Only Min-Max Scaling"]
        J --> K["Baselines: Linear, Ridge, Gradient Boosting"]
        K --> L["3-Pillar Eval: Pearson r, Trend Acc, MAE/RMSE"]
    end

    S1 --> S2
    S2 --> S3
```

| Notebook | Focus | Key Implementations |
| :--- | :--- | :--- |
| [01 · Multimodal Data Processing & EDA](notebooks/01_multimodal_data_processing_and_eda.ipynb) | Vision gradients, text cleaning, and tabular EDA | 2D finite-difference HOG magnitudes/angles, text normalization & TF-IDF, log transforms, distributions, boxplots, and OHLCV correlation heatmaps |
| [02 · Correlation Metrics & Market Microstructure](notebooks/02_correlation_metrics_and_market_microstructure.ipynb) | Statistical association & domain feature engineering | Pearson/Spearman correlation, directional accuracy, `MAE`/`MSE`/`RMSE`, candle geometry, close-location value, and taker-buy imbalance |
| [03 · Time-Series Windowing & Baseline Modeling](notebooks/03_time_series_windowing_and_baseline_modeling.ipynb) | End-to-end chronological forecasting pipeline | Cyclical time encoding, 24-hour sliding lag windows, leak-free time splits, train-only Min-Max scaling, `LinearRegression` vs. `HistGradientBoostingRegressor` |

---

## 1. Multimodal Data Processing Foundations

Before modeling, raw observations must be transformed into numerical structures whose invariants match the problem domain.

### 1.1 Image Data Processing: HOG and SIFT

Raw pixel intensities are sensitive to illumination shifts, small translations, and background clutter. Classical computer vision extracts **local gradient geometry** rather than relying directly on raw RGB values:

1. **Histogram of Oriented Gradients (HOG):**
   For a grayscale image $I(x, y)$, discrete spatial derivatives approximate horizontal and vertical intensity changes:
   $$G_x(x, y) = I(x + 1, y) - I(x - 1, y), \qquad G_y(x, y) = I(x, y + 1) - I(x, y - 1)$$
   From these two components, each pixel receives a **gradient magnitude** $M(x, y)$ and **gradient orientation** $\theta(x, y)$:
   $$M(x, y) = \sqrt{G_x(x, y)^2 + G_y(x, y)^2}, \qquad \theta(x, y) = \mathrm{atan2}\bigl(G_y(x, y),\, G_x(x, y)\bigr)$$
   Pixels are grouped into spatial cells (e.g., $8 \times 8$ pixels), and gradient magnitudes are accumulated into quantized orientation bins (e.g., $9$ bins over $[0^\circ, 180^\circ)$ or $[0^\circ, 360^\circ)$), followed by block-wise $L_2$ normalization for illumination invariance.

2. **Scale-Invariant Feature Transform (SIFT):**
   While HOG produces a dense grid descriptor suited for fixed-window detection, **SIFT** detects sparse, repeatable **keypoints** across multiple scales via Difference-of-Gaussians (DoG) extrema, assigns each keypoint a canonical dominant orientation, and summarizes the surrounding gradient field into a rotation- and scale-invariant descriptor vector.

### 1.2 Text Data Processing Pipelines

Unstructured text requires deterministic normalization and structural decomposition before vectorization:

| Stage | Operations | Purpose |
| :--- | :--- | :--- |
| **Split Text** | Sentence detection, tokenization, $n$-gram generation, word segmentation | Partition raw character streams into discrete lexical units |
| **Clean Text** | Case folding, spell checking/normalization, stopword removal | Collapse surface variants and remove low-information tokens |
| **Understand Grammar** | Stemming, lemmatization, Part-of-Speech (POS) tagging, dependency parsing | Recover canonical roots and syntactic relationships |
| **Pattern Matching** | Regex matchers, date/entity chunkers | Extract structured entities and domain spans |
| **Vector Representation** | TF-IDF, static word vectors (GloVe), contextual transformers (BERT, RoBERTa, T5, XLM-RoBERTa) | Map discrete tokens into continuous vector spaces for downstream classification, QA, NER, translation, and summarization |

### 1.3 Tabular Data Processing and Log Transformation

Tabular features frequently span orders of magnitude and exhibit heavy positive skew (for example, `SalePrice` in housing data or `VOLUME` and `NUMBER_OF_TRADES` in cryptocurrency markets). Heavy right skew causes least-squares models to overweight extreme tail points and violates homoscedasticity assumptions.

Applying a **logarithmic transformation**:
$$z = \ln(1 + x) \quad \text{for } x \ge 0$$
compresses large right-tail values while expanding differences near zero, pulling skewed empirical distributions closer to a Gaussian profile.

Four complementary exploratory diagnostics guide tabular preprocessing:

- **Distribution Plots (Histograms + KDE):** Reveal multimodality, zero-inflation, truncation, and skewness before and after transformation.
- **Scatter Plots:** Visualize bivariate functional relationships, heteroscedasticity, and isolated leverage points between predictors and targets.
- **Boxplots:** Summarize median, interquartile range ($\text{IQR} = Q_3 - Q_1$), and extreme outliers across categorical groups or market regimes.
- **Correlation Matrices:** Display pairwise linear associations across all numerical features simultaneously.

### 1.4 Correlation Matrices and Collinearity Diagnostics

In a correlation matrix heatmap (such as housing features, Titanic attributes, or cryptocurrency OHLCV bars), two patterns immediately stand out:

1. **Redundant collinear blocks:** In market data, `OPEN`, `HIGH`, `LOW`, and `CLOSE` exhibit pairwise correlations near $+1.00$ within the same hourly bar, and `VOLUME`, `QUOTE_ASSET_VOLUME`, `NUMBER_OF_TRADES`, `TAKER_BUY_BASE_ASSET_VOLUME`, and `TAKER_BUY_QUOTE_ASSET_VOLUME` form a second tightly correlated cluster.
2. **Weak raw-level correlation with normalized targets:** When predicting a stationary or normalized forward target (`LABEL`), raw price levels (`OPEN`, `CLOSE`) often display near-zero linear correlation with `LABEL`—even when `YEAR_AND_MONTH` correlates strongly with price levels due to multi-year market trends. This demonstrates why **raw tabular features alone are insufficient** for financial forecasting and must be transformed into stationary, microstructure-aware representations.

---

## 2. Quantitative Market Forecasting and Candlestick Data

### 2.1 Problem Formulation and Multi-Market Context

In quantitative forecasting competitions (such as the NestQuant framework), the objective is to predict future market behavior from historical raw market streams across **cryptocurrencies** (e.g., `1INCHUSDT`, `AAVEUSDT`, `ADAUSDT`), **equities**, and **foreign exchange**, optionally enriched with macroeconomic indicators such as **CPI**, **GDP**, and **central bank interest rates**.

Unlike benchmark datasets with clean synthetic labels, financial time series exhibit **low signal-to-noise ratios**, **non-stationarity** (distributional shifts across bull and bear cycles), and **strict temporal causality** (no future information may leak into past feature windows).

### 2.2 OHLCV Candlestick Anatomy

Market trades within a discrete interval $\Delta t$ (here, 1 hour) are aggregated into an **OHLCV candlestick**:

```text
        HIGH  ───────┬───────   Upper Shadow (Wick): HIGH - max(OPEN, CLOSE)
                     │
               ┌─────┴─────┐    Bullish (Green): CLOSE > OPEN
   CLOSE/OPEN ─┤           │    Bearish (Red):   CLOSE < OPEN
               │   BODY    │    Body Size:       |CLOSE - OPEN|
   OPEN/CLOSE ─┤           │
               └─────┬─────┘
                     │
        LOW   ───────┴───────   Lower Shadow (Wick): min(OPEN, CLOSE) - LOW
```

- **Bullish (Green) Candle (`CLOSE > OPEN`):** Buyers pushed the closing price above the opening price; the top of the body is `CLOSE` and the bottom is `OPEN`.
- **Bearish (Red) Candle (`CLOSE < OPEN`):** Sellers pushed the closing price below the opening price; the top of the body is `OPEN` and the bottom is `CLOSE`.
- **Upper & Lower Wicks (Shadows):** Measure intra-bar price rejection—how far buyers or sellers pushed price before counter-pressure forced it back by the close.
- **Volume & Taker Flow:** `VOLUME` records total base units traded, while `TAKER_BUY_BASE_ASSET_VOLUME` isolates trades initiated aggressively by buyers crossing the spread.

### 2.3 Hourly Submission Cadence

In live hourly forecasting workflows, models generate predictions on a continuous 24-hour cycle (one submission per hour, $0\text{h}, 1\text{h}, \dots, 23\text{h}$), mapping sliding historical windows $X_{t-L+1:t}$ to a forward horizon target $y_{t+h}$ (e.g., $1\text{h}$, $4\text{h}$, $11\text{h}$, $19\text{h}$, $22\text{h}$). Consistent alignment of timestamps (`OPEN_TIME`) without forward-looking leakage is therefore mandatory.

---

## 3. Correlation Analysis and Evaluation Framework

### 3.1 Pearson and Spearman Correlation

To measure whether predicted values $\hat{\mathbf{y}} = (\hat{y}_1, \dots, \hat{y}_n)$ move in lockstep with ground truth $\mathbf{y} = (y_1, \dots, y_n)$, **Pearson's correlation coefficient** $r \in [-1, 1]$ normalizes the sample covariance by the product of sample standard deviations:

$$r(\mathbf{y}, \hat{\mathbf{y}}) = \frac{\sum_{i=1}^n (y_i - \bar{y})(\hat{y}_i - \bar{\hat{y}})}{\sqrt{\sum_{i=1}^n (y_i - \bar{y})^2} \, \sqrt{\sum_{i=1}^n (\hat{y}_i - \bar{\hat{y}})^2}}$$

Notice the linear-algebraic interpretation: letting $\tilde{\mathbf{y}} = \mathbf{y} - \bar{y}\mathbf{1}$ and $\tilde{\hat{\mathbf{y}}} = \hat{\mathbf{y}} - \bar{\hat{y}}\mathbf{1}$ denote mean-centered vectors, Pearson correlation is the **cosine similarity** between centered vectors:

$$r(\mathbf{y}, \hat{\mathbf{y}}) = \frac{\langle \tilde{\mathbf{y}}, \tilde{\hat{\mathbf{y}}} \rangle}{\Vert\tilde{\mathbf{y}}\Vert_2 \, \Vert\tilde{\hat{\mathbf{y}}}\Vert_2} = \cos\theta$$

When monotonic ordering matters more than linear scale, **Spearman's rank correlation** $\rho$ applies the exact same formula to the rank-transformed vectors $\mathrm{rank}(\mathbf{y})$ and $\mathrm{rank}(\hat{\mathbf{y}})$.

### 3.2 Pointwise Regression Metrics

The reference pipeline (`utils/metrics.py`) complements correlation with three standard pointwise error metrics:

| Metric | Formula | Sensitivity |
| :--- | :--- | :--- |
| **MAE** | $\frac{1}{n}\sum_{i=1}^n \lvert y_i - \hat{y}_i \rvert$ | Uniform linear penalty; robust to isolated outliers |
| **MSE** | $\frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2$ | Quadratic penalty; heavily weights large forecast errors |
| **RMSE** | $\sqrt{\frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2}$ | Same units as $y$; interpretable standard error magnitude |

### 3.3 Three Pillars of Quantitative Evaluation

A quantitative forecast is evaluated across three complementary criteria:

1. **Correlation ($r$):** Does the continuous prediction track the true magnitude ordering of `LABEL` across timestamps?
2. **Directional Trend Accuracy (Up/Down Agreement):** Even if pointwise errors are small, does the forecast correctly classify market direction relative to a neutral threshold $\tau$ (e.g., $\tau = 0.5$ for normalized `[0, 1]` targets, or $\Delta y > 0$ for returns)?
   $$\text{DirAcc} = \frac{1}{n} \sum_{i=1}^n \mathbb{I}\bigl[\mathrm{sign}(\hat{y}_i - \tau) = \mathrm{sign}(y_i - \tau)\bigr]$$
3. **Ensemble Integration Value:** Does the model contribute uncorrelated or complementary signal when combined into an organizational meta-ensemble?

---

## 4. Market Microstructure and Supply-Demand Domain Knowledge

Understanding **why** prices move transforms raw OHLCV columns into informative engineered features.

### 4.1 Economic Supply, Demand, and Market Regimes

- **Effective Demand:** In economics, demand requires both consumer preference and the purchasing power to execute transactions.
- **Law of Demand:** Holding other factors fixed, higher prices reduce quantity demanded; lower prices attract buyers.
- **Law of Supply:** Higher prices incentivize sellers to offer greater supply; lower prices reduce willingness to sell.
- **Market Pressure:** Rising prices encounter increasing **selling pressure** (profit taking and new supply), whereas falling prices encounter **buying pressure** (value accumulation).

Large institutional participants ("whales" or smart money) operate across multi-phase liquidity cycles:

1. **Accumulation:** Absorbing fragmented retail supply within a bounded price range without triggering premature upward breakouts.
2. **Markup / Markdown:** Pushing price decisively higher or lower once resting liquidity is exhausted.
3. **Distribution:** Selling accumulated inventory into late retail buying demand near local peaks.

### 4.2 What Physically Moves Price: Market Orders vs. Limit Orders

Price does **not** move merely because traders have opinions—it moves through **execution urgency**:

- **Limit Orders** rest passively on the order book at specified price levels, providing liquidity without immediately altering the last traded price.
- **Market Orders** cross the bid-ask spread to execute immediately against resting limit orders, consuming liquidity and **directly moving the market price**.
- When buyers are aggressive, market-buy orders dominate (`TAKER_BUY_BASE_ASSET_VOLUME` rises relative to total `VOLUME`), driving prices upward. When sellers are aggressive, market-sell orders dominate, driving prices downward.

### 4.3 Detecting Institutional Footprint from OHLCV Bars

Three directly measurable candlestick signatures help surface large order flow:

| Signal | Formula | Microstructure Interpretation |
| :--- | :--- | :--- |
| **Candle Range** | $\text{Range}_t = \text{HIGH}_t - \text{LOW}_t$ | Total intra-hour price dispersion and volatility expansion |
| **Close Location Value (CLV)** | $\text{CLV}_t = \frac{2\,\text{CLOSE}_t - \text{HIGH}_t - \text{LOW}_t}{\text{HIGH}_t - \text{LOW}_t + \varepsilon} \in [-1, 1]$ | Where price settled relative to the bar's extremes ($+1$: closed at high; $-1$: closed at low) |
| **Taker Buy Ratio** | $\text{TBR}_t = \frac{\text{TAKER\_BUY\_BASE\_ASSET\_VOLUME}_t}{\text{VOLUME}_t + \varepsilon} \in [0, 1]$ | Fraction of volume initiated by aggressive market buyers vs. sellers |
| **Body-to-Range Ratio** | $\text{BTR}_t = \frac{\lvert \text{CLOSE}_t - \text{OPEN}_t \rvert}{\text{HIGH}_t - \text{LOW}_t + \varepsilon} \in [0, 1]$ | Directional conviction ($1$: pure trend bar; near $0$: doji / indecision or rejection wick) |
| **Relative Volume Spike** | $\text{RVol}_t = \frac{\text{VOLUME}_t}{\frac{1}{W}\sum_{k=1}^W \text{VOLUME}_{t-k} + \varepsilon}$ | Anomalous participation relative to the trailing $W$-hour baseline |

---

## 5. End-to-End Time-Series Forecasting Pipeline

The reference pipeline (`pipeline_nestquant/`) implements a structured, configuration-driven forecasting workflow separating **data ingestion**, **temporal feature construction**, **model training**, and **evaluation**.

### 5.1 Pipeline Architecture

```mermaid
flowchart LR
    A["YAML Configs (data.yaml, model.yaml)"] --> B["DatasetController: Load & Sort by SYMBOL, OPEN_TIME"]
    B --> C["Grid Alignment (FillDate) & Missing-Data Handling"]
    C --> D["Cyclical Sin/Cos Time Features"]
    D --> E["Sliding-Window Lag Tensor (N, L, F)"]
    E --> F["Chronological Split: 70% Train / 10% Val / 20% Test"]
    F --> G["Train-Only Min-Max Scaling"]
    G --> H["Model Abstraction: LinearRegression / XGBRegressor"]
    H --> I["Metrics & Plots: MAE, MSE, RMSE, Pearson r"]
```

### 5.2 Cyclical Temporal Encoding

Timestamps such as hour of day ($0\dots 23$), day of week ($0\dots 6$), and month of year ($1\dots 12$) are **periodic**. Encoding hour `23` and hour `0` as integers places them at maximum distance ($|23 - 0| = 23$) even though they are 1 hour apart. Projecting periodic indices onto the unit circle resolves this discontinuity:

$$x_{\sin} = \sin\!\left(\frac{2\pi \cdot t}{P}\right), \qquad x_{\cos} = \cos\!\left(\frac{2\pi \cdot t}{P}\right)$$

where $P$ is the cycle period ($P = 24$ for hours, $P = 7$ for weekdays, $P = 12$ for months). Every time step maps uniquely onto $(\cos\theta, \sin\theta)$ with smooth Euclidean distance across midnight, week, and year boundaries.

### 5.3 Sliding-Window Lag Construction and Chronological Splitting

Given a multivariate sequence of length $T$, a **lag window** of length $L$ (e.g., `lag=24` hours), forecast offset $o \ge 1$, and horizon $a = 1$, each training sample packs past observations $[t - L + 1, \dots, t]$ to predict $y_{t+o}$:

```python
import numpy as np


def create_sliding_windows(
    features: np.ndarray,
    targets: np.ndarray,
    lag: int = 24,
    offset: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct causal sliding-window tensors (N, lag, F) and scalar targets (N,)."""
    x_list, y_list = [], []
    for idx in range(len(features) - lag - offset + 1):
        x_list.append(features[idx : idx + lag])
        y_list.append(targets[idx + lag + offset - 1])
    return np.asarray(x_list, dtype=np.float64), np.asarray(y_list, dtype=np.float64)
```

Crucially, **random shuffling across time is forbidden** prior to splitting: contiguous blocks must be partitioned strictly in chronological order (e.g., first `70%` train, next `10%` validation, final `20%` test) per asset (`SYMBOL`) so no future price bar leaks into training statistics.

### 5.4 Train-Only Min-Max Normalization

In `DatasetController.SplittingData`, Min-Max normalization computes scaling bounds **strictly from the training partition**:

$$x_{\text{scaled}} = \frac{x - x_{\min}^{(\text{train})}}{x_{\max}^{(\text{train})} - x_{\min}^{(\text{train})}}, \qquad \hat{y}_{\text{orig}} = \hat{y}_{\text{scaled}} \cdot \big(x_{\max}^{(\text{train})} - x_{\min}^{(\text{train})}\big) + x_{\min}^{(\text{train})}$$

Computing $x_{\min}$ or $x_{\max}$ over the full dataset before splitting introduces **look-ahead leakage** by exposing test-period price extremes to the training pipeline.

### 5.5 Modular Model Abstraction

The `BaseModel` $\to$ `MachineLearningModel` hierarchy wraps heterogeneous estimators (`LinearRegression`, `XGBRegressor`) behind a uniform contract (`build`, `preprocessing`, `fit`, `predict`, `save`, `load`, `score`, `plot`), flattening 3D lag tensors `(N, L, F)` into `(N, L * F)` feature matrices for tabular estimators while logging reproducible wall-clock times, predictions, and diagnostics.

---

## Practice Exercises

1. **Gradient Orientation & Edge Sensitivity:** Using `01_multimodal_data_processing_and_eda.ipynb`, apply horizontal and vertical Sobel/finite-difference filters to a synthetic checkerboard and compare how $9$-bin vs. $18$-bin orientation histograms respond to a $45^\circ$ rotated edge.
2. **Log-Transform Normality Check:** Compute the sample skewness (`scipy.stats.skew`) of `VOLUME`, `QUOTE_ASSET_VOLUME`, and `NUMBER_OF_TRADES` in `ADAUSDT.csv` before and after `np.log1p`. Verify how skewness changes.
3. **Microstructure Signal Audit:** In `02_correlation_metrics_and_market_microstructure.ipynb`, test whether adding lagged taker-buy ratios ($\text{TBR}_{t-1}, \dots, \text{TBR}_{t-6}$) and close-location values ($\text{CLV}_t$) improves Pearson $r$ and Spearman $\rho$ with `LABEL` across all three assets (`1INCHUSDT`, `AAVEUSDT`, `ADAUSDT`).
4. **Lag Window Ablation:** In `03_time_series_windowing_and_baseline_modeling.ipynb`, vary `lag` across `{6, 12, 24, 48}` hours and evaluate `LinearRegression`, `Ridge`, and `HistGradientBoostingRegressor` on held-out test splits using `RMSE`, Pearson $r$, and directional accuracy.

---

## Summary & Key Takeaways

- **Representation precedes modeling:** Across vision (HOG/SIFT gradients), text (normalization and embeddings), and tabular finance (log transforms and microstructure ratios), raw inputs must be transformed to match task invariants.
- **High internal collinearity $\neq$ predictive signal:** Raw OHLCV bars are near-collinear with one another yet weakly linearly correlated with stationary forecast targets.
- **Evaluate beyond MSE:** Quantitative forecasting requires pairing pointwise error (`MAE`, `RMSE`) with **Pearson/Spearman correlation** and **directional accuracy**.
- **Strict temporal hygiene:** Always sort chronologically, encode periodic time with $(\sin, \cos)$ pairs, construct causal lag windows, split strictly by time, and fit scalers exclusively on the training partition.

---

## References

- Dalal, N., & Triggs, B. (2005). *Histograms of Oriented Gradients for Human Detection*. CVPR.
- Lowe, D. G. (2004). *Distinctive Image Features from Scale-Invariant Keypoints (SIFT)*. International Journal of Computer Vision.
- Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts.
- Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press.
- scikit-learn documentation — Time-series cross-validation and preprocessing: <https://scikit-learn.org/stable/>
- Polars documentation — Time-series resampling and expressions: <https://docs.pola.rs/>
