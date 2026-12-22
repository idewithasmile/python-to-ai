# Naive Bayes Classifier (Classification)

[Back to Module 03](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-22 · **Module:** 03 — Probability & Mathematical Statistics for Data Science  
**Format:** Textbook-grade study guide covering the Naive Bayes family—**Bernoulli**, **Categorical/Multinomial**, and **Gaussian** Naive Bayes (1D, 2D binary, and 2D 3-class)—paired with five clean, executable notebooks and four Iris subset CSV datasets.

---

## Overview

**Naive Bayes** is a family of simple, fast, generative probabilistic classifiers built directly on **Bayes' theorem** and the **conditional independence assumption**: given the class label $c$, all input features $x_1, x_2, \dots, x_d$ are assumed mutually independent. Despite this simplifying assumption rarely holding strictly in practice, Naive Bayes delivers remarkably competitive baselines for text classification, spam filtering, and low-data tabular benchmarks.

This session moves step by step across three likelihood models:

1. **Bernoulli Naive Bayes (Binary Features):** Modeling `0`/`1` indicators (e.g., *Confident*, *Studied*, *Sick* predicting *Pass*/*Fail*).
2. **Categorical / Multinomial Naive Bayes (Discrete Features & Counts):** Classifying categorical weather states (`Sunny`, `Overcast`, `Rainy`) and discrete token counts.
3. **Gaussian Naive Bayes (Continuous Features):** Modeling continuous measurements with class-conditional normal densities $\mathcal{N}(\mu_{cj}, \sigma_{cj}^2)$, verified both manually in NumPy and against `scikit-learn`'s `GaussianNB` on 1D binary, 2D binary, and 2D 3-class Iris subsets.

---

## Learning outcomes

By the end of this session, you should be able to:

- Derive the **Naive Bayes MAP rule** $\hat{c} = \arg\max_c P(c)\prod_{j=1}^d P(x_j \mid c)$ and explain the role of the conditional independence assumption.
- Compute posterior class probabilities by hand and in Python using **Bernoulli**, **Categorical/Multinomial**, and **Gaussian** likelihoods.
- Apply **z-score standardization** $z = (x - \mu) / \sigma$ and evaluate the 1D Gaussian PDF accurately using standard deviation $\sigma$ (not variance $\sigma^2$).
- Compare manual NumPy posterior calculations directly against `scikit-learn`'s `BernoulliNB`, `CategoricalNB`, and `GaussianNB` (`class_prior_`, `theta_`, `var_`, `predict_proba`).
- Describe how the **Gaussian kernel** and **bilateral filter** apply the normal density to edge-preserving image smoothing.

---

## Session Map

```mermaid
flowchart TD
    B["Bayes' Theorem\nP(c|x) proportional to P(c) * prod P(x_j|c)"] --> BN["Bernoulli NB\n(Binary x_j in {0, 1})"]
    B --> MN["Categorical / Multinomial NB\n(Discrete categories / counts)"]
    B --> GN["Gaussian NB\n(Continuous x_j ~ N(mu_cj, sigma_cj^2))"]
    GN --> G1["1D Binary Iris\n(Petal Length)"]
    GN --> G2["2D 3-Class Iris\n(Sepal Length & Width)"]
```

| Artifact | Focus | Key Implementations |
| :--- | :--- | :--- |
| [01 · Gaussian Distribution](notebooks/01_gaussian_distribution.ipynb) | Continuous PDF & standardization | Manual Gaussian PDF vs. `scipy.stats.norm.pdf`, z-score standardization (using $\sigma$), overlapping class density plots |
| [02 · Bernoulli Naive Bayes](notebooks/02_bernoulli_naive_bayes.ipynb) | Binary features | `BernoulliNB` vs. exact manual calculation on 3-feature binary data |
| [03 · Categorical / Multinomial NB (1D)](notebooks/03_multinomial_naive_bayes_1d.ipynb) | Discrete weather feature | `CategoricalNB` inspecting `category_count_`, `class_log_prior_`, `feature_log_prob_`, and manual posterior check |
| [04 · Gaussian Naive Bayes (1D)](notebooks/04_gaussian_naive_bayes_1d.ipynb) | Continuous 1D binary | `GaussianNB` vs. manual NumPy likelihoods on `../data/iris_1d.csv` (`Petal_Length = 3.0`) |
| [05 · Gaussian Naive Bayes (2D, 3-Class)](notebooks/05_gaussian_naive_bayes_2d_3c.ipynb) | Continuous 2D multiclass | `GaussianNB` vs. manual NumPy posteriors on `../data/iris_2d_3c.csv` (`[5.2, 2.4]`) |
| [Dataset Schema Card](data/README.md) | Data documentation | Schemas for `iris_1d.csv`, `iris_2d.csv`, `iris_2d_3c.csv`, and `iris_sepal.csv` |

---

## 1. Bernoulli Naive Bayes (Binary Features)

A **Bernoulli random variable** $X \in \{0, 1\}$ has PMF:

$$
P(X = x) = \begin{cases} p & \text{if } x = 1, \\ 1 - p & \text{if } x = 0. \end{cases}
$$

### Worked Example: Three Binary Features

Predicting exam outcome $R \in \{\text{Pass}, \text{Fail}\}$ from three independent binary features: `Confident`, `Studied`, and `Sick`. Suppose $P(\text{Pass}) = P(\text{Fail}) = 0.5$:

| Feature (`= Yes`) | $P(x_j = 1 \mid \text{Pass})$ | $P(x_j = 1 \mid \text{Fail})$ |
| :--- | :---: | :---: |
| `Confident` | $2/3$ | $1/3$ |
| `Studied` | $2/3$ | $1/3$ |
| `Sick` | $1/3$ | $2/3$ |

For a student with `(Confident=Yes, Studied=Yes, Sick=Yes)`:

$$
P(\mathbf{x} \mid \text{Pass}) = \frac{2}{3} \cdot \frac{2}{3} \cdot \frac{1}{3} = \frac{4}{27}, \qquad
P(\mathbf{x} \mid \text{Fail}) = \frac{1}{3} \cdot \frac{1}{3} \cdot \frac{2}{3} = \frac{2}{27}.
$$

Marginal evidence $P(\mathbf{x}) = \frac{4}{27}(0.5) + \frac{2}{27}(0.5) = \frac{3}{27}$, yielding posteriors:

$$
P(\text{Pass} \mid \mathbf{x}) = \frac{(4/27)(1/2)}{3/27} = \frac{2}{3}, \qquad
P(\text{Fail} \mid \mathbf{x}) = \frac{(2/27)(1/2)}{3/27} = \frac{1}{3}.
$$

---

## 2. Categorical & Multinomial Naive Bayes

When features take discrete values from $\{0, 1, \dots, K-1\}$ (e.g., `Sunny=0`, `Overcast=1`, `Rainy=2`), **Categorical NB** estimates class-conditional probabilities with optional Laplace smoothing ($\alpha = 1$):

$$
P(x_j = v \mid c) = \frac{N_{cjv} + \alpha}{N_c + \alpha K}.
$$

For **count vectors** (e.g., word occurrences in a document), **Multinomial NB** models the likelihood of observing token counts across vocabulary size $V$ using $P(w \mid c) = \frac{\text{count}(w, c) + \alpha}{\sum_{w'} \text{count}(w', c) + \alpha V}$.

---

## 3. Gaussian Distribution & Gaussian Naive Bayes

### 3.1 The 1D Gaussian PDF

For a continuous random variable $X \sim \mathcal{N}(\mu, \sigma^2)$ with mean $\mu$ and variance $\sigma^2$ (standard deviation $\sigma = \sqrt{\sigma^2}$):

$$
f(x \mid \mu, \sigma^2) = \frac{1}{\sigma\sqrt{2\pi}}\exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right), \qquad -\infty < x < \infty.
$$

For the **standard normal** $\mathcal{N}(0, 1)$, transforming any value via the **z-score** $z = (x - \mu)/\sigma$ centers the mean at $0$ and rescales spread to unit standard deviation.

> [!TIP]
> **Image smoothing application:** Sampling the 2D Gaussian PDF across an $n \times n$ neighborhood produces **Gaussian blur weights**. A **bilateral filter** multiplies that spatial Gaussian kernel by a second Gaussian over *intensity/color differences*, smoothing flat regions while preserving sharp object edges.

### 3.2 Worked Example: 1D Gaussian NB (`iris_1d.csv`)

With class parameters estimated from petal lengths ($\mu_0 = 1.52, \sigma_0^2 = 0.1416$; $\mu_1 = 3.88, \sigma_1^2 = 0.0776$) and equal priors $P(C=0) = P(C=1) = 0.5$, evaluating a new flower with `Petal_Length = 3.0`:

$$
f(3.0 \mid 0) \approx 0.0004638, \qquad f(3.0 \mid 1) \approx 0.0097495,
$$

giving $P(C = 0 \mid 3.0) \approx 0.0455$ and $P(C = 1 \mid 3.0) \approx \mathbf{0.9545}$ (predicted class: `1`).

### 3.3 Worked Example: 2D 3-Class Gaussian NB (`iris_2d_3c.csv`)

For two continuous features `(Sepal_Length, Sepal_Width)` across three classes ($c \in \{0, 1, 2\}$), Naive Bayes multiplies the per-feature univariate Gaussian densities:

$$
P(x_1, x_2 \mid c) = f(x_1 \mid \mu_{c,1}, \sigma_{c,1}^2) \cdot f(x_2 \mid \mu_{c,2}, \sigma_{c,2}^2).
$$

At query point `(5.2, 2.4)` with balanced class priors ($1/3$ each), the normalized posteriors concentrate on **Class 2** ($\approx 0.766$ vs. $0.192$ for Class 1 and $0.042$ for Class 0).

---

## 4. Choosing the Right Naive Bayes Variant

| Variant | Feature Type | `scikit-learn` Class | Typical Use Case |
| :--- | :--- | :--- | :--- |
| **Bernoulli NB** | Binary (`0`/`1`) | `BernoulliNB` | Short-text presence/absence, binary flags |
| **Categorical NB** | Discrete nominal codes | `CategoricalNB` | Tabular categorical survey/weather features |
| **Multinomial NB** | Non-negative counts | `MultinomialNB` | Bag-of-Words / TF-IDF document classification |
| **Gaussian NB** | Continuous real values | `GaussianNB` | Sensor metrics, physical measurements (Iris) |

---

## 5. Summary & References

- **One rule, many likelihoods:** Naive Bayes always maximizes $P(c)\prod_j P(x_j \mid c)$; only the choice of feature likelihood changes across Bernoulli, Categorical/Multinomial, and Gaussian variants.
- **Verify numerically:** Checking `scikit-learn` attributes (`class_prior_`, `theta_`, `var_`) against manual NumPy formulas prevents subtle bugs (such as dividing by variance instead of standard deviation during z-scoring).
- **References:**
  - scikit-learn Naive Bayes Documentation: <https://scikit-learn.org/stable/modules/naive_bayes.html>
  - Murphy, K. P. *Probabilistic Machine Learning: An Introduction*. MIT Press.
  - Bishop, C. M. *Pattern Recognition and Machine Learning*, Chapter 4.
