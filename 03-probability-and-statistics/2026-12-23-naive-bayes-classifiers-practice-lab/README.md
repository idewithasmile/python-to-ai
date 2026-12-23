# Naive Bayes Classifiers Practice Lab

[Back to Module 03](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-23 · **Module:** 03 — Probability & Mathematical Statistics for Data Science  
**Format:** Comprehensive review and hands-on practice lab covering contingency-table conditional probability, Bayes' theorem derivation, Multinomial Naive Bayes (spam filter & zero-frequency smoothing), Gaussian Naive Bayes (probability vs. likelihood), and fully worked solutions for **Play Tennis**, **Traffic (4-class)**, and **Iris 1D** exercises, paired with an executable verification notebook.

---

## Overview

Theory becomes intuition only when worked through end-to-end on concrete tables and edge cases. This practice lab consolidates Week 1 of Module 03 by revisiting **conditional probability**, **Bayes' theorem**, **Multinomial NB**, and **Gaussian NB** from first principles, then solving three benchmark exercises step by step:

1. **Exercise 1 — Play Tennis (Binary Categorical NB):** Estimate priors and attribute likelihood tables from 10 labeled days and classify `D11 = (Sunny, Cool, High, Strong)`.
2. **Exercise 2 — Traffic Punctuality (4-Class Categorical NB):** Classify transit status across `On Time`, `Late`, `Very Late`, and `Cancelled`, highlighting the **zero-probability trap** when rare classes have `0` observed counts.
3. **Exercise 3 — Iris Petal Length (1D Gaussian NB):** Compare density-based likelihoods $f(x \mid \mu_c, \sigma_c^2)$ against discrete probabilities and classify unseen continuous inputs.

---

## Learning outcomes

By the end of this lab, you should be able to:

- Read **joint**, **marginal**, and **conditional** probabilities directly from a 2D contingency table and derive **Bayes' theorem** without memorizing formulas.
- Explain the distinction between **probability** (area under a continuous PDF over an interval) and **likelihood** (height of the PDF/PMF at an observed data point given parameters).
- Solve binary and multiclass categorical Naive Bayes problems by hand and in Python, including **Play Tennis** and the 4-class **Traffic** table.
- Diagnose why unseen feature–class combinations produce zero posteriors in unsmoothed NB and resolve them using **Laplace smoothing ($\alpha = 1$)** and **log-space computation**.
- Implement reusable from-scratch **Categorical NB** and **Gaussian NB** classes in NumPy and cross-check every posterior against `scikit-learn`.

---

## Session Map

```mermaid
flowchart LR
    R1["1. Contingency Table &\nBayes' Derivation"] --> R2["2. Probability vs.\nLikelihood (Gaussian)"]
    R2 --> E1["3. Exercise 1:\nPlay Tennis (2-Class)"]
    E1 --> E2["4. Exercise 2:\nTraffic (4-Class + Smoothing)"]
    E2 --> E3["5. Exercise 3:\nIris 1D Gaussian NB"]
```

| Notebook | Focus | Key Implementations |
| :--- | :--- | :--- |
| [01 · Naive Bayes Practice Lab](notebooks/01_naive_bayes_practice_lab.ipynb) | Worked solutions & verification | Contingency table review, Multinomial spam filter (`"Hi Friend"`), Play Tennis (D11), Traffic 4-class (zero-count vs. Laplace smoothing), Iris 1D Gaussian NB, and reusable NumPy NB classes |

---

## 1. Review: Conditional Probability & Bayes' Theorem via Contingency Tables

Consider 20 students surveyed on whether they love **AI** and/or **Math**:

| | Love AI | Do Not Love AI | Row Total |
| :--- | :---: | :---: | :---: |
| **Love Math** | $2$ ($2/20$) | $5$ ($5/20$) | $7$ ($7/20$) |
| **Do Not Love Math** | $4$ ($4/20$) | $9$ ($9/20$) | $13$ ($13/20$) |
| **Column Total** | $6$ ($6/20$) | $14$ ($14/20$) | **$20$** |

- **Joint probability:** $P(\text{AI} \cap \text{Math}) = 2/20 = 0.10$.
- **Conditional (given AI):** $P(\text{Math} \mid \text{AI}) = \dfrac{2/20}{6/20} = \dfrac{2}{6} \approx 0.333$.
- **Conditional (given Math):** $P(\text{AI} \mid \text{Math}) = \dfrac{2/20}{7/20} = \dfrac{2}{7} \approx 0.286$.

Equating the two expressions for the joint event $P(A \cap B) = P(A \mid B)P(B) = P(B \mid A)P(A)$ immediately yields **Bayes' theorem**:

$$
P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}.
$$

---

## 2. Review: Probability vs. Likelihood & Multinomial Spam Filter

- **Probability** measures chance over a *range* of outcomes given fixed distribution parameters, e.g., $P(0 < X < 0.5 \mid \mu=0, \sigma=1) = \int_0^{0.5} f(x)\,dx$.
- **Likelihood** evaluates the density (or PMF) at a *fixed observed value* $x$ as a function of candidate parameters: $\mathcal{L}(\mu, \sigma \mid x = 0.5) = f(0.5 \mid \mu, \sigma)$.

### Spam Filter Word-Count Example

Given class priors $P(\text{Normal}) = 8/12 \approx 0.67$, $P(\text{Spam}) = 4/12 \approx 0.33$, and total token counts `17` (Normal) vs. `7` (Spam):

| Word | Normal Count ($P(w \mid \text{Normal})$) | Spam Count ($P(w \mid \text{Spam})$) |
| :--- | :---: | :---: |
| `Hi` | $8$ ($8/17 \approx 0.471$) | $2$ ($2/7 \approx 0.286$) |
| `Friend` / `Guy` | $5$ ($5/17 \approx 0.294$) | $1$ ($1/7 \approx 0.143$) |
| `Dinner` | $3$ ($3/17 \approx 0.176$) | $0$ ($0/7 = 0.000$) |
| `Money` | $1$ ($1/17 \approx 0.059$) | $4$ ($4/7 \approx 0.571$) |

For a message `"Hi Friend"` (unnormalized MAP scores):
- $\text{Score}(\text{Normal}) = 0.67 \times 0.471 \times 0.294 \approx \mathbf{0.0928}$.
- $\text{Score}(\text{Spam}) = 0.33 \times 0.286 \times 0.143 \approx 0.0135$.

Because $\text{Score}(\text{Normal}) > \text{Score}(\text{Spam})$, `"Hi Friend"` is classified as **Normal** (normalized posterior $\approx 87.3\%$). Note how `"Dinner"` has zero count in Spam—without **Laplace smoothing** ($\alpha = 1$), any spam email containing `"Dinner"` would be forced to probability $0$!

---

## 3. Worked Exercise 1: Play Tennis (Binary Categorical NB)

Training dataset ($N = 10$ days: `6 Yes`, `4 No`):

| Day | Outlook | Temperature | Humidity | Wind | PlayTennis |
| :---: | :---: | :---: | :---: | :---: | :---: |
| D1 | Sunny | Hot | High | Weak | No |
| D2 | Sunny | Hot | High | Strong | No |
| D3 | Overcast | Hot | High | Weak | Yes |
| D4 | Rain | Mild | High | Weak | Yes |
| D5 | Rain | Cool | Normal | Weak | Yes |
| D6 | Rain | Cool | Normal | Strong | No |
| D7 | Overcast | Cool | Normal | Strong | Yes |
| D8 | Overcast | Mild | High | Weak | No |
| D9 | Sunny | Cool | Normal | Weak | Yes |
| D10 | Rain | Mild | Normal | Weak | Yes |

**Likelihood table:**

| Attribute | Value | $P(x_j \mid \text{Yes})$ | $P(x_j \mid \text{No})$ |
| :--- | :--- | :---: | :---: |
| **Prior** | — | $6/10$ | $4/10$ |
| **Outlook** | Sunny / Overcast / Rain | $1/6,\; 2/6,\; 3/6$ | $2/4,\; 1/4,\; 1/4$ |
| **Temperature** | Hot / Mild / Cool | $1/6,\; 2/6,\; 3/6$ | $2/4,\; 1/4,\; 1/4$ |
| **Humidity** | High / Normal | $2/6,\; 4/6$ | $3/4,\; 1/4$ |
| **Wind** | Weak / Strong | $5/6,\; 1/6$ | $2/4,\; 2/4$ |

**Test query `D11 = (Sunny, Cool, High, Strong)`:**
- $P(\text{Yes}) \prod P(x_j \mid \text{Yes}) = \frac{6}{10} \cdot \frac{1}{6} \cdot \frac{3}{6} \cdot \frac{2}{6} \cdot \frac{1}{6} = \frac{1}{360} \approx 0.00278$.
- $P(\text{No}) \prod P(x_j \mid \text{No}) = \frac{4}{10} \cdot \frac{2}{4} \cdot \frac{1}{4} \cdot \frac{3}{4} \cdot \frac{2}{4} = \frac{3}{160} = 0.01875$.

Normalized posteriors: $P(\text{No} \mid \text{D11}) \approx \mathbf{87.1\%}$, $P(\text{Yes} \mid \text{D11}) \approx 12.9\%$ $\Rightarrow$ **Predict `No`**.

---

## 4. Worked Exercise 2: Traffic Status (4-Class Categorical NB)

With $N = 20$ trips across four classes (`On Time`: $14$, `Late`: $2$, `Very Late`: $3$, `Cancelled`: $1$) and four attributes (`Day`, `Season`, `Fog`, `Rain`), rare classes contain many **zero counts** (e.g., `P(Summer | Late) = 0/2`, `P(Weekday | Cancelled) = 0/1`).

- **Unsmoothed NB** collapses any class containing even one zero-count attribute to $0.0$.
- **Laplace smoothing ($\alpha = 1$)** replaces each count $c$ with $c + 1$ and each denominator $N_c$ with $N_c + K_j$ (where $K_j$ is the number of categories for feature $j$), keeping every class posterior strictly positive and well-defined.

---

## 5. Worked Exercise 3: Iris 1D Gaussian NB

Given 12 flower petal lengths (`Class 0`: `[1.4, 1.0, 1.3, 1.9, 2.0, 1.8]`; `Class 1`: `[3.0, 3.8, 4.1, 3.9, 4.2, 3.4]`), compute class means and variances, evaluate the Gaussian PDF at any test length $x^*$, multiply by class priors ($0.5, 0.5$), and normalize. Both the manual NumPy implementation and `sklearn.naive_bayes.GaussianNB` are verified side by side in the companion notebook.

---

## 6. Summary & References

- **Naive Bayes shines on small data:** Fast closed-form counting (categorical/multinomial) or mean/variance estimation (Gaussian) with zero gradient descent tuning.
- **Always guard against zeros & underflow:** Use Laplace smoothing ($\alpha > 0$) for discrete counts and sum log-probabilities for long feature vectors.
- **References:**
  - Mitchell, T. M. *Machine Learning*, Chapter 6 (Bayesian Learning — Play Tennis benchmark).
  - scikit-learn Naive Bayes Guide: <https://scikit-learn.org/stable/modules/naive_bayes.html>
