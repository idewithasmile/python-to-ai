# Basic Probability, Histogram and Image Enhancement

[Back to Module 03](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-20 · **Module:** 03 — Probability & Mathematical Statistics for Data Science  
**Format:** Textbook-grade study guide deepening event algebra, classical and geometric probability, conditional probability, independence, the Law of Total Probability, Bayes' theorem (spam filtering and single-feature classification), the Central Limit Theorem (CLT), and histogram equalization for image enhancement via PMF/CDF, paired with two executable notebooks.

---

## Overview

Probability turns vague intuition about chance into exact set-theoretic and algebraic rules. Once you can quantify event intersections, unions, complements, and conditional updates, those exact same mechanisms power practical data science and computer vision tools:

1. **Event Algebra & Probability Laws:** Certain/impossible/random events, mutually exclusive events, inclusion–exclusion, multiplication rule, and independence tests.
2. **Bayesian Inference & Classification:** Computing marginal evidence via Total Probability, detecting spam from keyword likelihoods, and classifying a student's `Pass`/`Fail` outcome from a single binary feature (`Study`).
3. **Central Limit Theorem (CLT):** Observing how sample means of non-normal distributions (image pixel intensities and random 2D distances) converge toward a Gaussian bell curve as sample size grows.
4. **Histograms & Image Enhancement:** Interpreting normalized grayscale histograms as discrete **PMFs**, integrating them into **CDFs**, and applying **histogram equalization** to stretch low-contrast images across the full $[0, 255]$ intensity range.

---

## Learning outcomes

By the end of this session, you should be able to:

- Perform set operations on events (intersection $A \cap B$, union $A \cup B$, complement $A^c$, mutual exclusivity) and apply the additive and complement rules.
- Evaluate classical and geometric probabilities (playing cards, continuous intervals, concentric dartboards) and verify independence using $P(A \cap B) = P(A)P(B)$.
- Apply the **Law of Total Probability** and **Bayes' theorem** (identifying **prior**, **likelihood**, **marginalization**, and **posterior**) to multi-source manufacturing, urn/marble, spam detection, and simple Bayesian classification problems.
- Demonstrate the **Central Limit Theorem** empirically by sampling means from arbitrary pixel and geometric distributions.
- Compute discrete **PMF** and **CDF** transforms to perform **histogram equalization** for image contrast enhancement in NumPy.

---

## Session Map

```mermaid
flowchart LR
    A["Event Algebra\n(Union, Intersection, Complement)"] --> B["Addition, Multiplication\n& Independence Rules"]
    B --> C["Total Probability &\nBayes' Theorem (MAP)"]
    C --> D["Central Limit Theorem\n(Sample Mean -> Normal)"]
    D --> E["PMF / CDF Histogram\nEqualization"]
```

| Notebook | Focus | Key Implementations |
| :--- | :--- | :--- |
| [01 · Central Limit Theorem Simulation](notebooks/01_central_limit_theorem.ipynb) | CLT & sampling distributions | Sample-mean histograms using `sns.histplot` for (a) synthetic grayscale image pixels and (b) Euclidean distances from the origin in a $500 \times 500$ square |
| [02 · Bayes' Theorem & Histogram Equalization](notebooks/02_bayes_theorem_and_histogram_equalization.ipynb) | Analytical Bayes & image enhancement | Exact + simulated checks for defective-widget, 3-bag marble, spam `'offer'`, and `Pass/Fail` examples, plus from-scratch NumPy PMF/CDF histogram equalization |

---

## 1. Event Algebra & Probability Rules

### 1.1 Types of Events and Set Operations

- **Certain event ($\Omega$):** Always occurs on every trial (e.g., rolling a die and getting $1 \le x \le 6$).
- **Impossible event ($\emptyset$):** Never occurs (e.g., rolling a `7` on a standard six-sided die).
- **Random event ($A$):** May or may not occur (e.g., rolling an even number).

| Operation | Notation | Meaning | Die Example ($A=\{2,4,6\}, B=\{3,6\}$) |
| :--- | :---: | :--- | :--- |
| **Intersection** | $A \cap B$ | Both $A$ and $B$ occur | $\{6\}$ |
| **Union** | $A \cup B$ | At least one of $A, B$ occurs | $\{2, 3, 4, 6\}$ |
| **Complement** | $A^c$ or $A'$ | $A$ does not occur | $\{1, 3, 5\}$ |
| **Mutually exclusive** | $A \cap B = \emptyset$ | Cannot occur simultaneously | Even $\{2,4,6\}$ vs. odd $\{1,3,5\}$ |

### 1.2 Classical, Geometric, and Additive Rules

- **Classical:** $P(A) = n(A) / n(\Omega)$ (e.g., drawing a King from a 52-card deck: $4/52 = 1/13$; drawing a black card: $26/52 = 1/2$).
- **Geometric:** $P(A) = \mu(A) / \mu(\Omega)$ (e.g., uniform $X \in [0, 3]$ with $0 < X < 0.5$: $0.5/3 = 1/6$; dart landing in inner half-radius circle: $\frac{\pi (r/2)^2}{\pi r^2} = \frac{1}{4}$).
- **Complement rule:** $P(A^c) = 1 - P(A)$ (e.g., die roll different from 1 and 6: $1 - 2/6 = 2/3$).
- **Additive rule (general):** $P(A \cup B) = P(A) + P(B) - P(A \cap B)$ (e.g., visiting City A $0.6$, City B $0.5$, both $0.3$ $\Rightarrow P(A \cup B) = 0.6 + 0.5 - 0.3 = 0.8$). If mutually exclusive, $P(A \cup B) = P(A) + P(B)$.

### 1.3 Conditional Probability, Multiplication Rule & Independence

$$
P(A \mid B) = \frac{P(A \cap B)}{P(B)}, \qquad P(A \cap B) = P(A)\,P(B \mid A) = P(B)\,P(A \mid B).
$$

- **Sampling without replacement (factory QC):** Out of 100 units with 5 defective, probability all 3 drawn units are non-defective:
  $$P(A_1 A_2 A_3) = \frac{95}{100} \cdot \frac{94}{99} \cdot \frac{93}{98} \approx 0.8560.$$
- **Independence test:** Events $A$ and $B$ are independent iff $P(A \cap B) = P(A)P(B)$. On a fair die, $A = \{3\}$ ($P=1/6$) and $B = \{1,3,5\}$ ($P=1/2$) have $P(A \cap B) = 1/6 \ne (1/6)(1/2) = 1/12$, so they are **dependent**.

---

## 2. Law of Total Probability & Bayes' Theorem

### 2.1 Total Probability Worked Examples

For a complete partition $\{A_1, \dots, A_n\}$ of $\Omega$:

$$
P(H) = \sum_{i=1}^{n} P(A_i)\,P(H \mid A_i).
$$

1. **Two widget suppliers:** Company M supplies $80\%$ ($1\%$ defective); Company N supplies $20\%$ ($3\%$ defective). Overall defect probability:
   $$P(\text{defective}) = 0.8 \times 0.01 + 0.2 \times 0.03 = 0.014.$$
2. **Three marble bags:** Equal probability $1/3$ of choosing Bag 1 ($75\%$ red), Bag 2 ($60\%$ red), or Bag 3 ($45\%$ red):
   $$P(\text{red}) = \frac{1}{3}(0.75 + 0.60 + 0.45) = 0.60.$$

### 2.2 Bayes' Theorem Terminology

$$
\underbrace{P(C_i \mid X)}_{\text{Posterior}} = \frac{\overbrace{P(X \mid C_i)}^{\text{Likelihood}} \cdot \overbrace{P(C_i)}^{\text{Prior}}}{\underbrace{P(X)}_{\text{Marginalization (Evidence)}}}, \qquad
P(X) = \sum_{j=1}^{n} P(C_j)\,P(X \mid C_j).
$$

**Worked example (spam detection):** Suppose $P(\text{Spam}) = 0.30$, $P(\text{Not Spam}) = 0.70$, $P(\text{``offer''} \mid \text{Spam}) = 0.80$, and $P(\text{``offer''} \mid \text{Not Spam}) = 0.10$. Then:

$$
P(\text{``offer''}) = 0.30(0.80) + 0.70(0.10) = 0.31, \qquad
P(\text{Spam} \mid \text{``offer''}) = \frac{0.80 \times 0.30}{0.31} \approx 0.7742.
$$

**Worked example (single-feature Bayes classifier):** Given balanced priors $P(\text{pass}) = P(\text{fail}) = 1/2$, $P(\text{study=yes} \mid \text{pass}) = 2/3$, and $P(\text{study=yes} \mid \text{fail}) = 1/3$:

$$
P(\text{study=yes}) = \frac{2}{3}\cdot\frac{1}{2} + \frac{1}{3}\cdot\frac{1}{2} = \frac{1}{2},
$$

yielding posteriors $P(\text{pass} \mid \text{study=yes}) = 2/3$ and $P(\text{fail} \mid \text{study=yes}) = 1/3$.

---

## 3. Central Limit Theorem (CLT) & Histogram Equalization

### 3.1 Central Limit Theorem

When independent, identically distributed random variables with finite mean $\mu$ and variance $\sigma^2$ are averaged across repeated samples of size $n$, the distribution of the sample mean $\bar{X}_n = \frac{1}{n}\sum_{i=1}^n X_i$ approaches a normal distribution $\mathcal{N}(\mu, \sigma^2 / n)$—**even when the original distribution is skewed, multimodal, or uniform** (such as grayscale pixel intensities or distances in a square).

### 3.2 Histogram Equalization via PMF and CDF

A grayscale image $I$ of size $H \times W$ with 8-bit intensities $r \in \{0, 1, \dots, 255\}$ defines an empirical **Probability Mass Function (PMF)** and **Cumulative Distribution Function (CDF)**:

$$
p(r_k) = \frac{n_k}{H \cdot W}, \qquad
\mathrm{CDF}(r_k) = \sum_{j=0}^{k} p(r_j).
$$

**Histogram equalization** maps each pixel intensity $r_k$ to an enhanced intensity $s_k$ that spreads crowded values across the full dynamic range:

$$
s_k = \mathrm{round}\bigl(255 \cdot \mathrm{CDF}(r_k)\bigr).
$$

Images whose intensities cluster tightly in a narrow dark or bright band become noticeably sharper and better contrasted after this monotonic CDF transformation.

---

## 4. Summary & References

- **Set algebra underpins probability:** Addition, complement, multiplication, and independence rules eliminate double counting and handle chained events cleanly.
- **Bayesian inference inverts likelihoods:** Combine priors with likelihoods and normalize by total probability to obtain calibrated posteriors.
- **Distributions power vision:** CLT explains Gaussian emergence of sample means, while empirical PMF/CDF transforms directly enhance image contrast.
- **References:**
  - Blitzstein, J. K. & Hwang, J. *Introduction to Probability*. CRC Press.
  - Gonzalez, R. C. & Woods, R. E. *Digital Image Processing*, Chapter 3 (Histogram Processing).
  - Ross, S. *A First Course in Probability*. Pearson.
