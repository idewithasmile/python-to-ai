# Probability

[Back to Module 03](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-19 · **Module:** 03 — Probability & Mathematical Statistics for Data Science  
**Format:** Textbook-grade study guide introducing probability theory (classical, frequentist, and geometric interpretations), Kolmogorov-style axioms, conditional probability, the Law of Total Probability, Bayes' theorem, random variables, and an introductory Naive Bayes classifier, paired with an executable Monte Carlo & Bayes notebook.

---

## Overview

Real-world AI systems constantly operate under uncertainty—noisy sensors, incomplete records, ambiguous text, and stochastic outcomes. **Probability theory** provides the formal calculus for quantifying uncertainty, updating beliefs as new evidence arrives, and building probabilistic classifiers directly from data.

This opening session of Module 03 builds the foundation in three parts:

1. **Interpretations & Axioms of Probability:** Random experiments, sample spaces $\Omega$, events, classical vs. empirical vs. geometric probability, and the five core probability rules.
2. **Conditional Reasoning & Bayes' Theorem:** Conditional probability $P(A \mid B)$, the multiplication rule, the Law of Total Probability, and inverting conditional beliefs via Bayes' theorem.
3. **Random Variables & Naive Bayes Classification:** Discrete vs. continuous random variables and turning Bayes' theorem into a working text classifier under conditional independence.

---

## Learning outcomes

By the end of this session, you should be able to:

- Define **random experiment**, **trial**, **outcome**, **event**, and **sample space ($\Omega$)**, and compute probabilities under the **classical**, **frequentist**, and **geometric** interpretations.
- Apply the fundamental probability axioms ($0 \le P(A) \le 1$, normalization, countable additivity, inclusion–exclusion, and complements).
- Compute **conditional probabilities** $P(A \mid B)$ and chain joint probabilities using the **multiplication rule** (including sampling without replacement).
- Solve multi-stage uncertainty problems using the **Law of Total Probability** and **Bayes' theorem** (worked factory-defect and marksman examples).
- Formulate the **Naive Bayes classifier** MAP decision rule $\hat{c} = \arg\max_c P(c) \prod_i P(x_i \mid c)$ and distinguish discrete from continuous random variables.

---

## Session Map

```mermaid
flowchart LR
    A["Random Experiment\n& Sample Space Omega"] --> B["Classical, Frequentist\n& Geometric Probability"]
    B --> C["Axioms & Rules\n(Union, Complement, Chain)"]
    C --> D["Conditional Probability\n& Law of Total Probability"]
    D --> E["Bayes' Theorem\n(Posterior Updating)"]
    E --> F["Random Variables &\nNaive Bayes Classifier"]
```

| Notebook | Focus | Key Implementations |
| :--- | :--- | :--- |
| [01 · Probability Foundations & Bayes' Theorem](notebooks/01_probability_foundations_and_bayes.ipynb) | Analytical vs. Monte Carlo verification | Die-roll classical probability, dartboard geometric probability ($\pi/4$), urn sampling without replacement, marksman Total Probability, factory-machine Bayes' theorem, and discrete Naive Bayes text classifier |

---

## 1. Foundations of Probability

### 1.1 Experiments, Outcomes, Events, and Sample Space

- **Random experiment:** A repeatable procedure performed under defined conditions whose exact outcome cannot be predicted with certainty beforehand (e.g., rolling a fair six-sided die).
- **Trial:** A single execution of the experiment.
- **Sample space ($\Omega$):** The set of all possible outcomes (e.g., $\Omega = \{1, 2, 3, 4, 5, 6\}$).
- **Event ($A \subseteq \Omega$):** A subset of outcomes of interest (e.g., $A = \{6\}$ or $B = \{2, 4, 6\}$).

### 1.2 Three Core Definitions of Probability

| Interpretation | Formula | When to Use | Worked Example |
| :--- | :---: | :--- | :--- |
| **Classical** | $P(A) = \dfrac{\|A\|}{\|\Omega\|}$ | Finite, equally likely outcomes | Rolling an even number on a fair die: $P(B) = 3/6 = 0.5$ |
| **Frequentist (Empirical)** | $P(A) \approx \dfrac{k}{n}$ | Observed counts over $n$ trials | $51$ hypertension cases out of $10{,}000$ residents: $P(A) = 0.0051$ |
| **Geometric** | $P(A) = \dfrac{\mu(A)}{\mu(\Omega)}$ | Continuous regions (length, area, volume) | Dart hitting an inscribed circle ($r=5$) inside a $10 \times 10$ square: $P(A) = \frac{\pi \cdot 5^2}{10 \cdot 10} = \frac{\pi}{4} \approx 0.7854$ |

### 1.3 Fundamental Axioms and Rules

1. **Non-negativity & bounds:** $0 \le P(A) \le 1$ for every event $A$.
2. **Normalization:** For a partition of elementary outcomes $\omega_1, \dots, \omega_n$, $\sum_{i=1}^n P(\omega_i) = 1$ (i.e., $P(\Omega) = 1$).
3. **Countable additivity:** For pairwise disjoint events $A_1, A_2, \dots$ ($A_i \cap A_j = \emptyset$ for $i \ne j$),
   $$P\!\left(\bigcup_{i=1}^{\infty} A_i\right) = \sum_{i=1}^{\infty} P(A_i).$$
4. **General addition rule (inclusion–exclusion):** For any two events $A, B$,
   $$P(A \cup B) = P(A) + P(B) - P(A \cap B).$$
5. **Complement rule:** $P(A^c) = 1 - P(A)$.

---

## 2. Conditional Probability, Total Probability, and Bayes' Theorem

### 2.1 Conditional Probability & Multiplication Rule

For an event $B$ with $P(B) > 0$, the **conditional probability** of $A$ given that $B$ has occurred is:

$$
P(A \mid B) = \frac{P(A \cap B)}{P(B)}.
$$

Rearranging yields the **multiplication (chain) rule** for joint probabilities:

$$
P(A \cap B) = P(A)\,P(B \mid A), \qquad
P(A_1 \cap A_2 \cap \dots \cap A_n) = P(A_1)\,P(A_2 \mid A_1)\cdots P(A_n \mid A_1 \cap \dots \cap A_{n-1}).
$$

**Worked example (sampling without replacement):** An urn contains $5$ white and $3$ black balls. Drawing two balls sequentially without replacement gives $P(A_1) = 5/8$ (first is white) and $P(A_2 \mid A_1) = 4/7$ (second is white given first was white), so $P(A_1 \cap A_2) = \frac{5}{8} \cdot \frac{4}{7} = \frac{5}{14} \approx 0.3571$.

### 2.2 Law of Total Probability

If $\{B_1, B_2, \dots, B_n\}$ forms a **partition** of $\Omega$ (mutually exclusive and collectively exhaustive), then for any event $A$:

$$
P(A) = \sum_{i=1}^{n} P(B_i)\,P(A \mid B_i).
$$

**Worked example (marksman accuracy):** Suppose a group consists of $2$ Type-I shooters (hit rate $0.9$) and $8$ Type-II shooters (hit rate $0.7$). Picking a shooter uniformly at random and firing one shot gives:

$$
P(\text{hit}) = \frac{2}{10}(0.9) + \frac{8}{10}(0.7) = 0.18 + 0.56 = 0.74.
$$

### 2.3 Bayes' Theorem

Given a partition $\{B_1, \dots, B_n\}$ and evidence event $A$ with $P(A) > 0$, **Bayes' theorem** computes the **posterior probability** $P(B_k \mid A)$:

$$
P(B_k \mid A) = \frac{P(B_k)\,P(A \mid B_k)}{\sum_{i=1}^{n} P(B_i)\,P(A \mid B_i)}.
$$

**Worked example (factory quality control):** Machine 1 produces $40\%$ of a batch ($99\%$ non-defective) and Machine 2 produces $60\%$ ($98\%$ non-defective). If a randomly selected item passes inspection ($A$), the probability it came from Machine 1 is:

$$
P(M_1 \mid A) = \frac{0.40 \times 0.99}{0.40 \times 0.99 + 0.60 \times 0.98} = \frac{0.396}{0.984} \approx 0.4024.
$$

---

## 3. Random Variables & Introductory Naive Bayes Classifier

### 3.1 Random Variables

A **random variable** $X : \Omega \to \mathbb{R}$ assigns a real number to every outcome $\omega \in \Omega$:

- **Discrete random variables:** Take countable values (e.g., coin-game payoff $X \in \{-1, +1\}$, die face $X \in \{1, \dots, 6\}$, word counts).
- **Continuous random variables:** Take uncountable values over intervals (e.g., height, temperature, sensor voltage, image exposure).

### 3.2 Naive Bayes Classification

Given a feature vector $\mathbf{x} = (x_1, x_2, \dots, x_d)$ and class labels $c \in \{1, \dots, C\}$, Bayes' theorem gives the posterior class probability $P(y = c \mid \mathbf{x})$. Because the evidence denominator $P(\mathbf{x})$ is constant across classes, the **Maximum A Posteriori (MAP)** decision rule simplifies to:

$$
\hat{c} = \arg\max_{c} P(y = c \mid \mathbf{x}) = \arg\max_{c} \frac{P(c)\,P(\mathbf{x} \mid c)}{P(\mathbf{x})} = \arg\max_{c} P(c)\,P(\mathbf{x} \mid c).
$$

Assuming **conditional independence** among features given the class (*"naive"* assumption):

$$
P(\mathbf{x} \mid c) = \prod_{i=1}^{d} P(x_i \mid c), \qquad
\hat{c} = \arg\max_{c} P(c)\prod_{i=1}^{d} P(x_i \mid c).
$$

> [!TIP]
> **Numerical stability & zero-frequency smoothing:** In practice, products of many small probabilities underflow floating-point precision and unseen words cause zero likelihoods. Production implementations compute **log-probabilities** ($\log P(c) + \sum_i \log P(x_i \mid c)$) and apply **Laplace smoothing** ($\alpha = 1$).

---

## 4. Summary & References

- **Axiomatic foundation:** Every probability calculation flows from non-negativity, normalization, additivity, inclusion–exclusion, and complements.
- **Updating beliefs:** Conditional probability, the Law of Total Probability, and Bayes' theorem turn prior expectations into evidence-informed posteriors.
- **Probabilistic classification:** Naive Bayes turns Bayes' rule + conditional independence into a fast, interpretable baseline for text and tabular classification.
- **References:**
  - Blitzstein, J. K. & Hwang, J. *Introduction to Probability*. CRC Press.
  - Goodfellow, I., Bengio, Y., & Courville, A. *Deep Learning*, Chapter 3 (Probability and Information Theory): <https://www.deeplearningbook.org/contents/prob.html>
  - Wasserman, L. *All of Statistics*. Springer.
