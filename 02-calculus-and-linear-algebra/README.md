# Module 02: Mathematics for Machine Learning (Calculus & Linear Algebra)

[Back to the master roadmap](../README.md) · [Environment setup](../docs/setup.md)

**Weeks 5–11 · November 30, 2026–January 17, 2027 · Status: In progress**

**Topics:** `numpy` · `linear-algebra` · `calculus` · `gradient-descent` · `linear-regression` · `svd` · `pca` · `cosine-similarity` · `math-for-ml`

## Overview

This module develops the mathematical language used throughout machine learning. You will work with vectors, matrices, norms, derivatives, gradients, and matrix calculus, then implement the same ideas in NumPy. The goal is not abstract proof fluency alone; it is the ability to read a model description, derive its objective, implement it numerically, and diagnose why training behaves the way it does.

The module also connects linear algebra to practical operations such as cosine similarity, retrieval, image interpolation, upsampling, edge detection, and low-rank approximation.

## Learning Outcomes

By the end of this module, you should be able to:

- Perform vector and matrix operations with NumPy and explain their shapes and semantics.
- Compute derivatives and gradients, apply the chain rule, and implement gradient descent from scratch.
- Derive the objective and update rule for linear regression with MSE, MAE, and Huber loss.
- Vectorize regression and compare closed-form and iterative solutions.
- Use eigenvalues, eigenvectors, and singular value decomposition for compression and retrieval.
- Interpret interpolation, upsampling, and convolution-like image operators as linear operations.
- Communicate derivations, numerical checks, and limitations in a reproducible report.

## Weekly Plan

| Week | Dates | Focus | Output |
| :---: | :--- | :--- | :--- |
| 05 | Nov 30–Dec 6, 2026 | NumPy arrays, broadcasting, vectorization, and numerical stability | NumPy warm-up |
| 06 | Dec 7–13, 2026 | Derivatives, gradients, chain rule, and gradient descent | Optimization notebook |
| 07 | Dec 14–20, 2026 | Linear regression, MSE, MAE, Huber loss, and closed-form solutions | Loss-function experiments |
| 08 | Dec 21–27, 2026 | Matrix calculus and vectorized regression | Vectorized implementation |
| 09 | Dec 28, 2026–Jan 3, 2027 | Consolidation, eigenvalues, SVD, and PCA foundations | Linear-algebra drills and concept map |
| 10 | Jan 4–10, 2027 | Cosine similarity, retrieval, interpolation, upsampling, and edge operators | Retrieval and image-operator lab |
| 11 | Jan 11–17, 2027 | Integration of regression, SVD, and image operators | Math-for-ML Toolkit milestone |

## Published Sessions

| Date | Topic | Materials |
| :--- | :--- | :--- |
| 2026-11-04 | For, List, and Dictionary | [Study guide and notebooks](2026-11-04-for-list-and-dictionary/) |
| 2026-11-10 | List for 2D data | [Study guide and notebooks](2026-11-10-list-for-2d-data/) |
| 2026-11-11 | Construct loss functions with different targets | [Study guide and notebooks](2026-11-11-construct-loss-functions-with-different-targets/) |
| 2026-11-12 | Hyper-parameter optimization | [Study guide and notebooks](2026-11-12-hyper-parameter-optimization/) |
| 2026-11-13 | Interpolation and Image upsampling | [Study guide and notebooks](2026-11-13-interpolation-and-image-upsampling/) |
| 2026-11-14 | Database - SQL (1) | [Study guide and notebooks](2026-11-14-database-sql-1/) |
| 2026-11-15 | Interpolation Practice Lab | [Study guide and notebooks](2026-11-15-interpolation-practice-lab/) |
| 2026-11-16 | List for 3D data | [Study guide and notebooks](2026-11-16-list-for-3d-data/) |
| 2026-11-17 | Understanding Derivative and Gradient | [Study guide and notebooks](2026-11-17-understanding-derivative-and-gradient/) |
| 2026-11-18 | Ensembling | [Study guide and notebooks](2026-11-18-ensembling/) |
| 2026-11-19 | Edge Detection and Gradient-based Optimization | [Study guide and notebooks](2026-11-19-edge-detection-and-gradient-based-optimization/) |
| 2026-11-20 | Database - SQL (2) | [Study guide and notebooks](2026-11-20-database-sql-2/) |
| 2026-11-21 | Derivative and its Applications Practice Lab | [Study guide and notebooks](2026-11-21-derivative-and-its-applications-practice-lab/) |
| 2026-11-22 | Array 1D Using Numpy | [Study guide and notebooks](2026-11-22-array-1d-using-numpy/) |
| 2026-11-23 | Linear Regression (L1, L2, and Huber losses - level 1) | [Study guide and notebooks](2026-11-23-linear-regression-l1-l2-and-huber-losses-level-1/) |
| 2026-11-24 | Image Augmentation | [Study guide and notebooks](2026-11-24-image-augmentation/) |
| 2026-11-25 | Linear Regression (L1, L2, and Huber losses - level 2) | [Study guide and notebooks](2026-11-25-linear-regression-l1-l2-and-huber-losses-level-2/) |
| 2026-11-26 | Database - SQL (3) | [Study guide and notebooks](2026-11-26-database-sql-3/) |
| 2026-11-27 | Linear Regression Practice Lab | [Study guide and notebooks](2026-11-27-linear-regression-practice-lab/) |
| 2026-11-28 | Array 2D and 3D Using Numpy | [Study guide and notebooks](2026-11-28-array-2d-and-3d-using-numpy/) |
| 2026-11-29 | Vectorization for Linear Regression (Matrix and Numpy - Level 1) | [Study guide and notebooks](2026-11-29-vectorization-for-linear-regression-matrix-and-numpy-level-1/) |
| 2026-11-30 | Data Processing, Correlation, and Time-Series Modeling | [Study guide and notebooks](2026-11-30-data-processing-correlation-and-time-series-modeling/) |
| 2026-12-01 | Vectorization for Linear Regression (Matrix and Numpy - Level 2) | [Study guide and notebooks](2026-12-01-vectorization-for-linear-regression-matrix-and-numpy-level-2/) |
| 2026-12-02 | Database - NoSQL (1) | [Study guide and notebooks](2026-12-02-database-nosql-1/) |
| 2026-12-03 | Vectorized Linear Regression Practice Lab | [Study guide and notebooks](2026-12-03-vectorized-linear-regression-practice-lab/) |
| 2026-12-04 | Basic Numpy | [Study guide and notebooks](2026-12-04-basic-numpy/) |
| 2026-12-05 | Basic Linear Algebra and its Applications | [Study guide and notebooks](2026-12-05-basic-linear-algebra-and-applications/) |
| 2026-12-06 | Modeling for Computer Vision | [Study guide and notebooks](2026-12-06-modeling-for-computer-vision/) |
| 2026-12-07 | Cosine similarity and Decomposition | [Study guide and notebooks](2026-12-07-cosine-similarity-and-decomposition/) |
| 2026-12-08 | Database - NoSQL (2) | [Study guide and notebooks](2026-12-08-database-nosql-2/) |
| 2026-12-09 | Cosine Similarity, Background Subtraction, and K-Fold CV Practice Lab | [Study guide and notebooks](2026-12-09-cosine-similarity-background-subtraction-and-k-fold-cv-practice-lab/) |
| 2026-12-10 | Diamond Price Forecasting | [Study guide and notebooks](2026-12-10-diamond-price-forecasting/) |
| 2026-12-12 | Vision Transformer | [Study guide and notebooks](2026-12-12-vision-transformer/) |
| 2026-12-14 | SQL for Big Data | [Study guide and notebooks](2026-12-14-sql-for-big-data/) |
| 2026-12-15 | SVD and its Applications | [Study guide and notebooks](2026-12-15-svd-and-its-applications/) |
| 2026-12-16 | Tabular Data Project: Sales Prediction (Linear and non-linear Regressions) | [Study guide and notebooks](2026-12-16-tabular-data-project-sales-prediction-linear-and-non-linear-regressions/) |
| 2026-12-17 | Text Project: Text Retrieval (using Pretrained Embedding) | [Study guide and notebooks](2026-12-17-text-project-text-retrieval-using-pretrained-embedding/) |
| 2026-12-18 | Image Project: Depth Information Reconstruction | [Study guide and notebooks](2026-12-18-image-project-depth-information-reconstruction/) |

## Milestone Project: Math-for-ML Toolkit

Build a small, tested toolkit that demonstrates the mathematical foundations of machine learning in code.

### Requirements

- Implement MSE, MAE, and Huber loss with their gradients.
- Implement batch gradient descent with feature standardization and convergence checks.
- Compare closed-form linear regression with gradient descent on at least two datasets or synthetic regimes.
- Implement a numerical gradient check for at least one function.
- Use SVD for image compression or embedding-based retrieval.
- Demonstrate interpolation, upsampling, or edge detection as a linear operator.
- Produce a report with derivations, plots, numerical checks, and limitations.
- Keep all experiments reproducible with fixed seeds and recorded versions.

### Stretch Goals

- Add ridge and lasso regression with derived gradients.
- Implement PCA from the covariance matrix and compare with scikit-learn.
- Explore condition numbers and numerical instability.
- Visualize singular values and reconstruction error.
- Build a small image-retrieval demo with cosine similarity.

## Workspace

```text
02-calculus-and-linear-algebra/
├── 2026-11-04-for-list-and-dictionary/
│   ├── data/
│   ├── notebooks/
│   └── README.md
├── notebooks/
│   ├── 05-numpy-and-vectorization.ipynb
│   ├── 06-gradients-and-optimization.ipynb
│   ├── 07-linear-regression-and-losses.ipynb
│   ├── 08-matrix-calculus.ipynb
│   ├── 09-svd-and-pca.ipynb
│   └── 10-similarity-and-image-operators.ipynb
├── exercises/
└── projects/
    └── math-for-ml-toolkit/
```

## Tools

- NumPy
- Matplotlib
- SymPy
- SciPy
- JupyterLab
- pytest

## Deep Dives

- Interpolation and image resampling.
- Convolution as a linear operator.
- Eigenfaces and low-rank approximation.
- PCA and whitening.
- Automatic differentiation and finite-difference checks.

## Assessment

| Criterion | Weight | What good looks like |
| :--- | :---: | :--- |
| Mathematical correctness | 30% | Derivations are correct and consistent with the implementation. |
| Numerical validation | 20% | Gradient checks, shape checks, and convergence diagnostics are included. |
| Implementation quality | 20% | Vectorized, readable code with tests for core functions. |
| Experimentation | 15% | Closed-form and iterative methods are compared fairly. |
| Communication | 15% | The report explains intuition, results, and limitations clearly. |

## References

- *Mathematics for Machine Learning* by Marc Peter Deisenroth, A. Aldo Faisal, and Cheng Soon Ong.
- *Introduction to Linear Algebra* by Gilbert Strang.
- *Dive into Deep Learning*: linear algebra and calculus chapters: <https://d2l.ai/>
- *Essence of Linear Algebra* and *Essence of Calculus* video series by 3Blue1Brown.
- NumPy documentation: <https://numpy.org/doc/stable/>
- SymPy documentation: <https://docs.sympy.org/>

## Module Checklist

- [ ] All weekly notebooks run from a clean kernel.
- [ ] At least one derivation is written independently, without copying the lesson.
- [ ] Numerical gradient checks pass for the implemented objectives.
- [ ] The milestone report includes both closed-form and iterative solutions.
- [ ] SVD or PCA is explained in terms of reconstruction or retrieval.
- [ ] The module reflection is written and the master roadmap is updated.
