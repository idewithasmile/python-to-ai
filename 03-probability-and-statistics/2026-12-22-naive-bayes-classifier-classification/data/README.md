# Session Datasets

Four lightweight Iris feature subsets used to verify manual NumPy Gaussian Naive Bayes calculations against `scikit-learn`'s `GaussianNB`.

| File | Data Rows | Columns | Purpose |
| :--- | :---: | :--- | :--- |
| `iris_1d.csv` | 12 | `Petal_Length`, `Label` (`0`, `1`) | 1D binary Gaussian NB (`04_gaussian_naive_bayes_1d.ipynb`) |
| `iris_2d.csv` | 12 | `Sepal_Length`, `Sepal_Width`, `Label` (`0`, `1`) | 2D binary Gaussian NB reference |
| `iris_2d_3c.csv` | 18 | `Sepal_Length`, `Sepal_Width`, `Label` (`0`, `1`, `2`) | 2D 3-class Gaussian NB (`05_gaussian_naive_bayes_2d_3c.ipynb`) |
| `iris_sepal.csv` | 100 | `Sepal_Length`, `Sepal_Width`, `Label` (`0`, `1`) | Extended binary sepal-feature reference subset |

All lengths and widths are continuous measurements in centimeters; `Label` encodes integer class IDs.
