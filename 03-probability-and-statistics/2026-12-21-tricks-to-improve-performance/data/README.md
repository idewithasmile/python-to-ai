# Session Datasets

## `data_demo.csv`

- **Rows:** 50,000 sampled records (plus 1 header row), sampled directly from the first 50,000 rows of the full 319,735-row source benchmark file so the repository stays compact and fast to clone while preserving exact schema and realistic `df.iterrows()` vs. NumPy vectorization timings.
- **Used in:** [`notebooks/01_dataframe_iteration_benchmarks.ipynb`](../notebooks/01_dataframe_iteration_benchmarks.ipynb)

| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | `string` (UUID) | Unique/repeated record identifier string used to benchmark row-iteration overhead |
