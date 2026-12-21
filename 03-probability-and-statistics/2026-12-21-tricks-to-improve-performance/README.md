# Tricks to Improve Performance

[Back to Module 03](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-21 · **Module:** 03 — Probability & Mathematical Statistics for Data Science  
**Format:** Textbook-grade study guide covering practical deep learning and data-engineering performance tricks—Transfer Learning & fine-tuning guidelines, L2 feature normalization with temperature scaling, dynamic batch sizing (Koila), vectorized pandas iteration, Xavier weight initialization, no-bias weight decay, and multi-backbone CNN image retrieval with FAISS—paired with six clean, portable notebooks and a 50,000-row benchmark CSV.

---

## Overview

Achieving strong real-world accuracy and fast iteration cycles rarely comes from inventing a brand-new architecture from scratch. Instead, practitioners rely on a disciplined toolkit of **engineering and optimization heuristics** that stabilize training, prevent GPU memory crashes, speed up data preprocessing, and improve generalization on small or noisy datasets.

This session surveys six high-leverage tricks:

1. **Transfer Learning & Fine-Tuning Rules:** Reusing pretrained hierarchical features based on target dataset size and domain similarity.
2. **Feature Normalization & Cosine Classifier Scaling:** Applying L2 normalization `F.normalize(x)` before the classification head with a temperature factor $\tau$ (e.g., `0.08`).
3. **OOM Prevention with Lazy Batching (`koila`):** Wrapping PyTorch tensors/loaders to adapt batch size automatically to remaining GPU VRAM.
4. **Vectorized DataFrame Processing:** Replacing Python `df.iterrows()` loops with NumPy/pandas vectorization (`df.to_numpy()[:, 0]`).
5. **Xavier (Glorot) Weight Initialization:** Sampling layer weights from a fan-in/fan-out calibrated distribution to preserve activation and gradient variance.
6. **No Bias Decay & Multi-Backbone Retrieval:** Exempting bias and normalization parameters from weight decay, and fusing multiple `timm` CNN embeddings (`mean` and `concat`) inside a **FAISS** index.

---

## Learning outcomes

By the end of this session, you should be able to:

- Distinguish **inductive**, **transductive**, and **unsupervised** transfer learning, and select freeze vs. fine-tune strategies using the *dataset size × domain similarity* matrix.
- Apply **L2 feature normalization** with temperature scaling prior to the final linear classifier layer and explain how it stabilizes logit magnitudes.
- Explain how **Xavier/Glorot initialization** scales uniform/normal weight bounds with layer width ($n_{\text{in}}, n_{\text{out}}$) to avoid vanishing or exploding activations.
- Benchmark `pandas.DataFrame.iterrows()` against NumPy vectorization (`df.to_numpy()`) and explain why vectorized C-backed operations are orders of magnitude faster.
- Outline the **no-bias-decay** regularization rule and design a multi-backbone **CNN + FAISS** image retrieval pipeline (single-model, mean-pooled, and concatenated embeddings).

---

## Session Map

```mermaid
flowchart LR
    A["Data Prep\n(NumPy Vectorization)"] --> B["Transfer Learning\n(Freeze vs. Fine-Tune)"]
    B --> C["Training Stability\n(Xavier Init, L2 Norm, No Bias Decay)"]
    C --> D["GPU Memory Safety\n(Koila Lazy Batching)"]
    D --> E["Retrieval & Ensembling\n(timm Multi-Backbone + FAISS)"]
```

| Artifact | Focus | Key Technique |
| :--- | :--- | :--- |
| [01 · DataFrame Iteration Benchmarks](notebooks/01_dataframe_iteration_benchmarks.ipynb) | Preprocessing speed | Benchmarks `df.iterrows()` vs. `df.to_numpy()[:, 0]` on `../data/data_demo.csv` (50,000 rows) |
| [02 · Xavier Initialization](notebooks/02_xavier_initialization.ipynb) | Weight initialization | ResNet-18 training loop with `nn.init.xavier_uniform_` on conv/linear layers and `BN(1, 0)` |
| [03 · ResNet-18 Baseline](notebooks/03_resnet_baseline.ipynb) | Architecture baseline | Standard PyTorch ResNet-18 training and validation loop for binary image classification |
| [04 · ResNet-18 with Feature Normalization](notebooks/04_resnet_with_normalization.ipynb) | Feature normalization | Adds `F.normalize(x)` and temperature scaling `logits / 0.08` before the classifier output |
| [05 · Koila Memory Optimization](notebooks/05_koila_memory_optimization.ipynb) | OOM prevention | Demonstrates wrapping `DataLoader` iteration with `koila.lazy(...)` for VRAM-aware batching |
| [06 · Multi-Backbone CNN Image Retrieval](notebooks/06_image_retrieval_cnn.ipynb) | Retrieval & fusion | Extracts embeddings with `timm` (`xception41`, `resnet50`, `adv_inception_v3`) and indexes single/mean/concat features in FAISS |
| [Dataset Schema Card](data/README.md) | Data documentation | Schema and sampling note for `data_demo.csv` (50,000 rows) |

---

## 1. Transfer Learning & Fine-Tuning Matrix

Neural networks learn hierarchical visual representations: **early layers** capture general low-level patterns (edges, corners, color blobs), **middle layers** capture textures and motifs, and **later layers** capture task-specific semantics (eyes, wheels, product labels).

### 1.1 Types of Transfer Learning

| Type | Source & Target Setup | Typical Example |
| :--- | :--- | :--- |
| **Inductive** | Pretrained model adapted to a new **labeled** dataset | Fine-tuning ImageNet CNN on medical X-rays |
| **Transductive** | Pretrained model adapted to a new **unlabeled** dataset | Domain adaptation across lighting or sensor shifts |
| **Unsupervised** | Unsupervised source representation reused on unlabeled target | Clustering or anomaly detection on pretrained embeddings |

### 1.2 Standard Workflow & Decision Matrix

1. Load a pretrained backbone and partition it into **featurizer** (keep/freeze) and **classifier head** (replace for target classes).
2. Train only the new classifier head first with the backbone frozen.
3. Optionally unfreeze top blocks (working backwards if needed) and fine-tune end-to-end with a **smaller learning rate**.

| Target Dataset Size | Similarity to Source Domain | Recommended Strategy |
| :---: | :---: | :--- |
| **Large** | Very different | Train from scratch (or initialize from pretrained weights and train end-to-end) |
| **Large** | Similar | Fine-tune the full network end-to-end (low overfitting risk) |
| **Small** | Very different | Use earlier general layers as fixed feature extractor; train a lightweight classifier |
| **Small** | Similar | Freeze backbone to avoid overfitting; train only a linear/shallow classifier head |

---

## 2. Feature Normalization & Temperature Scaling

In `04_resnet_with_normalization.ipynb`, the pooled representation $\mathbf{x} \in \mathbb{R}^d$ is projected onto the unit hypersphere via **L2 normalization** and divided by a temperature constant $\tau = 0.08$ prior to the final softmax/cross-entropy loss:

$$
\tilde{\mathbf{x}} = \frac{\mathbf{x}}{\|\mathbf{x}\|_2}, \qquad
\mathbf{z} = \frac{\mathbf{W}\tilde{\mathbf{x}} + \mathbf{b}}{\tau}.
$$

- Normalization prevents high-norm "easy" samples from dominating gradient magnitude.
- Dividing by $\tau < 1$ sharpens softmax probabilities so gradients remain informative on hard boundaries.

---

## 3. Weight Initialization: Xavier (Glorot)

Random weights that are too large explode activations; weights that are too small shrink signals toward zero. **Xavier / Glorot uniform initialization** calibrates weights based on layer fan-in ($n_{\text{in}}$) and fan-out ($n_{\text{out}}$):

- Simplified single-layer bound: $W \sim \mathcal{U}\!\left(-\dfrac{1}{\sqrt{n_{\text{in}}}},\, \dfrac{1}{\sqrt{n_{\text{in}}}}\right)$.
- PyTorch `nn.init.xavier_uniform_` bound: $W \sim \mathcal{U}\!\left(-\sqrt{\dfrac{6}{n_{\text{in}} + n_{\text{out}}}},\, \sqrt{\dfrac{6}{n_{\text{in}} + n_{\text{out}}}}\right)$.
- For **BatchNorm** layers: initialize scale $\gamma = 1$ and shift $\beta = 0$.
- For **biases**: initialize to `0`.

*(For deep ReLU networks, Kaiming/He initialization scales variance by $2 / n_{\text{in}}$ to account for ReLU zeroing negative pre-activations.)*

---

## 4. No Bias Decay, Koila & Pandas Vectorization

### 4.1 No Bias Decay

Standard L2 weight decay shrinks parameters toward zero to reduce overfitting. However, shrinking **bias vectors** and **BatchNorm scale/shift parameters ($\gamma, \beta$)** restricts representation flexibility without meaningfully controlling overfitting. Exclude them from `weight_decay` in your optimizer parameter groups:

```python
decay_params = [p for n, p in model.named_parameters() if p.ndim >= 2]
no_decay_params = [p for n, p in model.named_parameters() if p.ndim < 2]
optimizer = torch.optim.AdamW(
    [
        {"params": decay_params, "weight_decay": 1e-2},
        {"params": no_decay_params, "weight_decay": 0.0},
    ],
    lr=3e-4,
)
```

### 4.2 Avoiding CUDA Out-of-Memory (`koila`)

`koila` wraps PyTorch tensors/DataLoaders with `lazy(...)` to estimate remaining GPU VRAM dynamically and split batches transparently without manual trial-and-error tuning.

### 4.3 Vectorizing DataFrame Iteration

Python-level `df.iterrows()` constructs a `pandas.Series` object for every single row, imposing massive interpreter overhead. Converting to a NumPy array (`df.to_numpy()[:, 0]`) or using native vectorized pandas methods runs orders of magnitude faster on tens of thousands of rows.

---

## 5. Multi-Backbone CNN Image Retrieval with FAISS

In visual retrieval competitions (e.g., Event/Landmark Retrieval), a single pretrained backbone captures only one "view" of each image. Extracting embeddings from **multiple diverse `timm` backbones** (e.g., `xception41`, `resnet50`, `adv_inception_v3`) and combining them improves recall:

| Strategy | Vector Construction | Embedding Dim (for three 2048-d models) | Trade-off |
| :--- | :--- | :---: | :--- |
| **Single backbone (`normal`)** | $\mathbf{e}_1$ | $2048$ | Fastest indexing and search |
| **Mean fusion (`mean`)** | $\frac{1}{3}(\mathbf{e}_1 + \mathbf{e}_2 + \mathbf{e}_3)$ | $2048$ | Compact; blends complementary models |
| **Concatenation (`concat`)** | $[\mathbf{e}_1; \mathbf{e}_2; \mathbf{e}_3]$ | $6144$ | Preserves all distinct features; $3\times$ memory |

Embeddings are indexed with **FAISS** (`faiss.IndexFlatL2`) or **Annoy** for fast nearest-neighbor retrieval, followed optionally by **KNN re-ranking**.

---

## 6. Summary & References

- **Understand data first:** Inspect class imbalance, corrupt samples, blur, and lighting before modeling.
- **Stack small wins:** Pretrained transfer learning + Xavier/Kaiming init + feature normalization + no-bias decay + vectorized preprocessing consistently yield faster, stronger baselines.
- **References:**
  - Glorot, X. & Bengio, Y. (2010). *Understanding the difficulty of training deep feedforward neural networks*. AISTATS.
  - PyTorch Image Models (`timm`): <https://github.com/huggingface/pytorch-image-models>
  - FAISS (Facebook AI Similarity Search): <https://github.com/facebookresearch/faiss>
  - Albumentations: <https://github.com/albumentations-team/albumentations>
