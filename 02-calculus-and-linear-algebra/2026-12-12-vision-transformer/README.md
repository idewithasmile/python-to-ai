# Vision Transformer

[Back to Module 02](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-12 · **Module:** 02 — Mathematics for Machine Learning (Calculus & Linear Algebra)  
**Format:** Textbook-grade study guide covering convolutional foundations, Vision Transformer (ViT) architecture from scratch, CNN–Transformer hybrids, strong data augmentations (CutMix and MixUp), and Mean Teacher consistency regularization, paired with seven clean, portable PyTorch notebooks.

---

## Overview

For nearly a decade after AlexNet, **Convolutional Neural Networks (CNNs)** dominated visual recognition by encoding strong spatial inductive biases—local receptive fields, weight sharing, and translation equivariance—through sliding convolutional kernels, stride, padding, and residual skip connections. However, standard convolutions process only local neighborhoods per layer, requiring deep hierarchies to capture long-range global context.

The **Vision Transformer (ViT)** challenged CNN dominance by adapting the **Transformer** encoder—originally designed for Natural Language Processing (NLP)—directly to image patches. By splitting an image into a sequence of flattened patches, projecting them into embedding vectors, prepending a learnable `[CLS]` token, and adding positional embeddings, ViT applies **Multi-Head Self-Attention (MHSA)** across all patches simultaneously. Because Transformers lack the strong spatial inductive bias of CNNs, they benefit substantially from **pretrained weights**, **CNN–Transformer hybrid backbones**, **strong regularization/augmentation** (such as **CutMix** and **MixUp**), and **consistency-based training** (such as **Mean Teacher**).

This session bridges theory and implementation across four pillars:

1. **Convolutional Foundations & Residual Learning:** Convolution arithmetic (stride and padding), ResNet identity skip connections for gradient preservation, and multi-task learning architectures.
2. **Vision Transformer (ViT) Architecture:** Patch embedding via `nn.Conv2d`, learnable positional embeddings, scaled dot-product multi-head self-attention, Pre-LN Transformer blocks, custom patch geometries, and downstream vision tasks (Text Recognition, Visual Object Tracking, and Object Detection).
3. **Transformer vs. CNN & Strong Augmentations:** Comparing `efficientnet_b4`, `vit_base_patch16_224`, and the hybrid `vit_base_r50_s16_224` with 5-fold cross-validation, and deriving **CutMix** and **MixUp** label-mixing objectives.
4. **Mean Teacher Consistency Regularization:** Formulating the Student–Teacher dual-network framework with **Exponential Moving Average (EMA)** weight updates, **Softmax MSE** consistency loss, and **sigmoid ramp-up** scheduling.

---

## Learning outcomes

By the end of this session, you should be able to:

- Compute output spatial dimensions for 2D convolutions given input size, kernel size, stride, and padding, and explain how **ResNet** skip connections mitigate vanishing gradients and extend to **Multi-Task Learning**.
- Implement a complete **Vision Transformer (ViT)** from scratch in PyTorch (`PatchEmbed`, `Attention`, `MLP`, `TransformerBlock`, and `VisionTransformer`) and explain how patch size controls sequence length and attention cost.
- Contrast the inductive biases of **CNNs** (`efficientnet_b4`), **pure ViTs** (`vit_base_patch16_224`), and **CNN–ViT hybrids** (`vit_base_r50_s16_224`), and evaluate them using `timm` and $K$-fold cross-validation.
- Derive and implement **CutMix** (and compare it with **MixUp**), including `Beta(alpha, alpha)` sampling, bounding-box generation, and exact pixel-ratio $\lambda$ adjustment for cross-entropy loss interpolation.
- Explain **Mean Teacher** learning, derive the **EMA** teacher update $\theta'_t = \alpha \theta'_{t-1} + (1 - \alpha)\theta_t$, and combine supervised cross-entropy with a ramped-up **Softmax MSE** consistency loss.

---

## Session Map

```mermaid
flowchart TD
    subgraph F["1. CNN Foundations"]
        F1["Convolution, Stride & Padding"] --> F2["ResNet Skip Connections & Multi-Task"]
    end

    subgraph V["2. Vision Transformer (ViT)"]
        V1["Patch Embedding (Conv2d) + Pos Embed"] --> V2["Multi-Head Self-Attention + MLP"]
        V2 --> V3["Applications: OCR, Tracking, Detection"]
    end

    subgraph C["3. CNN vs. ViT & Augmentations"]
        C1["EfficientNet-B4 vs. ViT vs. R50-ViT Hybrid"] --> C2["Strong Augmentation: CutMix & MixUp"]
    end

    subgraph M["4. Mean Teacher"]
        M1["Student (Backprop) + Teacher (EMA)"] --> M2["Cross-Entropy + Sigmoid Ramp-Up Consistency"]
    end

    F --> V --> C --> M
```

| Notebook | Focus | Key Implementations |
| :--- | :--- | :--- |
| [01 · Vision Transformer from Scratch](notebooks/01_vit_from_scratch.ipynb) | Pure PyTorch ViT | `PatchEmbed`, `Attention`, `MLP`, `TransformerBlock`, `VisionTransformer` (`384x384`, `patch_size=16`, `depth=12`, `n_heads=12`) on `small_dog_cat_dataset` |
| [02 · EfficientNet-B4 Baseline (`timm`)](notebooks/02_efficientnet_baseline.ipynb) | CNN Backbone + 5-Fold CV | Pretrained `efficientnet_b4` via `timm.create_model`, Albumentations normalization, `KFold(n_splits=5)` training loop |
| [03 · `timm` Vision Transformer Fine-Tuning](notebooks/03_timm_vit_finetuning.ipynb) | Pretrained ViT + 5-Fold CV | Pretrained `vit_base_patch16_224` fine-tuning with 5-fold cross-validation on `small_dog_cat_dataset` |
| [04 · `timm` Hybrid ResNet-50 + ViT](notebooks/04_timm_hybrid_resnet_vit.ipynb) | CNN–Transformer Hybrid | Pretrained `vit_base_r50_s16_224` combining ResNet-50 feature extraction with a ViT encoder under 5-fold CV |
| [05 · CutMix with EfficientNet-B4](notebooks/05_cutmix_efficientnet.ipynb) | Strong Augmentation + CNN | `rand_bbox` region sampling, exact pixel-ratio $\lambda$ adjustment, interpolated `CrossEntropyLoss` with `efficientnet_b4` |
| [06 · CutMix with Vision Transformer](notebooks/06_cutmix_vit.ipynb) | Strong Augmentation + ViT | CutMix training (`cutmix_beta=1.0`, `cutmix_prob=1.0`) applied to `vit_base_patch16_224` to counter low inductive bias |
| [07 · Mean Teacher with Vision Transformer](notebooks/07_mean_teacher_vit.ipynb) | Consistency Regularization | Dual `vit_base_patch16_224` Student/Teacher networks, `softmax_mse_loss`, `sigmoid_rampup`, and EMA teacher updates |

---

## 1. Convolutional Foundations: Stride, Padding & Residual Learning

### 1.1 Convolution Arithmetic: Stride and Padding

A 2D convolutional layer slides a learnable kernel of spatial size $k \times k$ across an input feature map of height $H_{\mathrm{in}}$ and width $W_{\mathrm{in}}$. Two hyperparameters govern the spatial geometry of the output feature map:

- **Stride ($s$):** The step size (number of pixels) by which the kernel shifts horizontally and vertically between successive positions. Larger strides ($s > 1$) downsample spatial resolution and reduce computation.
- **Padding ($p$):** Zero-valued border pixels added around the input feature map so that edge pixels participate in convolutions and spatial dimensions can be preserved (e.g., $p = \lfloor k/2 \rfloor$ when $s = 1$).

For square kernels of size $k$, stride $s$, and padding $p$, the output spatial dimensions $(H_{\mathrm{out}}, W_{\mathrm{out}})$ are:

$$
H_{\mathrm{out}} = \left\lfloor \frac{H_{\mathrm{in}} + 2p - k}{s} \right\rfloor + 1, \qquad
W_{\mathrm{out}} = \left\lfloor \frac{W_{\mathrm{in}} + 2p - k}{s} \right\rfloor + 1.
$$

### 1.2 ResNet Skip Connections and Multi-Task Learning

Stacking many convolutional layers without shortcuts causes optimization degradation and vanishing gradients. **Residual Networks (ResNet)** reformulate each block to learn a residual mapping $\mathcal{F}(\mathbf{x}, \{W_i\})$ relative to the identity input $\mathbf{x}$:

$$
\mathbf{y} = \mathcal{F}(\mathbf{x}, \{W_i\}) + \mathbf{x}.
$$

By the chain rule, the gradient with respect to $\mathbf{x}$ splits into a direct identity path and a residual path:

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{x}} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}} \left(1 + \frac{\partial \mathcal{F}(\mathbf{x}, \{W_i\})}{\partial \mathbf{x}}\right),
$$

ensuring that gradient signals propagate cleanly even in very deep architectures. Beyond single-task classification, **skip connections** are widely reused in **Multi-Task Learning (MTL)** architectures: a shared convolutional backbone extracts multi-scale representations, and skip connections route intermediate or fused features directly to task-specific prediction heads (e.g., joint classification, detection, and segmentation).

---

## 2. Vision Transformer (ViT): Architecture & Mathematical Formulation

The **Vision Transformer (ViT)** (Dosovitskiy et al., 2020) replaces spatial convolutions with a standard Transformer encoder operating on a sequence of image patch tokens.

### 2.1 Patch Embedding and Positional Encoding

Given an input image $\mathbf{X} \in \mathbb{R}^{B \times C \times H \times W}$ (with $H = W$) and square patch size $P$, the image is partitioned into

$$
N = \left(\frac{H}{P}\right) \times \left(\frac{W}{P}\right)
$$

non-overlapping patches, each of dimension $P^2 C$. Rather than manually reshaping and applying a linear layer, `PatchEmbed` implements this in a single strided 2D convolution (`nn.Conv2d(in_channels, embed_dims, kernel_size=P, stride=P)`), followed by flattening and transposing to shape $(B, N, D)$, where $D$ is `embed_dims` (e.g., $D = 768$).

A learnable classification token $\mathbf{x}_{\mathrm{cls}} \in \mathbb{R}^{1 \times 1 \times D}$ is prepended to the patch sequence, and a learnable 1D positional embedding $\mathbf{E}_{\mathrm{pos}} \in \mathbb{R}^{1 \times (N + 1) \times D}$ is added:

$$
\mathbf{Z}_0 = \bigl[\mathbf{x}_{\mathrm{cls}};\; \mathbf{x}_p^1 \mathbf{E};\; \mathbf{x}_p^2 \mathbf{E};\; \dots;\; \mathbf{x}_p^N \mathbf{E}\bigr] + \mathbf{E}_{\mathrm{pos}}, \qquad \mathbf{Z}_0 \in \mathbb{R}^{B \times (N + 1) \times D}.
$$

> [!TIP]
> **Custom Patch Geometries:** As noted in the lecture slides and `01_vit_from_scratch.ipynb`, patch splitting does not have to be square. Using rectangular patches `(P_h, P_w)`—for instance `(image_size // 4, image_size // 2)`—adjusts $N = (H / P_h) \cdot (W / P_w)$ to match aspect-ratio-sensitive tasks such as text lines or wide-angle scenes.

### 2.2 Multi-Head Self-Attention (MHSA)

Each Transformer layer projects normalized tokens $\tilde{\mathbf{Z}} \in \mathbb{R}^{B \times (N+1) \times D}$ into Queries ($\mathbf{Q}$), Keys ($\mathbf{K}$), and Values ($\mathbf{V}$) using a fused linear layer `nn.Linear(D, 3D)` and splits them across $h$ attention heads, each with dimension $d_k = D / h$:

$$
\mathrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}.
$$

The outputs of all $h$ heads are concatenated and projected back to dimension $D$ via a linear layer `self.fc`. Scaling by $1/\sqrt{d_k}$ prevents dot-product magnitudes from growing large with $d_k$ and saturating the softmax gradients.

### 2.3 Pre-LN Transformer Block and Classification Head

ViT stacks $L$ **Pre-LayerNorm** Transformer blocks (`depth=12` in ViT-Base):

$$
\mathbf{Z}'_{\ell} = \mathbf{Z}_{\ell-1} + \mathrm{MHSA}\bigl(\mathrm{LN}(\mathbf{Z}_{\ell-1})\bigr), \qquad
\mathbf{Z}_{\ell} = \mathbf{Z}'_{\ell} + \mathrm{MLP}\bigl(\mathrm{LN}(\mathbf{Z}'_{\ell})\bigr),
$$

where the **MLP** block expands the embedding dimension by `mlp_ratio = 4.0` ($D \to 4D \to D$) with a **GELU** activation and dropout. After the final `LayerNorm`, the `[CLS]` token representation $\mathbf{Z}_L^{(0)} \in \mathbb{R}^{B \times D}$ is passed to a linear classification head `nn.Linear(D, n_classes)`.

### 2.4 Vision Transformer Applications Beyond Classification

Because self-attention models global pairwise interactions across tokens, Transformer architectures extend naturally to structured vision tasks:

| Vision Task | How Transformers Are Applied | Example Paradigms |
| :--- | :--- | :--- |
| **Text Recognition (OCR)** | Image patches or CNN feature columns are encoded as a token sequence; cross-attention decodes character tokens autoregressively or in parallel | `ViTSTR`, `TrOCR`, `SVTR`, `ABINet` |
| **Visual Object Tracking** | Template and search-region patch tokens are concatenated into a joint self-/cross-attention encoder to localize the target across frames | `TransT`, `OSTrack`, `MixFormer` |
| **Object Detection** | CNN/ViT spatial features feed a Transformer encoder-decoder with learnable object queries and bipartite Hungarian matching | `DETR`, `Deformable DETR`, `DINO` |

---

## 3. Transformer vs. CNN, Hybrid Backbones & Strong Augmentations

### 3.1 CNN vs. ViT vs. Hybrid Backbones

| Architecture Family | Model in Notebooks | Inductive Bias | Strengths & Trade-offs |
| :--- | :--- | :--- | :--- |
| **CNN** | `efficientnet_b4` | High (local $k \times k$ kernels, translation equivariance) | Converges well on smaller datasets; limited global receptive field in early layers |
| **Pure ViT** | `vit_base_patch16_224` | Low (global self-attention from layer 1) | Captures long-range dependencies; data-hungry without pretraining or strong augmentation |
| **CNN–ViT Hybrid** | `vit_base_r50_s16_224` | Moderate (ResNet-50 stem + ViT encoder) | Uses ResNet-50 for local spatial feature extraction before global self-attention |

### 3.2 Strong Augmentations: CutMix and MixUp

When training ViTs or high-capacity CNNs on limited datasets (such as `small_dog_cat_dataset`), standard geometric flips and color jitter are often insufficient to prevent overfitting. **MixUp** and **CutMix** regularize decision boundaries by synthesizing mixed training pairs $(\tilde{\mathbf{x}}, \tilde{y})$ from two samples $(\mathbf{x}_A, y_A)$ and $(\mathbf{x}_B, y_B)$:

- **MixUp** forms a convex linear combination of both pixel intensities and one-hot labels, with $\lambda \sim \mathrm{Beta}(\alpha, \alpha)$:

$$
\tilde{\mathbf{x}} = \lambda \mathbf{x}_A + (1 - \lambda)\mathbf{x}_B, \qquad
\tilde{y} = \lambda y_A + (1 - \lambda)y_B.
$$

- **CutMix** preserves local pixel statistics by cutting a random rectangular region $\mathbf{M} \in \{0, 1\}^{H \times W}$ from $\mathbf{x}_B$ and pasting it onto $\mathbf{x}_A$:

$$
\tilde{\mathbf{x}} = \mathbf{M} \odot \mathbf{x}_A + (\mathbf{1} - \mathbf{M}) \odot \mathbf{x}_B, \qquad
\tilde{y} = \lambda y_A + (1 - \lambda)y_B.
$$

In `05_cutmix_efficientnet.ipynb` and `06_cutmix_vit.ipynb`, `rand_bbox` samples a box of width $W\sqrt{1 - \lambda}$ and height $H\sqrt{1 - \lambda}$ around a uniform center $(c_x, c_y)$, clips it to image bounds $[x_1, x_2] \times [y_1, y_2]$, and recomputes $\lambda$ to match the exact unmasked pixel area ratio:

$$
\lambda \leftarrow 1 - \frac{(x_2 - x_1)(y_2 - y_1)}{H \cdot W},
$$

and the training loss interpolates between the two target classes:

$$
\mathcal{L}_{\mathrm{CutMix}} = \lambda\,\mathcal{L}_{\mathrm{CE}}(\hat{\mathbf{y}}, y_A) + (1 - \lambda)\,\mathcal{L}_{\mathrm{CE}}(\hat{\mathbf{y}}, y_B).
$$

---

## 4. Mean Teacher: Consistency Regularization with EMA

**Mean Teacher** (Tarvainen & Valpola, 2017) is a semi-supervised and consistency-regularization framework that pairs two networks with identical architecture (in `07_mean_teacher_vit.ipynb`, two `vit_base_patch16_224` models):

1. **Student network ($f_{\theta}$):** Updated directly via gradient descent (backpropagation) on the combined supervised and consistency loss.
2. **Teacher network ($f_{\theta'}$):** Detached from backpropagation (`param.detach_()`). Its weights are updated after each optimization step as an **Exponential Moving Average (EMA)** of the student's weights:

$$
\theta'_t = \alpha \theta'_{t-1} + (1 - \alpha)\theta_t,
$$

where $\alpha \in [0, 1)$ is the EMA decay factor (e.g., $\alpha = 0.999$).

### 4.1 Combined Objective & Sigmoid Ramp-Up

Given an input batch $\mathbf{x}$ with labels $y$, the student produces logits $\mathbf{z}_{\mathrm{student}} = f_\theta(\mathbf{x})$ and the teacher produces logits $\mathbf{z}_{\mathrm{teacher}} = f_{\theta'}(\mathbf{x})$. The **Softmax MSE consistency loss** penalizes divergence between their predicted probability distributions:

$$
\mathcal{L}_{\mathrm{cons}}(\mathbf{z}_s, \mathbf{z}_t) = \bigl\|\mathrm{softmax}(\mathbf{z}_s) - \mathrm{softmax}(\mathbf{z}_t)\bigr\|_2^2.
$$

To prevent noisy early teacher predictions from destabilizing student training, the consistency weight $w(t)$ follows a **sigmoid ramp-up** over the first $T_{\mathrm{ramp}}$ epochs:

$$
w(t) = w_{\max} \cdot \exp\!\left(-5\left(1 - \frac{\min(t, T_{\mathrm{ramp}})}{T_{\mathrm{ramp}}}\right)^2\right),
$$

and the total training objective minimized by the student is:

$$
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{CE}}(\mathbf{z}_{\mathrm{student}}, y) + w(t)\,\mathcal{L}_{\mathrm{cons}}(\mathbf{z}_{\mathrm{student}}, \mathbf{z}_{\mathrm{teacher}}).
$$

---

## 5. Summary & References

- **From CNNs to ViT:** Convolutions exploit local spatial inductive bias via stride, padding, and residual shortcuts, whereas Vision Transformers model global patch-to-patch relationships via Multi-Head Self-Attention.
- **Practical Training Recipes:** Pretrained `timm` backbones, CNN–ViT hybrids (`vit_base_r50_s16_224`), strong region-mixing augmentations (`CutMix`), and EMA teacher consistency (`Mean Teacher`) significantly improve generalization on small vision datasets.
- **References:**
  - Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* (ICLR 2021).
  - Yun et al., *CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features* (ICCV 2019).
  - Zhang et al., *mixup: Beyond Empirical Risk Minimization* (ICLR 2018).
  - Tarvainen & Valpola, *Mean teachers are better role models: Weight-averaged consistency targets improve semi-supervised deep learning results* (NeurIPS 2017).
