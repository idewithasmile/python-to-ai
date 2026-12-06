# Modeling for Computer Vision

[Back to Module 02](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-06 · **Module:** 02 — Mathematics for Machine Learning (Calculus & Linear Algebra)  
**Format:** Textbook-grade study guide covering image classification, object detection, and optical character recognition (OCR) model families, mathematical foundations, industrial framework comparisons (`timm`, `PaddleClas`, `mmpretrain`, `Detectron2`, `MMDetection`, `PaddleDetection`, `MMOCR`, `PaddleOCR`), and five clean, portable Jupyter notebooks.

---

## Overview

Modern computer vision engineering rarely requires re-implementing every backbone, feature pyramid, or sequence decoder from scratch in production. Instead, practitioners must understand the **architectural lineages**, **mathematical formulations** (convolution arithmetic, residual paths, spatial pyramid pooling, bounding-box parameterizations, focal loss, and CTC/attention decoding), and **open-source modeling ecosystems** that power each core vision task.

This session surveys the end-to-end computer vision modeling landscape across three pillars:

1. **Image Classification (`timm`, `PaddleClas`, `mmpretrain`):** Tracing convolutional and hybrid backbones from **LeNet-5** and **AlexNet** through **VGG**, **Inception**, **ResNet**, **Xception**, **ResNeXt**, and **EfficientNet**, formulating **Spatial Pyramid Pooling (SPP)** for resolution-agnostic feature aggregation, and configuring both CLI training (`timm/train.py`) and custom PyTorch heads (`ClassBlock` + `OODModel`).
2. **Object Detection (`Detectron2`, `MMDetection`, `PaddleDetection`):** Contrasting two-stage region-proposal detectors (**R-CNN**, **Fast/Faster R-CNN**, **FPN**, **Mask R-CNN**, **Cascade R-CNN**) with single-stage detectors (**SSD**, **RetinaNet**, and the **YOLO** lineage from **YOLOv1** through **YOLOv8** and **YOLO-NAS**), deriving normalized-to-absolute bounding-box transforms, and building end-to-end **Detectron2** training and inference pipelines (`CustomTrainer`, `AugmentTrainer`, `COCOEvaluator`).
3. **Optical Character Recognition & Document Intelligence (`MMOCR`, `PaddleOCR`):** Decomposing OCR into **Text Detection** (`EAST`, `DB`, `DB++`, `SAST`, `PSE`), **Text Recognition** (`CRNN`, `RARE`, `SRN`, `SVTR`, `ABINet`, `VisionLAN`), **Text Super-Resolution** (`TSRN`, `TBSRN`), and **Key Information Extraction / Layout Analysis** (`LayoutLM`, `LayoutLMv2`, `LayoutXLM`, `VI-LayoutXLM`), and implementing polygon-to-AABB cropping and JSON-to-PaddleOCR label conversion.

---

## Learning outcomes

By the end of this session, you should be able to:

- Trace the architectural evolution of image classification backbones from **LeNet-5** to **EfficientNet** and explain how residual connections, depthwise separable convolutions, and compound scaling reduce compute while preserving accuracy.
- Discover, load, and customize pretrained vision backbones using `timm` (`list_models`, `create_model`, `forward_features`), and implement a **Spatial Pyramid Pooling (SPP)** layer to pool arbitrary spatial feature maps into fixed-length vectors.
- Distinguish two-stage detectors (**Faster R-CNN**, **Mask R-CNN**, **Cascade R-CNN**) from single-stage and anchor-free detectors (**SSD**, **RetinaNet**, **YOLOv1–YOLOv8**, **YOLO-NAS**).
- Convert normalized YOLO annotations $(x_c, y_c, w, h) \in [0, 1]^4$ into absolute Pascal VOC / Detectron2 `XYXY_ABS` boxes $[x_{\min}, y_{\min}, x_{\max}, y_{\max}]$ and polygon masks, and configure a **Detectron2** training and evaluation pipeline.
- Explain the four stages of modern **OCR** systems: **Text Detection**, **Text Recognition**, **Text Super-Resolution**, and **Key Information Extraction (SER & RE)**.
- Compare benchmark detection (`SAST`, `DB++`, `EAST`, `PSE`) and recognition (`ABINet`, `VisionLAN`, `SPIN`, `SVTR`, `SRN`, `CRNN`) architectures and interpret **Hmean**, **Avg Accuracy**, **PSNR**, and **SSIM**.
- Build portable Python utilities for **MMOCR** 8-coordinate polygon bounding-box cropping and **PaddleOCR** 4-point detection / transcription label generation without Colab-specific dependencies.

---

## Session Map

```mermaid
flowchart TD
    subgraph C["1. Image Classification"]
        C1["Backbones: LeNet-5 -> ResNet -> EfficientNet"] --> C2["Ecosystems: timm, PaddleClas, mmpretrain"]
        C2 --> C3["Custom Head + Spatial Pyramid Pooling"]
    end

    subgraph D["2. Object Detection"]
        D1["Two-Stage: R-CNN -> Faster/Mask R-CNN -> Cascade"] --> D3["Ecosystems: Detectron2, MMDetection, PaddleDetection"]
        D2["Single-Stage: SSD, RetinaNet, YOLOv1-v8, YOLO-NAS"] --> D3
        D3 --> D4["YOLO -> COCO/XYXY_ABS + Custom Augmentation"]
    end

    subgraph O["3. Optical Character Recognition"]
        O1["Text Detection: EAST, DB/DB++, SAST, PSE"] --> O2["Text Recognition: CRNN, SRN, SVTR, ABINet"]
        O2 --> O3["Text SR (TSRN/TBSRN) & KIE (LayoutXLM/VI-LayoutXLM)"]
        O3 --> O4["Pipelines: MMOCR & PaddleOCR (SAST + SRN)"]
    end

    C --> D --> O
```

| Notebook | Framework / Focus | Key Topics & Implementations |
| :--- | :--- | :--- |
| [01 · `timm` Model Discovery & CLI Training](notebooks/01_timm_model_discovery_and_cli_training.ipynb) | `timm` (`pytorch-image-models`) | Discovering pretrained CNN/ViT models (`list_models` wildcards), ImageFolder dataset setup, and configuring `timm` CLI training (`efficientnet_b2`, AdamP, cosine/step LR) |
| [02 · Custom `timm` Classifier with Spatial Pyramid Pooling](notebooks/02_custom_timm_classifier_with_spp.ipynb) | PyTorch + `timm` + Albumentations | `OODModel` with `forward_features`, multi-level `SpatialPyramidPool` (`[4, 2, 1]`), Kaiming initialization, `ClassBlock`, `OODDataset`, training loop, and local NumPy SPP verification |
| [03 · Detectron2 Instance Segmentation Pipeline](notebooks/03_detectron2_instance_segmentation_pipeline.ipynb) | Meta `Detectron2` (Mask R-CNN) | Normalized YOLO to `XYXY_ABS` + polygon conversion, `DatasetCatalog`/`MetadataCatalog`, `CustomTrainer`, `AugmentTrainer` with `custom_mapper`, `COCOEvaluator`, inference visualization, and local converter verification |
| [04 · MMOCR End-to-End Text Pipeline](notebooks/04_mmocr_end_to_end_text_pipeline.ipynb) | OpenMMLab `MMOCR` | CUDA/MMCV/MMDetection compatibility checklist, `MMOCRCustom` wrapper, JSON box parsing, 8-coordinate polygon-to-AABB `crop_helper` (Matplotlib), and local polygon-cropping verification |
| [05 · PaddleOCR (SAST + SRN) Document OCR](notebooks/05_paddleocr_sast_srn_vietnamese_ocr.ipynb) | Baidu `PaddleOCR` | 6-stage detection & recognition workflow (`SAST` ResNet50_vd + `SRN` ResNet50_vd_fpn), custom Vietnamese dictionary config, `VAIPE` prescription JSON conversion, and local annotation verification |

---

## 1. Image Classification: Architectural Evolution & Ecosystems

Image classification assigns a single semantic label $\hat{y} \in \{1, \dots, K\}$ to an input image tensor $\mathbf{X} \in \mathbb{R}^{H \times W \times C}$ by minimizing multi-class cross-entropy over predicted logits $\mathbf{z} \in \mathbb{R}^K$:

$$
\mathcal{L}_{\mathrm{CE}}(\mathbf{z}, y) = -\log \frac{\exp(z_y)}{\sum_{k=1}^{K} \exp(z_k)}.
$$

### 1.1 Backbone Evolution Timeline

Modern vision models reuse deep classification backbones as feature extractors across detection, segmentation, and OCR. Key milestones highlighted in the lecture timeline include:

| Architecture | Lecture Milestone | Core Architectural Innovation | Mathematical / Structural Mechanism |
| :--- | :---: | :--- | :--- |
| **LeNet-5** | 1998 | Pioneering convolutional network for digit recognition | Alternating $5 \times 5$ convolutions, subsampling, and fully connected layers |
| **AlexNet** | Deep CNN era | Deep ReLU CNN with GPU training & dropout | ReLU nonlinearity $\max(0, x)$, overlapping pooling, local response normalization |
| **VGG-16** | Uniform $3 \times 3$ stacks | Replaced large filters with stacked $3 \times 3$ convolutions | Two $3 \times 3$ layers match one $5 \times 5$ receptive field with $18C^2$ vs. $25C^2$ parameters |
| **Inception-v1 / v3 / v4** | Multi-branch blocks | Parallel $1 \times 1$, $3 \times 3$, $5 \times 5$ filters + factorized convolutions | $1 \times 1$ bottleneck reduces channel dimensionality; $3 \times 3 \to 1 \times 3 + 3 \times 1$ |
| **ResNet-50** | Residual learning | Identity skip connections solve degradation in very deep nets | $\mathbf{y} = \mathcal{F}(\mathbf{x}, \{W_i\}) + \mathbf{x}$, preserving $\frac{\partial \mathcal{L}}{\partial \mathbf{x}} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}}\bigl(1 + \frac{\partial \mathcal{F}}{\partial \mathbf{x}}\bigr)$ |
| **Xception** | Depthwise separable | Extreme Inception separating spatial and cross-channel correlation | Depthwise spatial conv ($D_K^2 M$) + pointwise $1 \times 1$ conv ($M N$) |
| **Inception-ResNet** | 2017 | Hybrid multi-scale Inception blocks with residual shortcuts | Combines multi-scale receptive fields with stable gradient propagation |
| **ResNeXt-50** | Grouped convolutions | Split-transform-merge along a new **cardinality** dimension $C$ | $\mathbf{y} = \mathbf{x} + \sum_{i=1}^{C} \mathcal{T}_i(\mathbf{x})$ |
| **EfficientNet** | 2019 | Principled **compound scaling** of depth, width, and resolution | $d = \alpha^\phi,\; w = \beta^\phi,\; r = \gamma^\phi$ subject to $\alpha \cdot \beta^2 \cdot \gamma^2 \approx 2$ |

> [!NOTE]
> The lecture slide diagram displays relative milestones along the progression line; in computer vision literature, AlexNet (2012), VGG-16 (2014), Inception-v1 (2014), ResNet-50 (2015), Xception (2016), ResNeXt (2017), and EfficientNet (2019) mark the canonical ImageNet publication dates.

### 1.2 Spatial Pyramid Pooling (`SPP`) for Custom Heads

Standard classifiers collapse spatial feature maps $\mathbf{F} \in \mathbb{R}^{B \times C \times H_f \times W_f}$ via a single `AdaptiveAvgPool2d((1, 1))`, producing a vector of length $C$. In `custom_timm_model.ipynb`, **Spatial Pyramid Pooling** instead pools across multiple spatial grid levels $P \in \{4, 2, 1\}$ and concatenates the flattened grids:

$$
D_{\mathrm{SPP}} = C \sum_{p \in \{4, 2, 1\}} p^2 = C \cdot (16 + 4 + 1) = 21 C.
$$

For `efficientnet_b0` ($C = 1280$), $21 \times 1280 = 26{,}880$ features enter the custom `ClassBlock` (`Linear -> BatchNorm1d -> Dropout -> Linear`), matching `ClassBlock(26880, num_class, ...)` in the notebook. For any spatial map of height $H_f$ and width $W_f$ and target bin count $n \in \{4, 2, 1\}$, the pooling kernel size and padding are:

$$
k_h = \left\lceil \frac{H_f}{n} \right\rceil, \qquad \mathrm{pad}_h = \left\lfloor \frac{k_h \cdot n - H_f + 1}{2} \right\rfloor.
$$

### 1.3 Classification Modeling Ecosystems

| Framework | Maintainer | Core Strengths | Typical Use Cases |
| :--- | :--- | :--- | :--- |
| **`timm` (`pytorch-image-models`)** | Hugging Face / Ross Wightman | 1,000+ pretrained PyTorch models (`ResNet`, `EfficientNet`, `ConvNeXt`, `ViT`, `Swin`), clean `create_model` & `forward_features` APIs, reproducible training scripts | Transfer learning, custom PyTorch backbones, research & Kaggle prototyping |
| **`PaddleClas`** | Baidu PaddlePaddle | Industrial recognition suites (PP-HGNet, PP-LCNet), fine-grained classification (e.g., 104-class flower recognition at `0.9788` Recall@1), pedestrian attribute recognition, logo & product retrieval | Production classification, metric-learning retrieval, edge deployment |
| **`mmpretrain`** (`mmclassification` + `mmselfsup`) | OpenMMLab | Config-driven training combining supervised classification and self-supervised pretraining (MAE, SimMIM, MoCo, SwAV) | Unified self-supervised pretraining + downstream visual benchmarks |

---

## 2. Object Detection: Two-Stage, Single-Stage & YOLO Evolution

Object detection jointly predicts a set of bounding boxes $\{\mathbf{b}_i\}_{i=1}^N$, class labels $\{c_i\}_{i=1}^N$, and confidence scores $\{s_i\}_{i=1}^N$.

### 2.1 Detector Families: Two-Stage vs. Single-Stage

1. **Two-Stage (Proposal-Based) Detectors:**
   - **R-CNN (2013) $\to$ SPP-Net (ECCV'14) $\to$ Fast R-CNN (ICCV'15):** Replaced per-proposal CNN passes with shared convolutional feature maps and **RoI Pooling**.
   - **Faster R-CNN (NIPS'15):** Introduced the **Region Proposal Network (RPN)** for end-to-end differentiable proposals, followed by **OHEM** (online hard example mining, CVPR'16) and **R-FCN** (position-sensitive score maps, NIPS'16).
   - **Feature Pyramid Network (FPN, CVPR'17):** Built top-down lateral multi-scale feature pyramids so small and large objects are detected at appropriate resolutions.
   - **Mask R-CNN (ICCV'17):** Added **RoIAlign** (bilinear interpolation eliminating quantization error) and a parallel mask branch for **instance segmentation**.
   - **Cascade R-CNN (CVPR'18):** Chained sequential detection heads at increasing IoU thresholds ($\tau \in \{0.5, 0.6, 0.7\}$) to refine high-precision localization.

2. **Single-Stage & Anchor-Free Detectors:**
   - **OverFeat (ICLR'14) $\to$ MultiBox (CVPR'14) $\to$ YOLO v1 (CVPR'16) $\to$ SSD (ECCV'16):** Unified localization and classification into a single dense forward pass without an RPN.
   - **RetinaNet (ICCV'17):** Solved foreground-background class imbalance in dense detectors via **Focal Loss**:
     $$
     \mathrm{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t), \qquad \gamma \ge 0.
     $$
     When an easy background anchor has $p_t = 0.99$ and $\gamma = 2$, the modulating factor $(1 - p_t)^2 = 10^{-4}$ down-weights its loss contribution by four orders of magnitude, focusing gradient updates on hard foreground examples.
   - **Anchor-Free & Keypoint Detectors:** **CornerNet (ECCV'18)** predicts paired top-left and bottom-right corners; **M2Det (AAAI'19)** constructs multi-level feature pyramids.

### 2.2 Evolution of the YOLO Family (2016–2023)

| Release | Date | Creators / Authors | Key Milestone |
| :--- | :---: | :--- | :--- |
| **YOLO (v1)** | Jun 2016 | J. Redmon et al. | Unified $S \times S$ grid single-pass real-time detector |
| **YOLOv2** | Jul 2017 | J. Redmon et al. | Anchor boxes, batch normalization, Darknet-19, multi-scale training |
| **YOLOv3** | Apr 2018 | J. Redmon & A. Farhadi | Darknet-53 + 3-scale FPN-style predictions |
| **YOLOv4** | Apr 2020 | A. Bochkovskiy, C.-Y. Wang, H.-Y. Liao | CSPDarknet53, Mosaic augmentation, CIoU loss, Mish activation |
| **YOLOv5** | Jun 2020 | Glenn Jocher (Ultralytics) | PyTorch implementation, auto-anchor, streamlined deployment |
| **PP-YOLO / PP-YOLOv2** | Jul 2020 / Apr 2021 | Baidu researchers | Practical PaddlePaddle enhancements (CoordConv, DropBlock, IoU-aware loss) |
| **Scaled-YOLOv4** | Nov 2020 | A. Bochkovskiy et al. | Model scaling up/down via CSP design |
| **YOLOR** | May 2021 | C.-Y. Wang, I.-H. Yeh, H.-Y. Liao | Implicit + explicit knowledge unified representation |
| **YOLOX** | Jul 2021 | Megvii Technology | Anchor-free decoupled head + SimOTA label assignment |
| **PP-YOLOE** | Mar 2022 | Baidu researchers | Anchor-free Task Alignment Learning (TAL) + CSPRepResNet |
| **YOLOv6** | Jun 2022 | Meituan Vision AI | RepVGG-style re-parameterizable backbone for industrial latency |
| **YOLOv7** | Jul 2022 | C.-Y. Wang, A. Bochkovskiy, H.-Y. Liao | E-ELAN, trainable bag-of-freebies |
| **DAMO-YOLO** | Nov 2022 | Alibaba Group | MAE-NAS backbones, Efficient RepGFPN, ZeroHead |
| **YOLOv8** | Jan 2023 | Ultralytics | C2f backbone/neck, anchor-free decoupled head, CIoU + DFL |
| **YOLO-NAS** | May 2023 | Deci AI | Neural architecture search optimized for quantization (INT8) |

### 2.3 Coordinate Parameterization: YOLO to Detectron2 (`XYXY_ABS`)

In `pipeline_Detectron2.ipynb`, labels are stored in normalized YOLO format $(c, x_c^{\mathrm{norm}}, y_c^{\mathrm{norm}}, w^{\mathrm{norm}}, h^{\mathrm{norm}})$ and converted into Detectron2's absolute bounding boxes and 4-corner polygon masks for an image of width $W$ and height $H$:

$$
w = \lfloor w^{\mathrm{norm}} W \rfloor, \qquad h = \lfloor h^{\mathrm{norm}} H \rfloor,
$$

$$
x_{\min} = \left\lfloor x_c^{\mathrm{norm}} W - \frac{w}{2} \right\rfloor, \qquad y_{\min} = \left\lfloor y_c^{\mathrm{norm}} H - \frac{h}{2} \right\rfloor, \qquad x_{\max} = x_{\min} + w, \qquad y_{\max} = y_{\min} + h.
$$

The polygon mask is then serialized as $[x_{\min}, y_{\min}, x_{\max}, y_{\min}, x_{\max}, y_{\max}, x_{\min}, y_{\max}]$ alongside `BoxMode.XYXY_ABS`.

### 2.4 Object Detection Frameworks Compared

| Framework | Maintainer | Architecture Scope | Notable Pipeline Components |
| :--- | :--- | :--- | :--- |
| **`Detectron2`** | Meta AI Research | Faster R-CNN, Mask R-CNN, RetinaNet, Keypoint R-CNN, Panoptic FPN | `get_cfg()`, `model_zoo`, `DatasetCatalog`, `MetadataCatalog`, `DefaultTrainer`, `COCOEvaluator`, `DefaultPredictor` |
| **`MMDetection`** | OpenMMLab | 200+ detection, instance segmentation, panoptic, and oriented-box configs | Modular registry (`backbone`, `neck`, `bbox_head`), unified config inheritance |
| **`PaddleDetection`** | Baidu PaddlePaddle | PP-YOLOE, PicoDet, FairMOT tracking, oriented aerial detection, 3D & pose | End-to-end industrial deployment, TensorRT/ONNX export, crowd & traffic suites |

---

## 3. Optical Character Recognition (OCR): End-to-End Pipelines & Models

Modern OCR decomposes document and scene-text understanding into four sequential stages: **Text Detection**, **Text Super-Resolution** (optional for degraded crops), **Text Recognition**, and **Key Information Extraction / Layout Analysis**.

### 3.1 Stage 1 — Scene Text Detection

Text detection localizes arbitrary-orientation or curved text regions as polygons or bounding boxes. In PaddleOCR, each box is represented by 4 counter-clockwise vertices $[(x_0, y_0), (x_1, y_1), (x_2, y_2), (x_3, y_3)]$, and unannotated/illegible regions carry `"transcription": "###"` so the trainer masks them from loss computation.

**Lecture Text Detection Benchmark (ICDAR / Scene Text):**

| Model | Backbone | Precision | Recall | Hmean ($F_1$) | Core Mechanism |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **EAST** | `ResNet50_vd` | 88.71% | 81.36% | 84.88% | Single-stage rotated box / quadrangle predictor |
| **EAST** | `MobileNetV3` | 78.20% | 79.10% | 78.65% | Lightweight mobile EAST variant |
| **DB** | `ResNet50_vd` | 86.41% | 78.72% | 82.38% | **Differentiable Binarization** learns adaptive per-pixel thresholds |
| **DB** | `MobileNetV3` | 77.29% | 73.08% | 75.12% | Lightweight DB detector |
| **SAST** | `ResNet50_vd` | **91.39%** | **83.77%** | **87.42%** | Single-Shot Arbitrarily-Shaped Text detector with context-attended multi-task learning |
| **PSE** | `ResNet50_vd` | 85.81% | 79.53% | 82.55% | Progressive Scale Expansion separates closely spaced curved text |
| **PSE** | `MobileNetV3` | 82.20% | 70.48% | 75.89% | Lightweight PSENet variant |
| **DB++** | `ResNet50` | 90.89% | 82.66% | 86.58% | Adaptive Scale Fusion (ASF) + Differentiable Binarization |

Here **Hmean** is the harmonic mean of Precision $P$ and Recall $R$:

$$
\mathrm{Hmean} = \frac{2 P R}{P + R}.
$$

### 3.2 Stage 2 — Text Recognition

Text recognition transcribes each cropped text-line image $\mathbf{I}_{\mathrm{crop}} \in \mathbb{R}^{H \times W \times C}$ into a sequence of characters $\mathbf{y} = (y_1, \dots, y_T)$ from a language dictionary (e.g., `ppocr/utils/dict/vi_vietnam.txt` for diacritic-rich Vietnamese text). Two primary decoding paradigms dominate:

1. **CTC (Connectionist Temporal Classification):** Aligns frame-level predictions $\mathbf{p}_t$ over $T$ feature columns to target sequence $\mathbf{y}$ by marginalizing over all valid collapse paths $\pi \in \mathcal{B}^{-1}(\mathbf{y})$ (inserting blanks $\epsilon$ and merging repeats):
   $$
   P(\mathbf{y} \mid \mathbf{X}) = \sum_{\pi \in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} p_t(\pi_t \mid \mathbf{X}).
   $$
2. **Attention / Semantic-Fusion Decoders:** Predict characters auto-regressively or iteratively while fusing visual alignment with linguistic context (e.g., **SRN** combines a Backbone, **Parallel Visual Attention Module (PVAM)**, **Global Semantic Reasoning Module (GSRM)**, and **Visual-Semantic Fusion Decoder (VSFD)**; **ABINet** enforces autonomous bidirectional language modeling).

**Lecture Text Recognition Benchmarks:**

| Model | Backbone | Avg Accuracy | Module / Config Tag | Architectural Family |
| :--- | :--- | :---: | :--- | :--- |
| **Rosetta** | `Resnet34_vd` | 79.11% | `rec_r34_vd_none_none_ctc` | CNN + CTC |
| **Rosetta** | `MobileNetV3` | 75.80% | `rec_mv3_none_none_ctc` | Lightweight CNN + CTC |
| **CRNN** | `Resnet34_vd` | 81.04% | `rec_r34_vd_none_bilstm_ctc` | CNN + BiLSTM + CTC |
| **CRNN** | `MobileNetV3` | 77.95% | `rec_mv3_none_bilstm_ctc` | Lightweight CRNN |
| **StarNet** | `Resnet34_vd` | 82.85% | `rec_r34_vd_tps_bilstm_ctc` | TPS rectification + BiLSTM + CTC |
| **StarNet** | `MobileNetV3` | 79.28% | `rec_mv3_tps_bilstm_ctc` | Lightweight StarNet |
| **RARE** | `Resnet34_vd` | 83.98% | `rec_r34_vd_tps_bilstm_att` | TPS + BiLSTM + Attention |
| **RARE** | `MobileNetV3` | 81.76% | `rec_mv3_tps_bilstm_att` | Lightweight RARE |
| **SRN** | `Resnet50_vd_fpn` | 86.31% | `rec_r50fpn_vd_none_srn` | PVAM + GSRM + VSFD |
| **NRTR** | `NRTR_MTB` | 84.21% | `rec_mtb_nrtr` | Transformer encoder-decoder |
| **SAR** | `Resnet31` | 87.20% | `rec_r31_sar` | 2D Attention recognizer |
| **SEED** | `Aster_Resnet` | 85.35% | `rec_resnet_stn_bilstm_att` | Semantics-enhanced STN + Attention |
| **SVTR** | `SVTR-Tiny` | 89.25% | `rec_svtr_tiny_none_ctc_en` | Single visual transformer + CTC |
| **ViTSTR** | `ViTSTR` | 79.82% | `rec_vitstr_none_ce` | Pure Vision Transformer + CE |
| **ABINet** | `Resnet45` | **90.75%** | `rec_r45_abinet` | Autonomous bidirectional iterative refinement |
| **VisionLAN** | `Resnet45` | 90.30% | `rec_r45_visionlan` | Visual-language masking alignment |
| **SPIN** | `ResNet32` | 90.00% | `rec_r32_gaspin_bilstm_att` | Structure-preserving inner-offset network |
| **RobustScanner** | `ResNet31` | 87.77% | `rec_r31_robustscanner` | Contextless position enhancement |
| **RFL** | `ResNetRFL` | 88.63% | `rec_resnet_rfl_att` | Reciprocal feature learning |

### 3.3 Stage 3 — Text Super-Resolution Algorithms

When scene text crops are blurry or low-resolution, super-resolution upsamples the crop prior to recognition, evaluated via **Peak Signal-to-Noise Ratio (PSNR)** and **Structural Similarity Index (SSIM)**:

| Model | Backbone | PSNR Avg | SSIM Avg | Config |
| :--- | :--- | :---: | :---: | :--- |
| **Text Gestalt** | `tsrn` | 19.28 | 0.6560 | `configs/sr/sr_tsrn_transformer_strock.yml` |
| **Text Telescope** | `tbsrn` | **21.56** | **0.7411** | `configs/sr/sr_telescope.yml` |

### 3.4 Stage 4 — Key Information Extraction (KIE) & Document Layout Analysis

Beyond raw string transcription, document AI systems classify structural regions (**Layout Analysis**: *Text, Table, Title, Figure*) and extract structured key-value entities (**Semantic Entity Recognition — SER**) and links between keys and values (**Relation Extraction — RE**) by fusing 2D spatial layout coordinates with multimodal text embeddings:

| Model | Backbone | Task | Config | Hmean |
| :--- | :--- | :---: | :--- | :---: |
| **VI-LayoutXLM** | `VI-LayoutXLM-base` | SER | `ser_vi_layoutxlm_xfund_zh_udml.yml` | **93.19%** |
| **LayoutXLM** | `LayoutXLM-base` | SER | `ser_layoutxlm_xfund_zh.yml` | 90.38% |
| **LayoutLM** | `LayoutLM-base` | SER | `ser_layoutlm_xfund_zh.yml` | 77.31% |
| **LayoutLMv2** | `LayoutLMv2-base` | SER | `ser_layoutlmv2_xfund_zh.yml` | 85.44% |
| **VI-LayoutXLM** | `VI-LayoutXLM-base` | RE | `re_vi_layoutxlm_xfund_zh_udml.yml` | **83.92%** |
| **LayoutXLM** | `LayoutXLM-base` | RE | `re_layoutxlm_xfund_zh.yml` | 74.83% |
| **LayoutLMv2** | `LayoutLMv2-base` | RE | `re_layoutlmv2_xfund_zh.yml` | 67.77% |

---

## 4. Practical Engineering Checklist

1. **Match Framework Dependencies Carefully:** OpenMMLab packages (`mmcv-full`, `mmdet`, `mmocr`) and `Detectron2` require exact alignment across Python, PyTorch, and CUDA versions; always verify versions before compiling custom CUDA extensions.
2. **Audit Coordinate Conventions Before Training or Cropping:**
   - **YOLO:** normalized $(x_c, y_c, w, h) \in [0, 1]^4$ relative to image width $W$ and height $H$.
   - **Detectron2 / Pascal VOC (`XYXY_ABS`):** absolute pixel coordinates $[x_{\min}, y_{\min}, x_{\max}, y_{\max}]$.
   - **MMOCR / PaddleOCR Polygons:** flat 8-element list `[x0, y0, x1, y1, x2, y2, x3, y3]` or 4 nested `[x, y]` pairs; NumPy slices index `[ymin:ymax, xmin:xmax]`.
3. **Align `NUM_CLASSES` with Dataset Labels:** In `pipeline_Detectron2.ipynb`, setting `NUM_CLASSES = 7` on a 5-class vehicle dataset causes label/head mismatch; always keep `cfg.MODEL.ROI_HEADS.NUM_CLASSES == len(classes)`.
4. **Use Relative Local Paths & Portable Visualization:** Avoid `google.colab.patches.cv2_imshow` and `/content/drive/...` mounts; load datasets from `../data/` and display BGR images in Matplotlib via `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`.

---

## References

- **timm (`pytorch-image-models`):** <https://github.com/huggingface/pytorch-image-models>
- **PaddleClas:** <https://github.com/PaddlePaddle/PaddleClas>
- **MMPreTrain:** <https://github.com/open-mmlab/mmpretrain>
- **Detectron2:** <https://github.com/facebookresearch/detectron2>
- **MMDetection:** <https://github.com/open-mmlab/mmdetection>
- **PaddleDetection:** <https://github.com/PaddlePaddle/PaddleDetection>
- **MMOCR:** <https://github.com/open-mmlab/mmocr>
- **PaddleOCR:** <https://github.com/PaddlePaddle/PaddleOCR>
- **Focal Loss for Dense Object Detection (RetinaNet):** Lin et al., ICCV 2017.
- **Spatial Pyramid Pooling in Deep Convolutional Networks:** He et al., ECCV 2014 / TPAMI 2015.
