# Session Data & Annotation Schemas (`2026-12-06-modeling-for-computer-vision`)

This directory documents the dataset schemas and provides lightweight, self-contained annotation fixtures used across the notebooks in [Modeling for Computer Vision](../README.md). Large raw image archives are **not** committed to Git; instead, every schema is specified below along with offline sample fixtures so geometry and label-conversion pipelines run locally without external downloads.

---

## 1. Local Fixtures Included in `data/`

| File | Format | Purpose | Used In |
| :--- | :--- | :--- | :--- |
| `sample_vehicle_yolo.txt` | Space-delimited YOLO labels | Demonstrates normalized `(class_id, xc, yc, w, h)` to Detectron2 `XYXY_ABS` and polygon conversion | [03 · Detectron2 Pipeline](../notebooks/03_detectron2_instance_segmentation_pipeline.ipynb) |
| `sample_prescription_label.json` | JSON bounding-box annotations | Demonstrates converting axis-aligned `[x1, y1, x2, y2]` prescription OCR labels into PaddleOCR 4-point detection transcripts | [05 · PaddleOCR SAST & SRN](../notebooks/05_paddleocr_sast_srn_vietnamese_ocr.ipynb) |

---

## 2. External Dataset Schemas Referenced in Notebooks

### 2.1 Classification Datasets (`timm` & `OOD-CV`)

1. **`small_dog_cat_dataset` (ImageFolder Layout):**
   Standard directory-per-class structure consumed by `timm`'s `train.py`:

   ```text
   data/small_dog_cat_dataset/
   ├── train/
   │   ├── cat/*.jpg
   │   └── dog/*.jpg
   └── val/
       ├── cat/*.jpg
       └── dog/*.jpg
   ```

2. **`OOD-CV-cls-2023` (CSV + Subdirectory Layout):**
   Used by `OODDataset` in Notebook 02.

   | Column / Field | Type | Description |
   | :--- | :--- | :--- |
   | `Imgs` | `str` | Image filename relative to `<root_dir>/Images/<labels>/` |
   | `labels` | `str` | Human-readable category name mapped to zero-indexed integer ID |

### 2.2 Object Detection Dataset (`vehicle_data` — YOLO to Detectron2)

- **Source format (`.txt`):** One bounding box per line:

  ```text
  <class_id> <x_center_norm> <y_center_norm> <width_norm> <height_norm>
  ```

  All spatial values lie in $[0, 1]$ normalized by image width $W$ and height $H$.

- **Target Detectron2 `DatasetCatalog` record schema (`.json`):**

  | Key | Type | Description |
  | :--- | :--- | :--- |
  | `file_name` | `str` | Relative path to the image file |
  | `image_id` | `int` | Unique integer identifier |
  | `height`, `width` | `int` | Image dimensions in pixels |
  | `annotations` | `list[dict]` | List of objects with `bbox: [xmin, ymin, xmax, ymax]`, `bbox_mode: BoxMode.XYXY_ABS`, `segmentation: [[x0, y0, ...]]`, `category_id: int`, `iscrowd: 0` |

### 2.3 OCR Datasets (`MMOCR` & `PaddleOCR`)

1. **MMOCR Export JSON (`out_<image>.json`):**

   | Key | Type | Description |
   | :--- | :--- | :--- |
   | `result` | `list[dict]` | Detected text instances containing `box` (flat 8-element polygon `[x0, y0, x1, y1, x2, y2, x3, y3]`), `box_score`, `text`, and `text_score` |

2. **PaddleOCR Text Detection Format (`train_label.txt`):**
   Tab-separated lines mapping each image filename to a JSON array of counter-clockwise 4-point polygons starting from the top-left (or bottom-left depending on convention) corner:

   ```text
   <image_name>	[{"transcription": "<text>", "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]}, ...]
   ```

   Boxes with `"transcription": "###"` indicate illegible ("do not care") text regions skipped during training.

3. **PaddleOCR Text Recognition Format (`rec_gt.txt`):**
   Tab-separated lines pairing cropped word/line image paths with ground-truth Unicode strings:

   ```text
   crop_images/word_001.png	Paracetamol 500mg
   ```

4. **Prescription KIE/OCR Source Schema (`sample_prescription_label.json`):**

   | Field | Type | Description |
   | :--- | :--- | :--- |
   | `id` | `int` | Sequential entity index |
   | `text` | `str` | Transcribed text span |
   | `label` | `str` | Semantic entity tag (`drugname`, `quantity`, `usage`, `diagnose`, `date`, `other`) |
   | `box` | `list[int]` | Axis-aligned bounding box `[xmin, ymin, xmax, ymax]` in pixel coordinates |

---

## 3. External Archive Reference

- Course dataset archive mirror (external download; not stored in Git): `https://drive.google.com/drive/folders/1kju8xQsH7HXQuTtl-NTDfcQc2udTqzSK?usp=sharing`
