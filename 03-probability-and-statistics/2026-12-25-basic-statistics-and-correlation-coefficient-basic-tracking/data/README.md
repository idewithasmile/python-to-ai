# Session Datasets & Assets

Local images, texture crops, template-matching patches, and Haar cascade classifier weights used by the notebooks in this session.

| File | Description | Used In |
| :--- | :--- | :--- |
| `mrbean.jpg` | Color portrait sample image | `01_central_limit_theorem.ipynb`, `02_mean_filtering.ipynb`, `04_median_filtering.ipynb` |
| `mrbean_noise.jpg` | Sample portrait corrupted with salt-and-pepper noise | `04_median_filtering.ipynb` |
| `haarcascade_frontalface_default.xml` | Pretrained OpenCV Haar-feature cascade XML for frontal face detection | `02_mean_filtering.ipynb`, `03_mean_face_blur_demo.ipynb` |
| `img.jpg` | Natural scene image for local standard-deviation texture mapping | `05_standard_deviation_texture_and_edges.ipynb` |
| `region1.jpg` | Sample cropped image region for spread/texture inspection | `05_standard_deviation_texture_and_edges.ipynb` |
| `view1.png` | Reference scene image for template-matching / correlation demonstrations | `06_ncc_template_matching.ipynb` |
| `images/patch1.png` – `patch4.png` | Four small image patches for pairwise Pearson correlation comparison | `06_ncc_template_matching.ipynb` |
