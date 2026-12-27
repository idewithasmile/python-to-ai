# Session Datasets & Assets

Local image patches, synthetic scene/template images, and rectified stereo pairs used by the notebooks in this session.

| File | Description | Used In |
| :--- | :--- | :--- |
| `images/patch1.png` – `patch4.png` | Four small traffic-sign image patches for pairwise Pearson correlation and brightness/contrast invariance checks | `02_patch_and_template_matching.ipynb` |
| `scene.png` | Clean synthetic UI/geometric canvas ($480 \times 360$ RGB) containing a distinctive landmark badge and distractor shapes | `02_patch_and_template_matching.ipynb` |
| `template.png` | Cropped landmark badge ($106 \times 66$ RGB) matched against `scene.png` via `cv2.TM_CCOEFF_NORMED` | `02_patch_and_template_matching.ipynb` |
| `stereo_left.png` | Rectified synthetic textured left stereo image ($96 \times 128$ grayscale) with a foreground region at disparity $d = 8$ and background at $d = 2$ | `03_stereo_matching_cosine_vs_correlation.ipynb` |
| `stereo_right.png` | Corresponding right stereo image transformed by affine illumination ($0.85 \cdot I + 30$) to compare AD/SAD, Cosine, and Correlation costs | `03_stereo_matching_cosine_vs_correlation.ipynb` |
