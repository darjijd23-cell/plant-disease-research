# OpenAI COCO leaf-crop one-vs-rest evaluation

- Planned test crops: 500
- Successfully scored: 500
- Unscored: 0
- Labeled support crops per prompt: 21
- Confidence threshold: 0.70
- Run complete: True

## Overall metrics

- Top-1 crop accuracy: 38.800%
- Exact-match accuracy across all four thresholded labels: 29.600%
- Labelwise accuracy across four one-vs-rest decisions: 71.500%
- Macro precision / recall / F1: 44.254% / 29.600% / 30.927%

## Per-category metrics

| Category | Positive N | Negative N | Accuracy | Precision | Recall | F1 | Specificity | TP/TN/FP/FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Black rot | 125 | 375 | 74.400% | 41.176% | 5.600% | 9.859% | 97.333% | 7/365/10/118 |
| Esca | 125 | 375 | 77.000% | 61.364% | 21.600% | 31.953% | 95.467% | 27/358/17/98 |
| Powdery mildew | 125 | 375 | 68.000% | 39.264% | 51.200% | 44.444% | 73.600% | 64/276/99/61 |
| Healthy leaf instance | 125 | 375 | 66.600% | 35.211% | 40.000% | 37.453% | 75.467% | 50/283/92/75 |

Categories are evaluated one-vs-rest using COCO crop annotations as reference labels. This is in-context prompting, not model-weight fine-tuning. Crops are one annotated bounding-box instance each; localization accuracy and COCO mAP are not evaluated.
