# OpenAI real grape COCO experiment — results summary

- **Model:** `gpt-5.6-terra`
- **Dataset:** `datasets/grape-disease-sam3-Nov 2026 Vz 2.v1i.coco`
- **Split:** `valid`; 20 images evaluated from a 21-image validation split.
- **Selection:** All disease-positive validation images retained; omitted one seeded healthy-only image (color_1784752220470781261_png.rf.baa1486ffdf40174c69faededbf0a080.jpg).
- **Labels:** image-level presence from COCO instance annotations. Categories can co-occur in one image.
- **Decision threshold:** 0.70 applied to the model-reported confidence (not calibrated).
- **API calls:** one per image; parse/API errors: 0.

## Aggregate multi-label metrics

- Labelwise accuracy: 0.650
- Exact-match accuracy: 0.200
- Hamming loss: 0.350
- Micro precision / recall / F1: 0.850 / 0.405 / 0.548
- Macro precision / recall / F1: 0.406 / 0.275 / 0.326

## Per-category metrics

| Category | Positive N | Negative N | Accuracy | Precision | Recall | F1 | Specificity | TP/TN/FP/FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Black rot | 9 | 11 | 0.550 | 0.000 | 0.000 | 0.000 | 1.000 | 0/11/0/9 |
| Esca | 3 | 17 | 0.850 | 0.000 | 0.000 | 0.000 | 1.000 | 0/17/0/3 |
| Powdery mildew | 10 | 10 | 0.600 | 0.625 | 0.500 | 0.556 | 0.700 | 5/7/3/5 |
| Healthy leaf instance | 20 | 0 | 0.600 | 1.000 | 0.600 | 0.750 | N/A | 12/0/0/8 |

Healthy has 20 positive labels and no negative examples in this selected sample, so its specificity is undefined. COCO healthy annotations represent healthy leaf instances and can coexist with disease annotations; they do not mean the entire image is disease-free. The OpenAI model performed image-level multilabel recognition and did not output bounding boxes. These results are **not** COCO object-detection mAP.

## Files

- `test_manifest.csv`: selected files and ground-truth multi-labels
- `openai_real_grape_predictions.csv`: raw response, confidence, evidence, and per-image labels
- `per_class_metrics.csv`, `aggregate_metrics.json`: metrics
- `confusion_matrix.csv`, `confusion_matrices.png`: per-label confusion counts/figure
- `per_class_metrics.png`: metrics graph
- `threshold_metrics.csv`, `threshold_graph.png`: threshold sweep
- `dataset_summary.json`: annotation and sampling details
