# OpenAI few-shot real grape COCO experiment ? partial results

- **Model:** `gpt-5.6-terra`
- **Source:** COCO grape dataset, `train` partition; validation contains only 21 images.
- **Method:** Five unique labeled support images, each included in every query. This is in-context few-shot prompting; no model weight fine-tuning.
- **Test sample planned:** 500 seeded images, disjoint from support images.
- **Scored:** 402 images; **unscored:** 98.
- **API calls saved:** 414; failed API/parse calls saved: 12.
- **Reason incomplete:** API returned `credit_balance_exhausted` after 402 successful predictions. Add API credits, then rerun the same command to resume.
- **Threshold:** 0.70 on model-reported, uncalibrated confidence.

## Metrics on the 402 successfully scored images

- Labelwise accuracy: 0.6350
- Exact-match accuracy: 0.1816
- Hamming loss: 0.3650
- Micro precision / recall / F1: 0.9333 / 0.4122 / 0.5718
- Macro precision / recall / F1: 0.8680 / 0.2818 / 0.3420

COCO labels indicate image-level instance presence and can co-occur. The model returns labels, not bounding boxes; these are not object-detection mAP results. Metrics describe only successfully scored images, not the full 500-image planned sample.

## Per-category metrics

| Category | Positive | Negative | Accuracy | Precision | Recall | F1 | Specificity | TP/TN/FP/FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Black rot | 212 | 190 | 0.4826 | 1.0000 | 0.0189 | 0.0370 | 1.0000 | 4/190/0/208 |
| Esca | 124 | 278 | 0.6990 | 0.8000 | 0.0323 | 0.0620 | 0.9964 | 4/277/1/120 |
| Powdery mildew | 215 | 187 | 0.5348 | 0.6750 | 0.2512 | 0.3661 | 0.8610 | 54/161/26/161 |
| Healthy leaf instance | 400 | 2 | 0.8234 | 0.9970 | 0.8250 | 0.9029 | 0.5000 | 330/1/1/70 |

Files in this folder include prediction/test/support manifests, per-category metrics, confusion counts and heatmaps, the class metrics graph, and the threshold graph.
