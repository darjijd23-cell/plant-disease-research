# OpenAI five-shot PlantVillage experiment — 500-image summary

Each query request included five labeled support images per class for its crop. The model weights were not fine-tuned. Support and test images are disjoint within each crop.

- Total test images and API calls: 500
- Correct predictions: 479/500
- Pooled image accuracy: 95.800%
- Mean macro F1 across nine crop-specific classes: 95.033%
- Pooled support-weighted F1: 95.775%
- Parse errors: 0

| Crop | Test N | Support images per request | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Potato | 167 | 15 | 96.407% | 96.424% | 96.403% |
| Peach | 167 | 10 | 98.802% | 98.802% | 98.802% |
| Apple | 166 | 20 | 92.169% | 92.104% | 92.098% |

Class-level metrics, predictions, manifests, and confusion matrices are saved in this folder and in each crop-specific folder. The pooled accuracy is a descriptive summary across three separate crop-specific tasks; it is not one universal classifier across all crops.