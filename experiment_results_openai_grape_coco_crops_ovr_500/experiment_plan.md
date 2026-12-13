# COCO leaf-crop one-vs-rest experiment plan

## Dataset split and crops

The folders on disk contain 679 source images under `train` and 21 under `valid` (the folder names/counts in the request were reversed). `crop_coco_by_category.py` was run with a 10% bounding-box margin. It produced 17,049 train crops and 526 valid crops: train counts were 1,158 Black rot, 892 Esca, 899 Powdery mildew, and 14,100 healthy; valid counts were 16, 5, 78, and 427, respectively.

## Prepared evaluation split

- **References:** 21 annotated leaf crops, one from each of the 21 `valid` source images. Categories: 3 Esca, 6 Black rot, 5 Powdery mildew, and 7 healthy. Esca support is limited to three because only three validation source images carry an Esca annotation.
- **Test:** 500 annotated leaf crops, one crop from each of 500 distinct `train` source images. It is class-balanced: 125 crops per category.
- Support crops and test crops come from separate source folders; no source images overlap.
- This is a custom holdout from the partition named `train`, not a 500-image official validation set. It is crop-level classification; COCO annotation categories serve as reference labels.

## Prediction method

Each API request will include all 21 labeled reference crops plus one test crop. The model will return confidence for each of the four categories. Each category is then evaluated one-vs-rest at the fixed 0.70 threshold. The model's weights are **not fine-tuned**; the 21 crops are in-context reference examples. The cropper uses COCO boxes to make the input crops; predictions and metrics evaluate the crop category, not bounding-box localization or COCO mAP.

The 21 reference examples are not balanced: the valid set only has three distinct Esca-positive source images. The 500-crop test is deliberately balanced, so its metrics do not represent natural disease prevalence. Labels are taken from COCO annotations and have not been independently expert-verified.

## API status

All 500 crop predictions completed successfully with no parse/API errors. Run metadata, all per-image outputs, confusion matrices, class metrics, and threshold plots are saved in this folder.

At threshold 0.70, top-1 accuracy was 38.8%, exact-match accuracy 29.6%, labelwise accuracy 71.5%, and macro F1 was 30.9%. See the experiment summary and per-class metrics CSV for class-level results.

This is an in-context evaluation: the 21 support crops were provided in each request; model weights were not fine-tuned. The 500 test crops are intentionally class-balanced and sampled from 500 distinct images in the dataset's train partition. COCO box labels are the reference categories.
