# Datasets

Dataset image files are not stored in this repository. The PlantVillage image dataset is several gigabytes, and the COCO export plus derived crops are kept outside Git to avoid duplicating large image collections.

## PlantVillage

Download/extract PlantVillage separately. Set `PLANTVILLAGE_DATASET` to the folder that directly contains class folders such as `Grape___Black_rot`, `Grape___Esca`, and `Grape___healthy`. Some scripts also accept `--dataset`.

## Real grape COCO export

Obtain the Roboflow COCO export `grape-disease-sam3-Nov 2026 Vz 2.v1i.coco` separately, preserving `train/` and `valid/` and each `_annotations.coco.json`. Set `GRAPE_COCO_DATASET` or pass `--dataset`. The crop evaluator also needs generated crops; run `crop_coco_by_category.py` with an output directory outside the source dataset, then set `GRAPE_COCO_CROPS`.

## Reproducibility note

Saved manifests and prediction files are included; local absolute paths were normalized to repository-relative dataset placeholders. Dataset annotation categories provide reference labels in the COCO experiments and were not independently expert-verified. Check the dataset provider's terms before redistributing downloaded images.
