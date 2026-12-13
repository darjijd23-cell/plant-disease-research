# Plant Disease Vision Experiments

This repository contains code and saved outputs from the PlantVillage and real-grape COCO experiments: OpenAI vision prompting, Gemini-labeled historical runs, Hugging Face zero-shot evaluation, few-shot reference prompting, and supervised ResNet-18. It is an experimental research record, not a validated agricultural diagnostic product.

## Latest COCO crop one-vs-rest run

The latest run used 21 COCO-labeled crop references and 500 balanced test crops from 500 distinct source images. It reported 38.8% top-1 accuracy, 29.6% exact-match accuracy, 71.5% labelwise accuracy, and 30.9% macro F1 at threshold 0.70. Black rot recall was 5.6%. Per-class metrics, predictions, manifests, threshold curves, and confusion matrices are in `experiment_results_openai_grape_coco_crops_ovr_500/`.

The dataset on disk had 679 images in `train` and 21 in `valid`: reference crops came from `valid`, and test crops were selected from distinct `train` images. The test sample was balanced at 125 crops per category, so its proportions do not represent natural prevalence. Labels came from COCO boxes; the evaluator classifies pre-cropped instances and does not measure localization or COCO mAP. The 21 labeled images are in-context prompt examples; model weights were not fine-tuned.

## Repository contents

- Evaluation and training scripts in the repository root.
- Non-empty `experiment_results_*` folders with prediction CSVs, manifests, metrics, plots, and ResNet checkpoints; see [EXPERIMENT_INDEX.md](EXPERIMENT_INDEX.md).
- Fixed split manifests, paper and presentation assets, the final research paper, and the latest saved slide deck.
- Dataset usage and setup notes in [DATASETS.md](DATASETS.md).

The included presentation is the latest saved deck from before the 500-crop COCO run; the final research paper and experiment outputs include that newer result.

The birthday game, ride application, temporary checks, API secrets, and full raw image datasets are excluded. A selected PlantVillage image subset is represented by its manifest only; source images are not duplicated here.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your own `OPENAI_API_KEY` to `.env` for OpenAI evaluations. Never commit `.env`. For CPU/GPU-specific PyTorch installation, use the instructions for the target machine.

Set `PLANTVILLAGE_DATASET`, `GRAPE_COCO_DATASET`, and `GRAPE_COCO_CROPS` for local data paths, or use each script's `--help` options. Example for the saved COCO crop evaluation:

```powershell
python evaluate_openai_grape_coco_crops_ovr.py --images 500 --references 21 --seed 42
```

The run uses one API request per test crop and includes all 21 support crops in every request.

## Important interpretation notes

Accuracy alone can obscure weak detection. In the latest crop run, Black rot accuracy was 74.4% but recall was 5.6% (7 true positives of 125), with F1 9.9%. Review per-category precision/recall/F1 and confusion matrices. The dataset labels and custom split limit claims about real-world performance.

Historical filenames preserve the state of the original experiment scripts. In particular, `gemini_plant_eval.py` is a legacy filename and should not be assumed to identify the provider for every historical output; consult the manuscript and output metadata.
