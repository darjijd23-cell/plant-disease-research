# Plant Disease Vision Experiments

This repository contains code and saved results for PlantVillage leaf classification and grape disease detection using real COCO-annotated images. It includes OpenAI vision experiments, historical Gemini-labelled results, Hugging Face zero-shot evaluation, and supervised ResNet-18 training. This is a research project, not a validated agricultural diagnostic product.

## Latest COCO crop one-vs-rest result

The latest saved run used 21 labeled COCO crop references and 500 test crops from 500 distinct source images. It reported 38.8% top-1 accuracy, 29.6% exact-match accuracy, 71.5% labelwise accuracy, and 30.9% macro F1 at threshold 0.70. Black rot recall was 5.6%. Full predictions, manifests, per-class metrics, threshold curves, and confusion matrices are in `experiment_results_openai_grape_coco_crops_ovr_500/`.

The 21 reference images came from COCO `valid`; test crops came from distinct images in `train`. The test sample was balanced at 125 crops per category, so its category distribution does not represent disease prevalence in the field. These are in-context visual examples; the OpenAI model weights were not fine-tuned. The evaluator tests classification of cropped COCO instances, not box localization or COCO mAP.

## 1. Install the project

The commands below use Windows PowerShell and Python 3.11.

    git clone https://github.com/darjijd23-cell/plant-disease-research.git
    cd plant-disease-research
    py -3.11 -m venv .venv
    ./.venv/Scripts/Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

If PowerShell blocks virtual-environment activation, run this in the current PowerShell window and activate again:

    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
    ./.venv/Scripts/Activate.ps1

PyTorch and torchvision must be compatible. The requirements install both; for a CUDA build, use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/) to choose packages matching your Windows, Python, and CUDA setup. CPU training works but is slower. The first pretrained ResNet run may download ImageNet weights.

### OpenAI API key

OpenAI evaluation scripts need an API key; ResNet and Hugging Face runs do not.

    Copy-Item .env.example .env
    notepad .env

Replace the example value in `.env` with your key:

    OPENAI_API_KEY=your_real_key_here

The repository ignores `.env`; never commit or share it. The scripts use the model identifier `gpt-5.6-terra` by default, matching the saved experiment configuration. If that model is not enabled for your account, pass `--model YOUR_ENABLED_MODEL_ID` to the command.

## 2. Add the datasets

Image datasets are not in GitHub. Download them separately and check the dataset provider's terms. The `data/` directory is ignored by Git, so keep datasets there or elsewhere on your computer.

Set paths for the current PowerShell session. Change these examples to match where you put your files:

    $env:PLANTVILLAGE_DATASET = "D:\datasets\PlantVillage\raw\color"
    $env:GRAPE_COCO_DATASET = "D:\datasets\grape-disease-sam3-Nov 2026 Vz 2.v1i.coco"
    $env:GRAPE_COCO_CROPS = "D:\datasets\grape-coco-leaf-crops"

PlantVillage should have one folder per class directly under the color directory, for example:

    PlantVillage/raw/color/
      Grape___Black_rot/
      Grape___Esca/
      Grape___Leaf_blight/
      Grape___healthy/
      Potato___Early_blight/
      Potato___Late_blight/
      Potato___healthy/
      ...

The grape ResNet script also recognizes `Grape_abc` as an alias for `Grape___Black_rot`. It still needs the other three grape classes under the dataset path.

The COCO export should preserve its split folders, annotations, and image files. Each image's `file_name` in the annotation JSON must resolve inside its split folder:

    grape-disease-sam3-Nov 2026 Vz 2.v1i.coco/
      train/
        _annotations.coco.json
        image-files-listed-in-the-json
      valid/
        _annotations.coco.json
        image-files-listed-in-the-json

This experiment expects the four categories black rot, esca, powdery mildew, and healthy. The crop evaluator uses the COCO bounding boxes and category IDs as its reference labels.

## 3. PlantVillage experiments

### OpenAI few-shot test: 500 images total across Potato, Peach, and Apple

Each test image is classified in a separate API request with five labeled reference images per class. The 500 test images are divided across three crop-specific experiments: 167 Potato, 167 Peach, and 166 Apple. Model weights are not fine-tuned. Run a plan first; it creates the support and test manifests without API calls:

    python evaluate_openai_potato_fewshot.py --plant potato --dataset "$env:PLANTVILLAGE_DATASET" --output experiment_results_openai_potato_fewshot_500total --support-per-class 5 --test-total 167 --seed 42 --plan-only
    python evaluate_openai_potato_fewshot.py --plant peach --dataset "$env:PLANTVILLAGE_DATASET" --output experiment_results_openai_peach_fewshot_500total --support-per-class 5 --test-total 167 --seed 42 --plan-only
    python evaluate_openai_potato_fewshot.py --plant apple --dataset "$env:PLANTVILLAGE_DATASET" --output experiment_results_openai_apple_fewshot_500total --support-per-class 5 --test-total 166 --seed 42 --plan-only

Run the three experiments by omitting `--plan-only`:

    python evaluate_openai_potato_fewshot.py --plant potato --dataset "$env:PLANTVILLAGE_DATASET" --output experiment_results_openai_potato_fewshot_500total --support-per-class 5 --test-total 167 --seed 42
    python evaluate_openai_potato_fewshot.py --plant peach --dataset "$env:PLANTVILLAGE_DATASET" --output experiment_results_openai_peach_fewshot_500total --support-per-class 5 --test-total 167 --seed 42
    python evaluate_openai_potato_fewshot.py --plant apple --dataset "$env:PLANTVILLAGE_DATASET" --output experiment_results_openai_apple_fewshot_500total --support-per-class 5 --test-total 166 --seed 42

Combine results and create the cross-crop graphs and summary:

    python summarize_openai_fewshot_500total.py

This makes 500 test API requests in total. Support examples are sent with every request. Re-running a command with the same output folder reuses its manifests and resumes saved predictions.

### OpenAI one-vs-rest: grape Black rot

This example samples 50 Black rot images and 50 images from the other grape classes. It makes 100 API requests for this one target disease. First check the sampling plan:

    python evaluate_plantvillage_openai.py --dataset "$env:PLANTVILLAGE_DATASET" --output experiment_results_openai_grape_black_rot --plant Grape --target-class Grape___Black_rot --positive-count 50 --negative-count 50 --seed 42 --dry-run

Run the API evaluation by removing `--dry-run`:

    python evaluate_plantvillage_openai.py --dataset "$env:PLANTVILLAGE_DATASET" --output experiment_results_openai_grape_black_rot --plant Grape --target-class Grape___Black_rot --positive-count 50 --negative-count 50 --seed 42

The output folder contains predictions, a test manifest, confusion matrices, per-class binary metrics, and threshold plots. Other supported target diseases are listed by:

    python evaluate_plantvillage_openai.py --help

### Train and use the grape ResNet-18

Train a four-class grape classifier (Black rot, Esca, Leaf blight, and healthy):

    python train_resnet_plantvillage.py --dataset "$env:PLANTVILLAGE_DATASET" --output experiment_results_resnet_grape --epochs 15 --image-size 384

Train Black rot versus all other grape classes:

    python train_resnet_plantvillage.py --dataset "$env:PLANTVILLAGE_DATASET" --output experiment_results_resnet_grape_black_rot_ovr --epochs 15 --image-size 384 --one-vs-rest Grape___Black_rot

The trainer creates seeded train, validation, and test splits and saves the best-validation checkpoint, test predictions, classification report, confusion matrix, and one-vs-rest metrics. It uses an ImageNet-pretrained ResNet-18 by default. Add `--no-pretrained` to start from random weights.

Run bulk predictions with a trained four-class checkpoint:

    python predict_plantvillage.py --model experiment_results_resnet_grape/resnet18_plantvillage.pt --image "D:\path\to\unseen_grape_images" --output experiment_results_resnet_grape/bulk_predictions.csv --graph experiment_results_resnet_grape/prediction_summary.png

The image argument can be one image or a directory. Bulk prediction produces labels and a graph of predicted classes; it does not calculate accuracy unless you separately provide ground-truth labels. For a one-vs-rest checkpoint, interpret its output classes as target disease versus other grape classes.

### Optional PlantVillage subset, ResNet, and Hugging Face runs

Create a 200-image-per-class subset of the supported Apple, Grape, Tomato, and Strawberry disease classes:

    python create_plantvillage_disease_subset.py --dataset "$env:PLANTVILLAGE_DATASET" --output data/plantvillage_disease_subset_200 --per-class 200 --seed 42

By default, this helper selects disease folders and excludes healthy folders. To include healthy images, use repeated `--class-name` arguments with the exact source folder names. Run Apple Hugging Face zero-shot evaluation or subset ResNet training:

    python evaluate_plantvillage_huggingface.py --dataset data/plantvillage_disease_subset_200 --plant Apple --output experiment_results_huggingface_apple
    python train_resnet_subset_plantvillage.py --dataset data/plantvillage_disease_subset_200 --plant Apple --output experiment_results_resnet_apple --epochs 10

The subset ResNet and Hugging Face scripts support Apple, Strawberry, and Tomato. The grape ResNet workflow is `train_resnet_plantvillage.py` above.

## 4. Real grape COCO experiments

### Create leaf crops from the COCO boxes

The cropper reads each split's `_annotations.coco.json` and saves one expanded image crop per annotation. Set the crop output outside the COCO dataset folder:

    python crop_coco_by_category.py --data_root "$env:GRAPE_COCO_DATASET" --out_dir "$env:GRAPE_COCO_CROPS" --margin 0.1

It creates category folders such as `black_rot`, `esca`, `powdery_mildew`, and `healthy`, with crops from both train and valid splits.

### Latest experiment: 21 reference crops and 500 test crops

The 21 reference crops are selected from validation images; 500 balanced test crops are selected from distinct training images. First create and inspect the manifests without API calls:

    python evaluate_openai_grape_coco_crops_ovr.py --dataset "$env:GRAPE_COCO_DATASET" --crop-root "$env:GRAPE_COCO_CROPS" --output experiment_results_openai_grape_coco_crops_ovr_500 --images 500 --references 21 --seed 42 --plan-only

Then run the API calls by removing `--plan-only`:

    python evaluate_openai_grape_coco_crops_ovr.py --dataset "$env:GRAPE_COCO_DATASET" --crop-root "$env:GRAPE_COCO_CROPS" --output experiment_results_openai_grape_coco_crops_ovr_500 --images 500 --references 21 --seed 42

This makes up to 500 API requests, each containing the 21 visual references and one test crop. The reference images are prompt examples, not model fine-tuning. The script resumes from saved predictions if interrupted.

### Whole-image COCO evaluations

For a 20-image validation evaluation without reference examples:

    python evaluate_openai_grape_coco_real.py --dataset "$env:GRAPE_COCO_DATASET" --output experiment_results_openai_grape_real_20 --split valid --images 20 --seed 42 --dry-run
    python evaluate_openai_grape_coco_real.py --dataset "$env:GRAPE_COCO_DATASET" --output experiment_results_openai_grape_real_20 --split valid --images 20 --seed 42

For a 500-image few-shot evaluation on whole images, with five labeled reference examples per category:

    python evaluate_openai_grape_coco_fewshot_500.py --dataset "$env:GRAPE_COCO_DATASET" --output experiment_results_openai_grape_coco_fewshot_500 --split train --images 500 --support-per-class 5 --seed 42 --dry-run
    python evaluate_openai_grape_coco_fewshot_500.py --dataset "$env:GRAPE_COCO_DATASET" --output experiment_results_openai_grape_coco_fewshot_500 --split train --images 500 --support-per-class 5 --seed 42

The whole-image COCO evaluator treats a category as present when at least one COCO annotation of that category appears on the image. Categories may co-occur, so this is multi-label evaluation. The crop evaluator instead classifies one bounding-box crop at a time.

## 5. Read the results

Scripts save output to the directory named by `--output` (or their documented default). Typical files include:

- `*_predictions.csv`: one row per evaluated image or crop and the predicted labels/confidence.
- `*_manifest.csv`: the selected images and labels used for support, train, validation, or test.
- `*_metrics.csv`, `classification_report.csv`, and `aggregate_metrics.json`: accuracy, precision, recall, F1, specificity, and confusion counts.
- `confusion_matrix*.png`, `*_metric_comparison.png`, and `*_threshold_graph.png`: plots produced by the evaluation.
- `resnet18_plantvillage.pt`: the trained ResNet checkpoint needed for later prediction.

For single-label classification, top-1 accuracy is the fraction of images assigned the correct class. For multi-label COCO results, exact-match accuracy requires the complete predicted label set to match the reference set; labelwise accuracy measures correctness separately for each label on each image. A high labelwise accuracy can coexist with low exact match when any missed or extra label makes the entire image a mismatch. Review per-class precision, recall, and F1, especially recall for disease detection.

Manifests and predictions refer to local image paths. The repository contains saved result files, not all source images; download and place the datasets before rerunning evaluations. Existing support/test manifests are reused by some scripts. Use a new output folder or deliberately remove its manifests if you want a newly sampled split.

## 6. Historical outputs and document regeneration

The repository retains results from earlier experiments; see [EXPERIMENT_INDEX.md](EXPERIMENT_INDEX.md). Despite its legacy name, `gemini_plant_eval.py` currently calls the OpenAI API and reads `OPENAI_API_KEY`; it is not an executable Gemini client. The historical Gemini-labelled results are included as saved research outputs.

Regenerate the presentation and research paper from the saved result folders:

    python create_plant_village_presentation.py
    python create_plantvillage_research_paper.py

These commands rewrite the presentation and final paper files in the repository. The saved presentation predates the latest 500-crop COCO experiment; the research paper includes that result.

## Data and research caveats

PlantVillage images are controlled dataset images; COCO images are a separate real-image dataset with labels inferred from its annotations. Performance may change with capture conditions, backgrounds, leaf age, disease severity, camera quality, and annotation quality. COCO labels were not independently expert-verified. Results from balanced samples should not be read as natural disease prevalence. Keep model outputs and claims within the limits of the dataset and evaluation protocol.
