"""Run free local SigLIP2 zero-shot evaluation on the balanced PlantVillage subset."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_MODEL = "google/siglip2-base-patch16-224"
DEFAULT_THRESHOLD = 0.50

# Class-specific text candidates keep the zero-shot evaluation medically meaningful.
CLASS_PROMPTS = {
    "Apple___Apple_scab": "an apple leaf with apple scab, olive green to brown scabby lesions",
    "Apple___Black_rot": "an apple leaf with black rot, circular purple brown frog-eye spots",
    "Apple___Cedar_apple_rust": "an apple leaf with cedar apple rust, bright yellow orange rust spots",
    "Strawberry___Leaf_scorch": "a strawberry leaf with leaf scorch, purple red spots and brown scorched areas",
    "Strawberry___healthy": "a healthy strawberry leaf with no visible disease lesions",
    "Tomato___Bacterial_spot": "a tomato leaf with bacterial spot, small dark water-soaked spots",
    "Tomato___Early_blight": "a tomato leaf with early blight, brown concentric target-like lesions",
    "Tomato___Late_blight": "a tomato leaf with late blight, irregular water-soaked gray brown lesions",
    "Tomato___Leaf_Mold": "a tomato leaf with leaf mold, pale yellow patches and olive gray mold",
    "Tomato___Septoria_leaf_spot": "a tomato leaf with Septoria leaf spot, small pale circular spots with dark borders",
    "Tomato___Spider_mites Two-spotted_spider_mite": "a tomato leaf damaged by two-spotted spider mites, yellow stippling and bronzing",
    "Tomato___Target_Spot": "a tomato leaf with target spot, circular brown lesions with concentric rings",
    "Tomato___Tomato_mosaic_virus": "a tomato leaf with tomato mosaic virus, light and dark green mosaic mottling",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "a tomato leaf with tomato yellow leaf curl virus, yellow curled cupped leaves",
}


def collect_records(dataset_path: Path, plant: str, limit_per_class: int | None) -> pd.DataFrame:
    records = []
    for class_dir in sorted(dataset_path.iterdir(), key=lambda path: path.name.lower()):
        if not class_dir.is_dir() or not class_dir.name.startswith(f"{plant}___"):
            continue
        if class_dir.name not in CLASS_PROMPTS:
            continue
        images = [path for path in sorted(class_dir.iterdir(), key=lambda path: path.name.lower())
                  if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
        if limit_per_class is not None:
            images = images[:limit_per_class]
        records.extend({"image_path": str(path.resolve()), "actual_class": class_dir.name} for path in images)
    frame = pd.DataFrame(records)
    if frame.empty:
        raise RuntimeError(f"No supported {plant} class folders found under {dataset_path}")
    counts = frame.actual_class.value_counts()
    if counts.nunique() != 1:
        raise RuntimeError("Every selected class must contain the same number of images.")
    return frame.reset_index(drop=True)


def display_name(class_name: str) -> str:
    return class_name.split("___", maxsplit=1)[1].replace("_", " ")


def save_confusion_matrix(matrix: np.ndarray, classes: list[str], output_path: Path) -> None:
    names = [display_name(class_name) for class_name in classes]
    figure, axis = plt.subplots(figsize=(max(6, len(classes) * 1.1), max(5, len(classes) * 0.95)))
    ConfusionMatrixDisplay(matrix, display_labels=names).plot(
        ax=axis, cmap="Blues", colorbar=False, xticks_rotation=32, values_format="d"
    )
    axis.set_title("SigLIP2 Zero-Shot Multiclass Confusion Matrix")
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_metric_chart(metrics: pd.DataFrame, output_path: Path) -> None:
    labels = [display_name(value) for value in metrics["class"]]
    positions = np.arange(len(metrics))
    figure, axis = plt.subplots(figsize=(max(9, len(metrics) * 1.2), 5.5))
    width = 0.2
    for offset, column, label, color in (
        (-1.5 * width, "precision", "Precision", "#2563eb"),
        (-0.5 * width, "recall", "Recall", "#16a34a"),
        (0.5 * width, "f1", "F1", "#9333ea"),
        (1.5 * width, "specificity", "Specificity", "#ea580c"),
    ):
        axis.bar(positions + offset, metrics[column], width, label=label, color=color)
    axis.set_xticks(positions, labels, rotation=28, ha="right")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Score")
    axis.set_title("SigLIP2 One-vs-Rest Metrics at Probability Threshold")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(ncol=4)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_threshold_graph(thresholds: pd.DataFrame, output_path: Path) -> None:
    classes = thresholds["class"].drop_duplicates().tolist()
    columns = min(3, len(classes))
    rows = (len(classes) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 3.4 * rows), squeeze=False, sharex=True, sharey=True)
    for axis, class_name in zip(axes.flat, classes):
        frame = thresholds[thresholds["class"] == class_name]
        axis.plot(frame["threshold"], frame["precision"], label="Precision", color="#2563eb")
        axis.plot(frame["threshold"], frame["recall"], label="Recall", color="#16a34a")
        axis.plot(frame["threshold"], frame["f1"], label="F1", color="#9333ea")
        axis.set_title(display_name(class_name), fontsize=10)
        axis.set_ylim(0, 1.05)
        axis.grid(alpha=0.25)
    for axis in axes.flat[len(classes):]:
        axis.set_visible(False)
    axes.flat[0].legend(loc="best", fontsize=8)
    figure.supxlabel("Class probability threshold")
    figure.supylabel("Score")
    figure.suptitle("SigLIP2 Precision, Recall, and F1 by Threshold")
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="plantvillage_disease_subset_200")
    parser.add_argument("--plant", required=True, choices=["Apple", "Strawberry", "Tomato"])
    parser.add_argument("--output", help="Defaults to experiment_results_huggingface_<plant>.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--limit-per-class", type=int, help="Optional small local smoke test limit.")
    args = parser.parse_args()
    if args.batch_size < 1 or not 0.0 <= args.threshold <= 1.0:
        parser.error("batch-size must be positive and threshold must be between 0 and 1")

    import torch
    from transformers import AutoModelForZeroShotImageClassification, AutoProcessor

    dataset_path = Path(args.dataset).resolve()
    output_dir = Path(args.output or f"experiment_results_huggingface_{args.plant.lower()}").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records = collect_records(dataset_path, args.plant, args.limit_per_class)
    classes = sorted(records.actual_class.unique())
    prompts = [CLASS_PROMPTS[class_name] for class_name in classes]
    records.to_csv(output_dir / "evaluation_manifest.csv", index=False)
    print(f"Evaluating {len(records)} images across {len(classes)} {args.plant} classes with {args.model}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForZeroShotImageClassification.from_pretrained(args.model).to(device).eval()
    all_logits = []
    for start in range(0, len(records), args.batch_size):
        batch = records.iloc[start:start + args.batch_size]
        images = []
        for path_text in batch.image_path:
            with Image.open(path_text) as image:
                images.append(image.convert("RGB").copy())
        inputs = processor(text=prompts, images=images, padding="max_length", return_tensors="pt")
        inputs = {name: value.to(device) for name, value in inputs.items()}
        with torch.inference_mode():
            outputs = model(**inputs)
        all_logits.append(outputs.logits_per_image.cpu().numpy())
        print(f"Processed {min(start + len(batch), len(records))}/{len(records)} images")

    logits = np.concatenate(all_logits)
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    y_true = records.actual_class.map({class_name: index for index, class_name in enumerate(classes)}).to_numpy()
    y_pred = probabilities.argmax(axis=1)
    matrix = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    accuracy = accuracy_score(y_true, y_pred)
    pd.DataFrame(matrix, index=classes, columns=classes).to_csv(output_dir / "confusion_matrix.csv")
    save_confusion_matrix(matrix, classes, output_dir / "confusion_matrix.png")
    pd.DataFrame(classification_report(y_true, y_pred, labels=range(len(classes)), target_names=classes, output_dict=True, zero_division=0)).transpose().to_csv(output_dir / "classification_report.csv")

    predictions = records.copy()
    predictions["predicted_class"] = [classes[index] for index in y_pred]
    predictions["confidence"] = probabilities.max(axis=1)
    for index, class_name in enumerate(classes):
        predictions[f"probability_{class_name}"] = probabilities[:, index]
    predictions.to_csv(output_dir / "huggingface_zero_shot_predictions.csv", index=False)

    metric_rows, threshold_rows = [], []
    for index, class_name in enumerate(classes):
        actual = (y_true == index).astype(int)
        predicted = (probabilities[:, index] >= args.threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
        precision, recall, f1, _ = precision_recall_fscore_support(actual, predicted, average="binary", zero_division=0)
        metric_rows.append({
            "class": class_name, "threshold": args.threshold, "positive_images": int(actual.sum()),
            "negative_images": int((actual == 0).sum()), "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
            "precision": precision, "recall": recall, "f1": f1,
            "specificity": tn / (tn + fp) if tn + fp else 0.0, "accuracy": (tp + tn) / len(actual),
        })
        for threshold in (value / 100 for value in range(101)):
            threshold_prediction = (probabilities[:, index] >= threshold).astype(int)
            threshold_precision, threshold_recall, threshold_f1, _ = precision_recall_fscore_support(actual, threshold_prediction, average="binary", zero_division=0)
            threshold_rows.append({
                "class": class_name, "threshold": threshold, "precision": threshold_precision,
                "recall": threshold_recall, "f1": threshold_f1, "predicted_positive": int(threshold_prediction.sum()),
            })
    metrics = pd.DataFrame(metric_rows)
    thresholds = pd.DataFrame(threshold_rows)
    metrics.to_csv(output_dir / "one_vs_rest_confusion_metrics.csv", index=False)
    thresholds.to_csv(output_dir / "one_vs_rest_threshold_metrics.csv", index=False)
    save_metric_chart(metrics, output_dir / "one_vs_rest_metric_comparison.png")
    save_threshold_graph(thresholds, output_dir / "one_vs_rest_threshold_graph.png")
    config = {
        "model": args.model, "plant": args.plant, "classes": classes, "prompts": prompts,
        "threshold": args.threshold, "images": len(records), "test_accuracy": accuracy, "device": str(device),
    }
    (output_dir / "evaluation_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"\nMulticlass accuracy: {accuracy:.4f}")
    print(metrics[["class", "TP", "TN", "FP", "FN", "precision", "recall", "f1"]].to_string(index=False))
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
