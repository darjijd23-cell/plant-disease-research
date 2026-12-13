"""Few-shot OpenAI PlantVillage disease classification for potato or peach."""

import argparse
import base64
import csv
import io
import json
import os
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


PLANT_CONFIG = {
    "potato": {
        "name": "potato",
        "slug": "potato",
        "classes": ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"],
        "display": {
            "Potato___Early_blight": "Early blight",
            "Potato___Late_blight": "Late blight",
            "Potato___healthy": "Healthy",
        },
        "signs": {
            "Potato___Early_blight": "Often has brown lesions with visible concentric rings, sometimes with yellowing around spots.",
            "Potato___Late_blight": "Often has irregular dark or water-soaked lesions that can spread across the leaf; pale margins may be visible.",
            "Potato___healthy": "Shows no clear disease lesions or abnormal blight pattern.",
        },
    },
    "peach": {
        "name": "peach",
        "slug": "peach",
        "classes": ["Peach___Bacterial_spot", "Peach___healthy"],
        "display": {
            "Peach___Bacterial_spot": "Bacterial spot",
            "Peach___healthy": "Healthy",
        },
        "signs": {
            "Peach___Bacterial_spot": "Small dark, purple-brown or black angular spots, often limited by leaf veins; spots may merge or leave holes.",
            "Peach___healthy": "Shows no clear disease spots, abnormal yellowing, or damaged areas.",
        },
    },
    "apple": {
        "name": "apple",
        "slug": "apple",
        "classes": [
            "Apple___Apple_scab",
            "Apple___Black_rot",
            "Apple___Cedar_apple_rust",
            "Apple___healthy",
        ],
        "display": {
            "Apple___Apple_scab": "Apple scab",
            "Apple___Black_rot": "Black rot",
            "Apple___Cedar_apple_rust": "Cedar apple rust",
            "Apple___healthy": "Healthy",
        },
        "signs": {
            "Apple___Apple_scab": "Olive-green to brown irregular or rounded scabby spots, sometimes with velvety surfaces or leaf distortion.",
            "Apple___Black_rot": "Circular purple-brown leaf spots with darker margins and tan centers; lesions may have a frog-eye appearance.",
            "Apple___Cedar_apple_rust": "Bright yellow-orange or rust-colored spots, sometimes with darker rings or borders.",
            "Apple___healthy": "Shows no clear disease lesions, unusual spotting, or abnormal yellowing.",
        },
    },
}
CLASSES = PLANT_CONFIG["potato"]["classes"]
CLASS_DISPLAY = PLANT_CONFIG["potato"]["display"]
CLASS_SIGNS = PLANT_CONFIG["potato"]["signs"]
PLANT_NAME = PLANT_CONFIG["potato"]["name"]
PLANT_SLUG = PLANT_CONFIG["potato"]["slug"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RESULT_FIELDS = [
    "image_path", "actual_class", "predicted_class", "is_correct", "confidence",
    "description", "parse_error", "raw_response",
]
DEFAULT_DATASET = os.getenv("PLANTVILLAGE_DATASET", "data/PlantVillage/raw/color")
DEFAULT_MODEL = "gpt-5.6-terra"


def collect_class_images(dataset_root: Path) -> dict[str, list[Path]]:
    result = {}
    for class_name in CLASSES:
        class_dir = dataset_root / class_name
        if not class_dir.is_dir():
            raise RuntimeError(f"Missing PlantVillage class folder: {class_dir}")
        images = sorted(
            (path for path in class_dir.iterdir()
             if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda path: path.name.lower(),
        )
        if not images:
            raise RuntimeError(f"No supported images found in {class_dir}")
        result[class_name] = images
    return result


def create_or_load_splits(dataset_root: Path, output_dir: Path, support_count: int,
                          test_total: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    support_path = output_dir / "support_manifest.csv"
    test_path = output_dir / "test_manifest.csv"
    if support_path.exists() and test_path.exists():
        support = pd.read_csv(support_path)
        test = pd.read_csv(test_path)
        print("Reusing saved support and test manifests.")
        return support, test

    images_by_class = collect_class_images(dataset_root)
    # Allocate as evenly as possible while respecting each class's remaining
    # image count after its five distinct support examples are reserved.
    capacities = [len(images_by_class[name]) - support_count for name in CLASSES]
    if min(capacities) < 0 or sum(capacities) < test_total:
        raise RuntimeError(
            f"Only {sum(max(0, value) for value in capacities)} images are available for testing "
            f"after reserving {support_count} support images per class; requested {test_total}."
        )
    test_counts = [0] * len(CLASSES)
    for _ in range(test_total):
        eligible = [i for i, cap in enumerate(capacities) if test_counts[i] < cap]
        selected_class = min(eligible, key=lambda i: (test_counts[i], i))
        test_counts[selected_class] += 1
    support_rows, test_rows = [], []
    for class_index, class_name in enumerate(CLASSES):
        class_images = images_by_class[class_name].copy()
        class_rng = random.Random(f"{seed}:{class_name}")
        class_rng.shuffle(class_images)
        test_count = test_counts[class_index]
        needed = support_count + test_count
        if len(class_images) < needed:
            raise RuntimeError(
                f"{class_name} has {len(class_images)} images; {needed} are needed "
                f"for {support_count} support and {test_count} test images."
            )
        for path in class_images[:support_count]:
            support_rows.append({"image_path": str(path.resolve()), "class_name": class_name,
                                 "class_display": CLASS_DISPLAY[class_name]})
        for path in class_images[support_count:needed]:
            test_rows.append({"image_path": str(path.resolve()), "actual_class": class_name,
                              "actual_display": CLASS_DISPLAY[class_name]})

    random.Random(seed).shuffle(test_rows)
    support = pd.DataFrame(support_rows)
    test = pd.DataFrame(test_rows)
    support.to_csv(support_path, index=False)
    test.to_csv(test_path, index=False)
    print(f"Support examples: {len(support)} ({support_count} per class)")
    print(f"Held-out test images: {len(test)} ({test_total} total; capacity-aware class counts {test_counts})")
    print("Test distribution:", test.actual_class.value_counts().to_dict())
    return support, test


def image_data_url(image_path: str | Path) -> str:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image.thumbnail((768, 768))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=88)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def build_prompt_content(support: pd.DataFrame, test_path: str | Path) -> list[dict]:
    choices = "\n".join(
        f"- {CLASS_DISPLAY[class_name]} (`{class_name}`): {CLASS_SIGNS[class_name]}"
        for class_name in CLASSES
    )
    content = [{
        "type": "input_text",
        "text": (
            f"You are classifying {PLANT_NAME} leaf images from the PlantVillage dataset. "
            "The following are labeled reference examples. Study the visible leaf patterns "
            "in each example and use those examples to classify the final query image. "
            "These are examples, not images to classify.\n\n"
            f"Class descriptions:\n{choices}\n\n"
            "Reference examples:"
        ),
    }]
    for index, row in support.iterrows():
        content.extend([
            {"type": "input_text", "text": f"Reference {index + 1}: labeled {row.class_display} ({row.class_name})."},
            {"type": "input_image", "image_url": image_data_url(row.image_path), "detail": "low"},
        ])
    content.extend([
        {"type": "input_text", "text": (
            "Now classify this query image. Choose exactly one class from the three listed "
            "classes. Do not infer the answer from the filename, folder, or metadata. "
            "Base the answer on visible leaf evidence. If uncertain, still choose the most "
            "likely of the three and use lower confidence. Return one JSON object only, "
            "with this schema: {\"predicted_class\": \"one exact class folder name\", "
            "\"confidence\": 0.0, \"description\": \"brief visual evidence\"}."
        )},
        {"type": "input_image", "image_url": image_data_url(test_path), "detail": "low"},
    ])
    return content


def response_text(response) -> str:
    if getattr(response, "output_text", None):
        return response.output_text.strip()
    fragments = []
    for item in getattr(response, "output", []) or []:
        for part in getattr(item, "content", []) or []:
            if getattr(part, "type", "") == "output_text":
                fragments.append(getattr(part, "text", ""))
    return "\n".join(fragments).strip()


def predict(client, model: str, support: pd.DataFrame, test_path: str | Path) -> tuple[str, float, str, str]:
    response = client.responses.create(
        model=model,
        input=[{"role": "user", "content": build_prompt_content(support, test_path)}],
    )
    raw = response_text(response)
    try:
        data = json.loads(raw)
        predicted = data.get("predicted_class")
        if predicted not in CLASSES:
            raise ValueError(f"predicted_class must be one of {CLASSES}")
        confidence = float(data.get("confidence"))
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        return predicted, confidence, str(data.get("description", "")), raw
    except (json.JSONDecodeError, TypeError, ValueError) as error:
        return "Unknown", 0.0, "", f"PARSE_ERROR: {error}; response={raw}"


def append_result(path: Path, row: dict) -> None:
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def save_confusion_plot(matrix: np.ndarray, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.5, 6.5))
    image = axis.imshow(matrix, cmap="Blues")
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            axis.text(column_index, row_index, str(value), ha="center", va="center",
                      color="white" if value > matrix.max() * 0.55 else "black", fontsize=13)
    labels = [CLASS_DISPLAY[class_name] for class_name in CLASSES]
    axis.set_xticks(range(len(labels)), labels, rotation=20, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("Actual class")
    axis.set_title(f"OpenAI Few-Shot {PLANT_NAME.title()} Disease Confusion Matrix")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(output_path, dpi=240, bbox_inches="tight")
    plt.close(figure)


def save_metric_plot(metrics: pd.DataFrame, accuracy: float, output_path: Path) -> None:
    labels = [CLASS_DISPLAY[name] for name in metrics["class"]]
    positions = np.arange(len(labels))
    width = 0.18
    figure, axis = plt.subplots(figsize=(9, 5.5))
    for offset, column, label, color in (
        (-1.5 * width, "precision", "Precision", "#2563eb"),
        (-0.5 * width, "recall", "Recall", "#16a34a"),
        (0.5 * width, "f1-score", "F1", "#9333ea"),
        (1.5 * width, "specificity", "Specificity", "#ea580c"),
    ):
        axis.bar(positions + offset, metrics[column], width, label=label, color=color)
    axis.axhline(accuracy, color="#111827", linestyle="--", linewidth=1.3,
                 label=f"Overall accuracy {accuracy:.1%}")
    axis.set_xticks(positions, labels)
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Score")
    axis.set_title(f"OpenAI Few-Shot {PLANT_NAME.title()} Classification Metrics")
    axis.legend(ncol=2)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=240, bbox_inches="tight")
    plt.close(figure)


def evaluate(results_path: Path, output_dir: Path) -> None:
    results = pd.read_csv(results_path)
    if results.empty:
        raise RuntimeError("There are no predictions to evaluate yet.")
    results = results[results.predicted_class.isin(CLASSES)].copy()
    if results.empty:
        raise RuntimeError("No valid class predictions were returned.")

    y_true = results.actual_class.tolist()
    y_pred = results.predicted_class.tolist()
    report = classification_report(y_true, y_pred, labels=CLASSES, output_dict=True,
                                   zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=CLASSES)
    pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_csv(output_dir / "confusion_matrix.csv")

    class_rows = []
    for index, class_name in enumerate(CLASSES):
        values = report[class_name]
        tp = int(matrix[index, index])
        fn = int(matrix[index, :].sum() - tp)
        fp = int(matrix[:, index].sum() - tp)
        tn = int(matrix.sum() - tp - fn - fp)
        class_rows.append({
            "class": class_name,
            "display_name": CLASS_DISPLAY[class_name],
            "support": int(values["support"]),
            "precision": values["precision"],
            "recall": values["recall"],
            "f1-score": values["f1-score"],
            "specificity": tn / (tn + fp) if tn + fp else 0.0,
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        })
    metrics = pd.DataFrame(class_rows)
    metrics.to_csv(output_dir / "class_metrics.csv", index=False)
    summary = {
        "test_images_scored": int(len(results)),
        "test_images_selected": int(pd.read_csv(output_dir / "test_manifest.csv").shape[0]),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "support_images": int(pd.read_csv(output_dir / "support_manifest.csv").shape[0]),
    }
    (output_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_confusion_plot(matrix, output_dir / "confusion_matrix.png")
    save_metric_plot(metrics, summary["accuracy"], output_dir / "classification_metrics.png")
    print("\nEvaluation summary:")
    for name, value in summary.items():
        print(f"  {name}: {value:.4f}" if isinstance(value, float) else f"  {name}: {value}")
    print("\nPer-class metrics:")
    print(metrics[["display_name", "support", "precision", "recall", "f1-score", "specificity"]].to_string(index=False))
    print(f"\nSaved metrics and graphs to {output_dir.resolve()}")


def main() -> None:
    global CLASSES, CLASS_DISPLAY, CLASS_SIGNS, PLANT_NAME, PLANT_SLUG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plant", choices=sorted(PLANT_CONFIG), default="potato",
                        help="Plant classes to evaluate: apple, peach, or potato")
    parser.add_argument("--dataset", default=DEFAULT_DATASET,
                        help="PlantVillage raw/color folder containing the selected plant's class folders")
    parser.add_argument("--output", default=None,
                        help="Output directory (defaults to experiment_results_openai_<plant>_fewshot)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--support-per-class", type=int, default=5,
                        help="Labeled reference examples shown for each class")
    parser.add_argument("--test-total", type=int, default=50,
                        help="Total held-out test images, balanced as evenly as possible across classes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--request-delay", type=float, default=0.25)
    parser.add_argument("--plan-only", action="store_true",
                        help="Create and summarize disjoint support/test manifests without API calls")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Recreate metrics and graphs from saved predictions without API calls")
    args = parser.parse_args()
    if args.support_per_class < 1 or args.test_total < len(CLASSES):
        parser.error("support-per-class must be positive and test-total must be at least 3")
    if args.request_delay < 0:
        parser.error("request-delay cannot be negative")

    config = PLANT_CONFIG[args.plant]
    CLASSES = config["classes"]
    CLASS_DISPLAY = config["display"]
    CLASS_SIGNS = config["signs"]
    PLANT_NAME = config["name"]
    PLANT_SLUG = config["slug"]

    output_arg = args.output or f"experiment_results_openai_{PLANT_SLUG}_fewshot"
    output_dir = Path(output_arg).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / f"openai_fewshot_{PLANT_SLUG}_predictions.csv"
    if args.evaluate_only:
        if not results_path.exists():
            parser.error(f"No saved prediction file: {results_path}")
        evaluate(results_path, output_dir)
        return

    dataset_root = Path(args.dataset).expanduser().resolve()
    if not dataset_root.is_dir():
        parser.error(f"Dataset directory does not exist: {dataset_root}")
    support, test = create_or_load_splits(dataset_root, output_dir,
                                         args.support_per_class, args.test_total, args.seed)
    experiment_config = {
        "plant": PLANT_NAME,
        "model": args.model,
        "protocol": "five labeled in-context reference images per class, one held-out query image per request; no weight fine-tuning",
        "support_per_class": args.support_per_class,
        "support_images_total": len(support),
        "test_images_total": len(test),
        "test_images_by_class": test["actual_class"].value_counts().to_dict(),
        "seed": args.seed,
        "planned_api_calls": len(test),
    }
    (output_dir / "experiment_config.json").write_text(json.dumps(experiment_config, indent=2), encoding="utf-8")
    if args.plan_only:
        print("Plan only: no API requests were made.")
        print(json.dumps(experiment_config, indent=2))
        return
    completed = set()
    if results_path.exists():
        existing = pd.read_csv(results_path)
        completed = set(existing.image_path.astype(str))
        print(f"Resuming: {len(completed)} saved test predictions found.")

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        parser.error("OPENAI_API_KEY is missing. Add it to .env or your environment.")
    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    pending = [row for _, row in test.iterrows() if str(row.image_path) not in completed]
    print(f"Model: {args.model} | Labeled examples in each request: {len(support)} "
          f"| Test requests remaining: {len(pending)}")
    for index, row in enumerate(pending, start=1):
        try:
            predicted, confidence, description, raw = predict(
                client, args.model, support, row.image_path
            )
            error = raw if raw.startswith("PARSE_ERROR:") else ""
            append_result(results_path, {
                "image_path": row.image_path,
                "actual_class": row.actual_class,
                "predicted_class": predicted,
                "is_correct": predicted == row.actual_class,
                "confidence": confidence,
                "description": description,
                "parse_error": error,
                "raw_response": raw,
            })
            print(f"[{index}/{len(pending)}] {Path(row.image_path).name}: "
                  f"{CLASS_DISPLAY.get(predicted, predicted)} "
                  f"(actual {CLASS_DISPLAY[row.actual_class]}, {confidence:.0%})")
        except Exception as error:
            print(f"[{index}/{len(pending)}] Failed {Path(row.image_path).name}: {error}")
        if args.request_delay:
            time.sleep(args.request_delay)

    if results_path.exists():
        evaluate(results_path, output_dir)
    else:
        print("No API predictions were saved.")


if __name__ == "__main__":
    main()
