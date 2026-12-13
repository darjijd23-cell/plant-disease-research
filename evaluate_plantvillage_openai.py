"""Evaluate every PlantVillage disease class one-vs-rest with OpenAI vision."""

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
import pandas as pd
from dotenv import load_dotenv
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_MODEL = "gpt-5.6-terra"
DEFAULT_THRESHOLD = 0.70
RESULT_FIELDS = [
    "experiment_id", "target_class", "target_disease", "image_path", "actual_class",
    "is_actual_target", "model_is_target", "confidence", "description", "parse_error", "raw_response",
]


# These descriptions are supplied to the model with every target-specific question.
DISEASE_DESCRIPTIONS = {
    "Apple___Apple_scab": "olive-green to brown, velvety or scabby irregular lesions, sometimes with leaf distortion",
    "Apple___Black_rot": "circular purple to brown frog-eye leaf spots, often with a darker purple margin and tan center",
    "Apple___Cedar_apple_rust": "bright yellow, orange, or rust-orange circular spots, sometimes with darker rings or borders",
    "Grape___Black_rot": "small circular tan to brown spots with darker margins; older lesions may contain tiny black fruiting dots",
    "Grape___Esca_(Black_Measles)": "interveinal yellow, red, or brown stripes and patches that create a tiger-stripe pattern",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "angular reddish-brown to dark leaf spots, often near veins, sometimes with pale centers",
    "Strawberry___Leaf_scorch": "small purple-red spots that merge into irregular brown scorched areas, commonly along leaf margins",
    "Tomato___Bacterial_spot": "small dark brown or black water-soaked spots, sometimes with yellow halos",
    "Tomato___Early_blight": "brown necrotic lesions with concentric target-like rings, often with yellow surrounding tissue",
    "Tomato___Late_blight": "irregular water-soaked pale green, gray, or brown lesions that may rapidly form large blighted areas",
    "Tomato___Leaf_Mold": "pale green to yellow upper-surface patches with olive-green or gray fuzzy mold, usually beneath the leaf",
    "Tomato___Septoria_leaf_spot": "many small circular spots with dark borders, pale gray or tan centers, and possible tiny black dots",
    "Tomato___Spider_mites Two-spotted_spider_mite": "fine yellow or white stippling, bronzing, and possibly delicate webbing",
    "Tomato___Target_Spot": "circular brown lesions with concentric rings or a target-like appearance and possible yellow halos",
    "Tomato___Tomato_mosaic_virus": "irregular light and dark green mosaic mottling, sometimes with curling or distorted leaves",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "yellowing, upward curling or cupping leaves, reduced leaf size, and distorted growth",
}
HEALTHY_CLASS_NAMES = {
    "Apple___healthy",
    "Grape___healthy",
    "Strawberry___healthy",
    "Tomato___healthy",
}


def disease_name(class_name: str) -> str:
    return class_name.split("___", maxsplit=1)[1].replace("_", " ").replace("(", "").replace(")", "")


def collect_images(
    dataset_root: Path,
    limit_per_actual_class: int | None,
    seed: int,
    class_aliases: dict[str, str] | None = None,
) -> list[dict]:
    records = []
    class_aliases = class_aliases or {}
    for class_dir in sorted(dataset_root.iterdir(), key=lambda path: path.name.lower()):
        class_name = class_aliases.get(class_dir.name, class_dir.name)
        if class_name not in (set(DISEASE_DESCRIPTIONS) | HEALTHY_CLASS_NAMES) or not class_dir.is_dir():
            continue
        images = sorted(
            (path for path in class_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda path: path.name.lower(),
        )
        if limit_per_actual_class is not None:
            if len(images) < limit_per_actual_class:
                raise RuntimeError(f"{class_name} has only {len(images)} images; needs {limit_per_actual_class}.")
            class_rng = random.Random(f"{seed}:{class_name}")
            images = class_rng.sample(images, limit_per_actual_class)
        records.extend({"image_path": path, "actual_class": class_name} for path in images)
    if not records:
        raise RuntimeError("No supported disease-class images found under the dataset directory.")
    return records


def make_prompt(target_class: str) -> str:
    target = disease_name(target_class)
    signs = DISEASE_DESCRIPTIONS[target_class]
    return f"""You are evaluating one controlled PlantVillage leaf image.

Target disease: {target}.
Typical visual signs of {target}: {signs}.

Is this {target}? Describe whether the image does or does not show the target disease, using only visible evidence. Do not identify the target from a generic brown mark, shadow, glare, image compression, insect damage, or an unrelated disease.

Return exactly one JSON object with no Markdown:
{{
  "is_target_disease": true,
  "confidence": 0.0,
  "description": "Visible evidence for or against {target}, in 40 words or fewer"
}}

Use a confidence from 0.0 to 1.0. "is_target_disease" must be a JSON boolean."""


def image_data_url(image_path: Path) -> str:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image.thumbnail((1024, 1024))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def response_text(response) -> str:
    text = getattr(response, "output_text", None)
    if text:
        return text.strip()
    fragments = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            if getattr(content, "type", "") == "output_text":
                fragments.append(getattr(content, "text", ""))
    return "\n".join(fragments).strip()


def call_openai(client, image_path: Path, prompt: str, model: str) -> str:
    response = client.responses.create(
        model=model,
        input=[{"role": "user", "content": [
            {"type": "input_text", "text": prompt},
            {"type": "input_image", "image_url": image_data_url(image_path), "detail": "low"},
        ]}],
    )
    text = response_text(response)
    if not text:
        raise RuntimeError("OpenAI returned an empty response.")
    return text


def parse_model_response(raw_response: str) -> tuple[bool, float, str, str]:
    try:
        data = json.loads(raw_response)
        decision = data.get("is_target_disease")
        if not isinstance(decision, bool):
            raise ValueError("is_target_disease must be true or false")
        confidence = float(data.get("confidence"))
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        description = str(data.get("description", "")).strip()
        return decision, confidence, description, ""
    except (ValueError, TypeError, json.JSONDecodeError) as error:
        return False, 0.0, "", str(error)


def append_result(path: Path, row: dict) -> None:
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def safe_filename(value: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in value).strip("_").lower()


def save_confusion_matrix(target_disease: str, tn: int, fp: int, fn: int, tp: int, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(5, 4.5))
    image = axis.imshow([[tn, fp], [fn, tp]], cmap="Blues")
    for row_index, row in enumerate(((tn, fp), (fn, tp))):
        for column_index, value in enumerate(row):
            axis.text(column_index, row_index, str(value), ha="center", va="center",
                      color="white" if value > max(tn, fp, fn, tp) * 0.5 else "black", fontsize=15)
    axis.set_xticks([0, 1], ["Predicted: Other", "Predicted: Target"])
    axis.set_yticks([0, 1], ["Actual: Other", "Actual: Target"])
    axis.set_title(f"{target_disease}: One-vs-Rest Confusion Matrix")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_combined_confusion_matrices(metrics: pd.DataFrame, output_path: Path) -> None:
    columns = min(3, len(metrics))
    rows = (len(metrics) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4.5 * rows), squeeze=False)
    maximum = metrics[["TP", "TN", "FP", "FN"]].to_numpy().max()
    for axis, (_, row) in zip(axes.flat, metrics.iterrows()):
        matrix = [[row.TN, row.FP], [row.FN, row.TP]]
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
        for row_index, matrix_row in enumerate(matrix):
            for column_index, value in enumerate(matrix_row):
                axis.text(column_index, row_index, str(value), ha="center", va="center",
                          color="white" if value > maximum * 0.5 else "black", fontsize=13)
        axis.set_xticks([0, 1], ["Other", "Target"])
        axis.set_yticks([0, 1], ["Other", "Target"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_title(row.target_disease)
    for axis in axes.flat[len(metrics):]:
        axis.set_visible(False)
    figure.suptitle("One-vs-Rest Confusion Matrices", fontsize=16)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_bar_charts(metrics: pd.DataFrame, output_dir: Path) -> None:
    labels = metrics["target_disease"].tolist()
    positions = list(range(len(metrics)))
    figure, axis = plt.subplots(figsize=(max(10, len(metrics) * 1.5), 6))
    width = 0.2
    for offset, column, label, color in (
        (-1.5 * width, "precision", "Precision", "#2563eb"),
        (-0.5 * width, "recall", "Recall", "#16a34a"),
        (0.5 * width, "f1", "F1", "#9333ea"),
        (1.5 * width, "specificity", "Specificity", "#ea580c"),
    ):
        axis.bar([position + offset for position in positions], metrics[column], width, label=label, color=color)
    axis.set_xticks(positions, labels, rotation=25, ha="right")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Score")
    axis.set_title("One-vs-Rest Classification Metrics")
    axis.legend(ncol=4)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "one_vs_rest_metric_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(max(10, len(metrics) * 1.5), 6))
    bottom = [0] * len(metrics)
    for column, label, color in (
        ("TP", "TP", "#16a34a"), ("TN", "TN", "#2563eb"),
        ("FP", "FP", "#dc2626"), ("FN", "FN", "#f59e0b"),
    ):
        values = metrics[column].tolist()
        axis.bar(positions, values, bottom=bottom, label=label, color=color)
        bottom = [current + value for current, value in zip(bottom, values)]
    axis.set_xticks(positions, labels, rotation=25, ha="right")
    axis.set_ylabel("Image count")
    axis.set_title("TP, TN, FP, and FN by Target Disease")
    axis.legend(ncol=4)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "one_vs_rest_confusion_counts.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_threshold_graph(thresholds: pd.DataFrame, output_path: Path) -> None:
    diseases = thresholds["target_disease"].drop_duplicates().tolist()
    figure, axes = plt.subplots(len(diseases), 1, figsize=(10, max(4, 3.2 * len(diseases))), sharex=True)
    if len(diseases) == 1:
        axes = [axes]
    for axis, disease in zip(axes, diseases):
        frame = thresholds[thresholds["target_disease"] == disease]
        axis.plot(frame["threshold"], frame["precision"], label="Precision", color="#2563eb")
        axis.plot(frame["threshold"], frame["recall"], label="Recall", color="#16a34a")
        axis.plot(frame["threshold"], frame["f1"], label="F1", color="#9333ea")
        axis.set_ylim(0, 1.05)
        axis.set_ylabel("Score")
        axis.set_title(disease)
        axis.grid(alpha=0.25)
        axis.legend(loc="best")
    axes[-1].set_xlabel("Positive-decision confidence threshold")
    figure.suptitle("Precision, Recall, and F1 Across Confidence Thresholds", fontsize=15)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def evaluate_results(results_path: Path, output_dir: Path, threshold: float) -> None:
    results = pd.read_csv(results_path)
    if results.empty:
        print("No successful results to evaluate.")
        return
    results["model_is_target"] = results["model_is_target"].astype(str).str.lower().eq("true")
    results["is_actual_target"] = results["is_actual_target"].astype(str).str.lower().eq("true")
    results["confidence"] = pd.to_numeric(results["confidence"], errors="coerce").fillna(0.0)

    rows = []
    threshold_rows = []
    for target_class, frame in results.groupby("target_class", sort=True):
        actual = frame["is_actual_target"].to_numpy()
        predicted = (frame["model_is_target"] & (frame["confidence"] >= threshold)).to_numpy()
        tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[False, True]).ravel()
        precision, recall, f1, _ = precision_recall_fscore_support(
            actual, predicted, average="binary", zero_division=0
        )
        rows.append({
            "target_class": target_class,
            "target_disease": disease_name(target_class),
            "threshold": threshold,
            "positive_images": int(actual.sum()),
            "negative_images": int((~actual).sum()),
            "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
            "precision": precision, "recall": recall, "f1": f1,
            "specificity": tn / (tn + fp) if tn + fp else 0.0,
            "accuracy": (tp + tn) / len(frame),
        })
        for threshold_value in (value / 100 for value in range(101)):
            threshold_prediction = (frame["model_is_target"] & (frame["confidence"] >= threshold_value)).to_numpy()
            threshold_precision, threshold_recall, threshold_f1, _ = precision_recall_fscore_support(
                actual, threshold_prediction, average="binary", zero_division=0
            )
            threshold_rows.append({
                "target_class": target_class,
                "target_disease": disease_name(target_class),
                "threshold": threshold_value,
                "precision": threshold_precision,
                "recall": threshold_recall,
                "f1": threshold_f1,
                "predicted_positive": int(threshold_prediction.sum()),
            })
    metrics_path = output_dir / "one_vs_rest_confusion_metrics.csv"
    metrics = pd.DataFrame(rows)
    thresholds = pd.DataFrame(threshold_rows)
    metrics.to_csv(metrics_path, index=False)
    thresholds.to_csv(output_dir / "one_vs_rest_threshold_metrics.csv", index=False)
    matrices_dir = output_dir / "confusion_matrices"
    matrices_dir.mkdir(exist_ok=True)
    for _, row in metrics.iterrows():
        save_confusion_matrix(
            row.target_disease, row.TN, row.FP, row.FN, row.TP,
            matrices_dir / f"{safe_filename(row.target_class)}_confusion_matrix.png",
        )
    save_combined_confusion_matrices(metrics, output_dir / "one_vs_rest_confusion_matrices.png")
    save_bar_charts(metrics, output_dir)
    save_threshold_graph(thresholds, output_dir / "one_vs_rest_threshold_graph.png")
    print(f"Metrics: {metrics_path}")
    print("Graphs: confusion_matrices/, one_vs_rest_confusion_matrices.png, "
          "one_vs_rest_confusion_counts.png, one_vs_rest_metric_comparison.png, "
          "one_vs_rest_threshold_graph.png")
    print(metrics[["target_disease", "TP", "TN", "FP", "FN", "precision", "recall", "f1"]].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="plantvillage_disease_subset_200")
    parser.add_argument("--output", default="experiment_results_openai_all_diseases")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--plant",
        choices=sorted({class_name.split("___", maxsplit=1)[0] for class_name in DISEASE_DESCRIPTIONS}),
        help="Run every disease category for one plant only, such as Apple or Tomato.",
    )
    parser.add_argument("--target-class", action="append", choices=sorted(DISEASE_DESCRIPTIONS), help="Repeat to run selected target disease classes only.")
    parser.add_argument("--limit-per-actual-class", type=int, help="Pilot mode: sample this many images from each actual disease class.")
    parser.add_argument("--positive-count", type=int, help="One-vs-rest cohort: number of actual target-disease images.")
    parser.add_argument("--negative-count", type=int, help="One-vs-rest cohort: number of non-target images, balanced over the other selected plant classes.")
    parser.add_argument("--class-alias", action="append", default=[], metavar="FOLDER=CLASS",
                        help="Map a renamed dataset folder to its canonical label; may be repeated.")
    parser.add_argument("--request-delay", type=float, default=0.25)
    parser.add_argument("--evaluate-only", action="store_true", help="Skip API calls and recompute metrics from saved results.")
    parser.add_argument("--dry-run", action="store_true", help="Show planned requests without creating an API client or making calls.")
    args = parser.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    if args.limit_per_actual_class is not None and args.limit_per_actual_class < 1:
        parser.error("--limit-per-actual-class must be positive")
    if (args.positive_count is None) != (args.negative_count is None):
        parser.error("--positive-count and --negative-count must be provided together")
    if args.positive_count is not None and (args.positive_count < 1 or args.negative_count < 1):
        parser.error("positive-count and negative-count must be positive")
    if args.positive_count is not None and (not args.target_class or len(args.target_class) != 1):
        parser.error("balanced positive/negative sampling requires exactly one --target-class")
    if args.positive_count is not None and args.limit_per_actual_class is not None:
        parser.error("use either --limit-per-actual-class or positive/negative counts, not both")

    dataset = Path(args.dataset).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "openai_one_vs_rest_results.csv"
    if args.evaluate_only:
        if not results_path.exists():
            parser.error(f"No existing results file: {results_path}")
        evaluate_results(results_path, output_dir, args.threshold)
        return

    class_aliases = {}
    known_classes = set(DISEASE_DESCRIPTIONS) | HEALTHY_CLASS_NAMES
    for assignment in args.class_alias:
        if "=" not in assignment:
            parser.error("--class-alias must use FOLDER=CLASS format")
        folder_name, class_name = assignment.split("=", maxsplit=1)
        if not folder_name or class_name not in known_classes:
            parser.error(f"Invalid --class-alias mapping: {assignment}")
        class_aliases[folder_name] = class_name

    records = collect_images(
        dataset,
        None if args.positive_count is not None else args.limit_per_actual_class,
        args.seed,
        class_aliases,
    )
    if args.plant:
        records = [record for record in records if record["actual_class"].startswith(f"{args.plant}___")]
    targets = args.target_class or sorted(DISEASE_DESCRIPTIONS)
    if args.plant:
        if args.target_class:
            incompatible = [target for target in targets if not target.startswith(f"{args.plant}___")]
            if incompatible:
                parser.error("--target-class must belong to the selected --plant: " + ", ".join(incompatible))
        else:
            targets = [target for target in targets if target.startswith(f"{args.plant}___")]
    if not records or not targets:
        parser.error("No images or target disease classes match the requested selection.")

    if args.positive_count is not None:
        target = targets[0]
        by_class = {}
        for record in records:
            by_class.setdefault(record["actual_class"], []).append(record)
        if target not in by_class:
            parser.error(f"No images found for target class {target}")
        positive_pool = by_class[target]
        negative_classes = sorted(class_name for class_name in by_class if class_name != target)
        if not negative_classes:
            parser.error("The selected plant needs at least one other class for one-vs-rest negatives")
        per_class, remainder = divmod(args.negative_count, len(negative_classes))
        rng = random.Random(args.seed)
        selected = []
        if len(positive_pool) < args.positive_count:
            parser.error(f"Only {len(positive_pool)} positive images found for {target}; "
                         f"requested {args.positive_count}")
        selected.extend(rng.sample(positive_pool, args.positive_count))
        negative_counts = {}
        for index, class_name in enumerate(negative_classes):
            count = per_class + (index < remainder)
            class_pool = by_class[class_name]
            if len(class_pool) < count:
                parser.error(f"Only {len(class_pool)} negative images found for {class_name}; "
                             f"requested {count}")
            selected.extend(rng.sample(class_pool, count))
            negative_counts[class_name] = count
        rng.shuffle(selected)
        records = selected
        output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{
            "image_path": str(record["image_path"]),
            "actual_class": record["actual_class"],
            "is_actual_target": record["actual_class"] == target,
        } for record in records]).to_csv(output_dir / "test_manifest.csv", index=False)
        print(f"Balanced one-vs-rest test cohort: {args.positive_count} positives + "
              f"{args.negative_count} negatives = {len(records)} images")
        print("Negative class counts:", negative_counts)

    total_requests = len(records) * len(targets)
    print(f"Planned API calls: {total_requests} ({len(records)} images x {len(targets)} target diseases)")
    if args.dry_run:
        print("Dry run complete; no API calls were made.")
        return

    completed = set()
    if results_path.exists():
        existing = pd.read_csv(results_path)
        completed = set(zip(existing["target_class"], existing["image_path"]))
        print(f"Resuming: {len(completed)} completed calls found.")

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        parser.error("OPENAI_API_KEY is missing. Add it to .env or your environment before running API calls.")
    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    remaining = total_requests - len(completed)
    call_number = 0
    for target_class in targets:
        prompt = make_prompt(target_class)
        for record in records:
            image_path = record["image_path"]
            key = (target_class, str(image_path))
            if key in completed:
                continue
            call_number += 1
            try:
                raw_response = call_openai(client, image_path, prompt, args.model)
                decision, confidence, description, parse_error = parse_model_response(raw_response)
                append_result(results_path, {
                    "experiment_id": "all-disease-one-vs-rest",
                    "target_class": target_class,
                    "target_disease": disease_name(target_class),
                    "image_path": str(image_path),
                    "actual_class": record["actual_class"],
                    "is_actual_target": record["actual_class"] == target_class,
                    "model_is_target": decision,
                    "confidence": confidence,
                    "description": description,
                    "parse_error": parse_error,
                    "raw_response": raw_response,
                })
            except Exception as error:
                print(f"Failed {target_class} | {image_path.name}: {error}")
            print(f"[{call_number}/{remaining}] {target_class} | {image_path.name}")
            if args.request_delay:
                time.sleep(args.request_delay)

    evaluate_results(results_path, output_dir, args.threshold)


if __name__ == "__main__":
    main()
