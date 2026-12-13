"""Evaluate OpenAI vision on 20 validation images from a COCO grape dataset."""

from __future__ import annotations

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
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)


DEFAULT_DATASET = Path(os.getenv("GRAPE_COCO_DATASET", "data/grape-disease-sam3-Nov 2026 Vz 2.v1i.coco"))
DEFAULT_OUTPUT = Path("experiment_results_openai_grape_real_20")
DEFAULT_MODEL = "gpt-5.6-terra"
DEFAULT_THRESHOLD = 0.70
ROOT = Path(__file__).resolve().parent
LABELS = ["black_rot", "esca", "powdery_mildew", "healthy"]
DISPLAY = {
    "black_rot": "Black rot",
    "esca": "Esca",
    "powdery_mildew": "Powdery mildew",
    "healthy": "Healthy leaf instance",
}
DESCRIPTIONS = {
    "black_rot": "small circular tan-to-brown lesions with dark margins, sometimes with tiny black fruiting dots",
    "esca": "interveinal yellow, red, or brown striping or patchy tiger-stripe patterns on grape leaves",
    "powdery_mildew": "white to gray powdery fungal growth or dusty patches on leaf surfaces",
    "healthy": "a visibly healthy grape leaf with no obvious disease symptoms on that leaf",
}


def load_coco(dataset: Path, split: str) -> tuple[list[dict], dict]:
    annotation_path = dataset / split / "_annotations.coco.json"
    if not annotation_path.exists():
        raise FileNotFoundError(f"COCO annotations not found: {annotation_path}")
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    category_names = {int(c["id"]): c["name"] for c in data.get("categories", [])}
    image_labels: dict[int, set[str]] = {int(image["id"]): set() for image in data.get("images", [])}
    ignored_categories = []
    for ann in data.get("annotations", []):
        category = category_names.get(int(ann["category_id"]))
        if category in LABELS:
            image_labels.setdefault(int(ann["image_id"]), set()).add(category)
        elif category:
            ignored_categories.append(category)
    records = []
    for image in data.get("images", []):
        labels = image_labels.get(int(image["id"]), set())
        records.append({
            "image_id": int(image["id"]),
            "file_name": image["file_name"],
            "image_path": (dataset / split / image["file_name"]).resolve(),
            "actual_labels": sorted(labels),
            "actual_labels_json": json.dumps(sorted(labels)),
        })
    return records, {
        "annotations_file": str(annotation_path.resolve()),
        "images_in_split": len(records),
        "annotations_in_split": len(data.get("annotations", [])),
        "categories": category_names,
        "ignored_category_names": sorted(set(ignored_categories)),
    }


def select_records(records: list[dict], n: int, seed: int) -> tuple[list[dict], str]:
    existing = [r for r in records if r["image_path"].is_file()]
    if len(existing) < n:
        raise ValueError(f"Requested {n} images, but only {len(existing)} annotated image files are available.")
    ordered = sorted(existing, key=lambda r: r["file_name"])
    if len(ordered) == n:
        return ordered, "All available images in the selected split."

    # For the 21-image validation set, retain every rare disease-positive image
    # and omit one deterministic healthy-only image to reach the requested 20.
    if len(ordered) == 21 and n == 20:
        rare = {label for r in ordered for label in r["actual_labels"] if label != "healthy"}
        healthy_only = [r for r in ordered if set(r["actual_labels"]) == {"healthy"}]
        if healthy_only and all(any(label in r["actual_labels"] for r in ordered) for label in rare):
            omitted = random.Random(seed).choice(healthy_only)
            selected = [r for r in ordered if r is not omitted]
            return selected, f"All disease-positive validation images retained; omitted one seeded healthy-only image ({omitted['file_name']})."

    rng = random.Random(seed)
    selected = rng.sample(ordered, n)
    return sorted(selected, key=lambda r: r["file_name"]), f"Seeded random sample (seed={seed}) from {len(ordered)} images."


def image_data_url(path: Path) -> str:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((1536, 1536))
        buff = io.BytesIO()
        im.save(buff, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buff.getvalue()).decode("ascii")


def prompt_text() -> str:
    labels = "\n".join(f'- {label}: {DESCRIPTIONS[label]}' for label in LABELS)
    return f"""You are inspecting a real-world photograph of grape foliage. Evaluate whether each listed category is visibly present anywhere in the image. More than one category may be present because several leaves can appear in one photograph. Do not force a single winning diagnosis. Judge only visible image evidence; do not assume a label from the dataset.

Categories and signs:
{labels}

For each category return a probability/confidence from 0.0 to 1.0 that at least one visible instance is present. A healthy leaf can coexist with diseased leaves in the same image. Use 0.0 if there is no visible evidence and be conservative when uncertain.

Return only valid JSON, no Markdown, using this exact shape:
{{
  \"detections\": {{
    \"black_rot\": {{\"confidence\": 0.0, \"evidence\": \"short visible description\"}},
    \"esca\": {{\"confidence\": 0.0, \"evidence\": \"short visible description\"}},
    \"powdery_mildew\": {{\"confidence\": 0.0, \"evidence\": \"short visible description\"}},
    \"healthy\": {{\"confidence\": 0.0, \"evidence\": \"short visible description\"}}
  }}
}}
Confidence is a model-reported score, not a calibrated probability."""


def parse_response(raw: str) -> dict:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("No JSON object in model response")
        data = json.loads(raw[start:end + 1])
    out = {}
    for label in LABELS:
        item = data.get("detections", {}).get(label)
        if not isinstance(item, dict):
            raise ValueError(f"Missing detections.{label}")
        score = float(item["confidence"])
        if not 0 <= score <= 1:
            raise ValueError(f"Confidence out of range for {label}: {score}")
        out[label] = {"confidence": score, "evidence": str(item.get("evidence", "")).strip()}
    return out


def response_text(response) -> str:
    text = getattr(response, "output_text", "")
    if text:
        return text.strip()
    parts = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            if getattr(content, "type", "") == "output_text":
                parts.append(getattr(content, "text", ""))
    return "\n".join(parts).strip()


def append_prediction(path: Path, row: dict):
    fields = ["image_id", "file_name", "image_path", "actual_labels", "predicted_labels",
              "per_label_confidence_json", "per_label_evidence_json", "parse_error", "raw_response"]
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def compute_metrics(predictions: list[dict], labels: list[str], threshold: float, output: Path):
    y_true = np.array([[int(label in p["actual_labels"]) for label in labels] for p in predictions], dtype=int)
    y_score = np.array([[p["scores"].get(label, 0.0) for label in labels] for p in predictions], dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    per_class = []
    cm_rows = []
    threshold_rows = []
    for j, label in enumerate(labels):
        tn, fp, fn, tp = confusion_matrix(y_true[:, j], y_pred[:, j], labels=[0, 1]).ravel()
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true[:, j], y_pred[:, j], average="binary", zero_division=0
        )
        support = int(y_true[:, j].sum())
        specificity = tn / (tn + fp) if tn + fp else float("nan")
        per_class.append({
            "class": label, "display_name": DISPLAY[label], "support_positive": support,
            "support_negative": len(y_true) - support, "threshold": threshold,
            "accuracy": (tp + tn) / len(y_true), "precision": precision, "recall": recall,
            "f1": f1, "specificity": specificity,
            "balanced_accuracy": (recall + specificity) / 2 if not np.isnan(specificity) else float("nan"),
            "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        })
        cm_rows.extend([
            {"class": label, "actual": "Absent", "predicted_absent": int(tn), "predicted_present": int(fp)},
            {"class": label, "actual": "Present", "predicted_absent": int(fn), "predicted_present": int(tp)},
        ])
        for t in np.linspace(0, 1, 101):
            yp = (y_score[:, j] >= t).astype(int)
            pp, rr, ff, _ = precision_recall_fscore_support(y_true[:, j], yp, average="binary", zero_division=0)
            threshold_rows.append({"class": label, "display_name": DISPLAY[label], "threshold": float(t),
                                   "precision": pp, "recall": rr, "f1": ff,
                                   "predicted_positive": int(yp.sum())})
    pd.DataFrame(per_class).to_csv(output / "per_class_metrics.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(output / "confusion_matrix.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(output / "threshold_metrics.csv", index=False)

    micro_p, micro_r, micro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="micro", zero_division=0)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    exact = float(np.all(y_true == y_pred, axis=1).mean())
    aggregate = {
        "model": "OpenAI vision",
        "threshold": threshold,
        "images_evaluated": int(len(y_true)),
        "label_count": len(labels),
        "labelwise_accuracy": float((y_true == y_pred).mean()),
        "exact_match_accuracy": exact,
        "hamming_loss": float((y_true != y_pred).mean()),
        "micro_precision": float(micro_p), "micro_recall": float(micro_r), "micro_f1": float(micro_f1),
        "macro_precision": float(macro_p), "macro_recall": float(macro_r), "macro_f1": float(macro_f1),
        "note": "Multi-label metrics. Healthy is an instance-presence label and can coexist with disease labels. Model confidence is not calibrated.",
    }
    (output / "aggregate_metrics.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")

    # Class-level confusion-matrix panels.
    fig, axes = plt.subplots(1, len(labels), figsize=(3.4 * len(labels), 3.5), dpi=180)
    for j, (ax, label) in enumerate(zip(axes, labels)):
        tn, fp, fn, tp = confusion_matrix(y_true[:, j], y_pred[:, j], labels=[0, 1]).ravel()
        cm = np.array([[tn, fp], [fn, tp]])
        ax.imshow(cm, cmap="Blues", vmin=0)
        for row in range(2):
            for col in range(2):
                ax.text(col, row, str(cm[row, col]), ha="center", va="center", fontsize=11, color="#17231c")
        ax.set_xticks([0, 1], ["Absent", "Present"], rotation=25, ha="right")
        ax.set_yticks([0, 1], ["Absent", "Present"])
        ax.set_title(DISPLAY[label], fontsize=10)
        ax.set_xlabel("Predicted")
        if j == 0:
            ax.set_ylabel("Actual")
    fig.suptitle(f"OpenAI real grape COCO validation set (n={len(y_true)}, threshold={threshold:.2f})")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)

    metrics = pd.DataFrame(per_class)
    fig, ax = plt.subplots(figsize=(8.8, 4.6), dpi=180)
    cols = ["accuracy", "precision", "recall", "f1", "specificity"]
    plot = metrics.set_index("display_name")[cols]
    plot.plot(kind="bar", ax=ax, width=.76, color=["#6A9F7D", "#4B83C0", "#D88C3A", "#8A6FBC", "#CA6C67"])
    for container in ax.containers:
        for bar in container:
            height = bar.get_height()
            if np.isfinite(height):
                ax.annotate(f"{height:.2f}", (bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=6)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.set_title("Per-label metrics at the selected confidence threshold")
    ax.tick_params(axis="x", rotation=12)
    ax.grid(axis="y", alpha=.25)
    ax.legend(fontsize=8, ncol=3, loc="lower right")
    ax.text(3, 1.03, "Specificity N/A", ha="center", va="top", fontsize=7, color="#555555")
    fig.tight_layout()
    fig.savefig(output / "per_class_metrics.png", bbox_inches="tight")
    plt.close(fig)

    thresh = pd.DataFrame(threshold_rows)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), dpi=180, sharex=True, sharey=True)
    for ax, label in zip(axes.flat, labels):
        frame = thresh[thresh["class"] == label]
        ax.plot(frame["threshold"], frame["precision"], label="Precision")
        ax.plot(frame["threshold"], frame["recall"], label="Recall")
        ax.plot(frame["threshold"], frame["f1"], label="F1")
        ax.axvline(threshold, color="#333333", linestyle="--", linewidth=.8)
        ax.set_title(DISPLAY[label], fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=.2)
    axes[-1, 0].set_xlabel("Confidence threshold")
    axes[-1, 1].set_xlabel("Confidence threshold")
    axes[0, 0].set_ylabel("Score")
    axes[1, 0].set_ylabel("Score")
    axes[0, 0].legend(fontsize=7, loc="best")
    fig.suptitle("Precision, recall, and F1 across confidence thresholds")
    fig.tight_layout()
    fig.savefig(output / "threshold_graph.png", bbox_inches="tight")
    plt.close(fig)
    return aggregate, per_class


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--split", choices=["valid", "train"], default="valid")
    parser.add_argument("--images", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--request-delay", type=float, default=0.25)
    parser.add_argument("--dry-run", action="store_true", help="Create and summarize the manifest without calling the API.")
    args = parser.parse_args()
    if args.images < 1 or not 0 <= args.threshold <= 1:
        parser.error("images must be positive and threshold must be in [0,1]")
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "openai_real_grape_predictions.csv"
    records, metadata = load_coco(dataset, args.split)
    selected, sampling_note = select_records(records, args.images, args.seed)
    for record in selected:
        if not record["actual_labels"]:
            raise ValueError(f"No COCO labels found for {record['file_name']}")
    manifest = pd.DataFrame([{**r, "actual_labels": r["actual_labels_json"]} for r in selected])
    manifest.to_csv(output / "test_manifest.csv", index=False)
    distribution = {label: sum(label in r["actual_labels"] for r in selected) for label in LABELS}
    metadata.update({"dataset_root": str(dataset), "split": args.split, "selected_images": len(selected),
                     "seed": args.seed, "sampling": sampling_note, "label_prevalence": distribution,
                     "labels_evaluated": LABELS, "detection_semantics": "Image-level presence if at least one COCO instance annotation of that category is present.",
                     "model": args.model, "threshold": args.threshold})
    (output / "dataset_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Selected {len(selected)} images from {args.split}: {sampling_note}")
    print("COCO instance-presence supports:", distribution)
    if args.dry_run:
        print("Dry run complete; no API requests made.")
        return

    existing = {}
    if result_path.exists():
        for row in csv.DictReader(result_path.open(encoding="utf-8-sig", newline="")):
            existing[row["file_name"]] = row
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing from the environment or project .env file.")
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    prompt = prompt_text()
    for index, record in enumerate(selected, start=1):
        raw = ""
        if record["file_name"] in existing:
            print(f"[{index}/{len(selected)}] already saved: {record['file_name']}")
            continue
        try:
            response = client.responses.create(
                model=args.model,
                input=[{"role": "user", "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": image_data_url(record["image_path"]), "detail": "high"},
                ]}],
            )
            raw = response_text(response)
            parsed = parse_response(raw)
            scores = {label: parsed[label]["confidence"] for label in LABELS}
            evidence = {label: parsed[label]["evidence"] for label in LABELS}
            predicted = [label for label in LABELS if scores[label] >= args.threshold]
            row = {
                "image_id": record["image_id"], "file_name": record["file_name"],
                "image_path": str(record["image_path"]), "actual_labels": record["actual_labels_json"],
                "predicted_labels": json.dumps(predicted),
                "per_label_confidence_json": json.dumps(scores),
                "per_label_evidence_json": json.dumps(evidence),
                "parse_error": "", "raw_response": raw,
            }
        except Exception as exc:
            row = {
                "image_id": record["image_id"], "file_name": record["file_name"],
                "image_path": str(record["image_path"]), "actual_labels": record["actual_labels_json"],
                "predicted_labels": "[]", "per_label_confidence_json": "{}",
                "per_label_evidence_json": "{}", "parse_error": str(exc), "raw_response": raw,
            }
        append_prediction(result_path, row)
        print(f"[{index}/{len(selected)}] {record['file_name']} | error={bool(row['parse_error'])}")
        if args.request_delay:
            time.sleep(args.request_delay)

    predictions = []
    for row in csv.DictReader(result_path.open(encoding="utf-8-sig", newline="")):
        if row["file_name"] not in {r["file_name"] for r in selected}:
            continue
        try:
            scores = json.loads(row["per_label_confidence_json"])
            if set(scores) != set(LABELS):
                continue
            predictions.append({"actual_labels": json.loads(row["actual_labels"]), "scores": scores})
        except Exception:
            continue
    if len(predictions) != len(selected):
        print(f"WARNING: only {len(predictions)} of {len(selected)} images had parseable model responses; metrics use parseable rows only.")
    aggregate, metrics = compute_metrics(predictions, LABELS, args.threshold, output)
    print("Aggregate metrics:")
    print(json.dumps(aggregate, indent=2))
    print("Per-class metrics:")
    print(pd.DataFrame(metrics)[["display_name", "support_positive", "support_negative", "accuracy", "precision", "recall", "f1", "specificity", "TP", "TN", "FP", "FN"]].to_string(index=False))
    table_rows = []
    for row in metrics:
        spec = "N/A" if not np.isfinite(row["specificity"]) else f"{row['specificity']:.3f}"
        table_rows.append(
            f"| {row['display_name']} | {row['support_positive']} | {row['support_negative']} | "
            f"{row['accuracy']:.3f} | {row['precision']:.3f} | {row['recall']:.3f} | "
            f"{row['f1']:.3f} | {spec} | {row['TP']}/{row['TN']}/{row['FP']}/{row['FN']} |"
        )
    summary_text = f"""# OpenAI real grape COCO experiment — results summary

- **Model:** `{args.model}`
- **Dataset:** `{dataset}`
- **Split:** `{args.split}`; 20 images evaluated from a 21-image validation split.
- **Selection:** {sampling_note}
- **Labels:** image-level presence from COCO instance annotations. Categories can co-occur in one image.
- **Decision threshold:** {args.threshold:.2f} applied to the model-reported confidence (not calibrated).
- **API calls:** one per image; parse/API errors: {len(selected) - len(predictions)}.

## Aggregate multi-label metrics

- Labelwise accuracy: {aggregate['labelwise_accuracy']:.3f}
- Exact-match accuracy: {aggregate['exact_match_accuracy']:.3f}
- Hamming loss: {aggregate['hamming_loss']:.3f}
- Micro precision / recall / F1: {aggregate['micro_precision']:.3f} / {aggregate['micro_recall']:.3f} / {aggregate['micro_f1']:.3f}
- Macro precision / recall / F1: {aggregate['macro_precision']:.3f} / {aggregate['macro_recall']:.3f} / {aggregate['macro_f1']:.3f}

## Per-category metrics

| Category | Positive N | Negative N | Accuracy | Precision | Recall | F1 | Specificity | TP/TN/FP/FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table_rows)}

Healthy has 20 positive labels and no negative examples in this selected sample, so its specificity is undefined. COCO healthy annotations represent healthy leaf instances and can coexist with disease annotations; they do not mean the entire image is disease-free. The OpenAI model performed image-level multilabel recognition and did not output bounding boxes. These results are **not** COCO object-detection mAP.

## Files

- `test_manifest.csv`: selected files and ground-truth multi-labels
- `openai_real_grape_predictions.csv`: raw response, confidence, evidence, and per-image labels
- `per_class_metrics.csv`, `aggregate_metrics.json`: metrics
- `confusion_matrix.csv`, `confusion_matrices.png`: per-label confusion counts/figure
- `per_class_metrics.png`: metrics graph
- `threshold_metrics.csv`, `threshold_graph.png`: threshold sweep
- `dataset_summary.json`: annotation and sampling details
"""
    (output / "experiment_summary.md").write_text(summary_text, encoding="utf-8")
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
