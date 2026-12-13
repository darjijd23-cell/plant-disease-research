"""Combine the three 500-total OpenAI few-shot PlantVillage crop runs."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "experiment_results_openai_fewshot_500total"
RUNS = [
    ("Potato", "Potato___", "experiment_results_openai_potato_fewshot_500total", "openai_fewshot_potato_predictions.csv"),
    ("Peach", "Peach___", "experiment_results_openai_peach_fewshot_500total", "openai_fewshot_peach_predictions.csv"),
    ("Apple", "Apple___", "experiment_results_openai_apple_fewshot_500total", "openai_fewshot_apple_predictions.csv"),
]


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summaries, class_frames, prediction_frames, manifest_frames, support_frames = [], [], [], [], []
    for plant, prefix, folder, prediction_file in RUNS:
        run_dir = ROOT / folder
        summary = json.loads((run_dir / "metrics_summary.json").read_text(encoding="utf-8"))
        summary["plant"] = plant
        summary["support_per_class"] = 5
        summary["support_images_per_prompt"] = sum(1 for row in pd.read_csv(run_dir / "support_manifest.csv").itertuples())
        summary["api_calls"] = summary["test_images_selected"]
        summaries.append(summary)

        class_metrics = pd.read_csv(run_dir / "class_metrics.csv")
        class_metrics.insert(0, "plant", plant)
        class_frames.append(class_metrics)

        predictions = pd.read_csv(run_dir / prediction_file)
        predictions.insert(0, "plant", plant)
        prediction_frames.append(predictions)

        manifest = pd.read_csv(run_dir / "test_manifest.csv")
        manifest.insert(0, "plant", plant)
        manifest_frames.append(manifest)
        support = pd.read_csv(run_dir / "support_manifest.csv")
        support.insert(0, "plant", plant)
        support_frames.append(support)

    classes = pd.concat(class_frames, ignore_index=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    manifest = pd.concat(manifest_frames, ignore_index=True)
    support = pd.concat(support_frames, ignore_index=True)
    classes.to_csv(OUTPUT / "per_class_metrics.csv", index=False)
    predictions.to_csv(OUTPUT / "predictions_all_crops.csv", index=False)
    manifest.to_csv(OUTPUT / "test_manifest.csv", index=False)
    support.to_csv(OUTPUT / "support_manifest.csv", index=False)

    total_n = sum(s["test_images_selected"] for s in summaries)
    total_correct = int(predictions["is_correct"].astype(bool).sum())
    total_scored = int(predictions["predicted_class"].notna().sum())
    aggregate = {
        "model": "gpt-5.6-terra",
        "protocol": "5 labeled examples per class in every request; in-context few-shot, no weight fine-tuning",
        "crops": [s["plant"] for s in summaries],
        "test_images_total": total_n,
        "test_images_scored": total_scored,
        "correct_predictions": total_correct,
        "accuracy_all_images": total_correct / total_n,
        "macro_f1_mean_across_all_9_classes": float(classes["f1-score"].mean()),
        "weighted_f1_pooled_by_class_support": float((classes["f1-score"] * classes["support"]).sum() / classes["support"].sum()),
        "support_images_per_prompt": {s["plant"]: s["support_images_per_prompt"] for s in summaries},
        "test_images_by_crop": {s["plant"]: s["test_images_selected"] for s in summaries},
        "api_calls": int(sum(s["api_calls"] for s in summaries)),
        "parse_errors": int(predictions["parse_error"].fillna("").astype(str).str.len().gt(0).sum()),
        "by_crop": summaries,
        "interpretation": "Pooled image accuracy is an image-count-weighted descriptive summary across three separate crop-specific classification tasks; macro F1 averages the nine class rows. The models/prompts remain crop-specific.",
    }
    (OUTPUT / "aggregate_metrics.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    pd.DataFrame(summaries).to_csv(OUTPUT / "crop_metrics_summary.csv", index=False)

    # Side-by-side crop-level summary.
    plot_frame = pd.DataFrame(summaries).set_index("plant")[["accuracy", "macro_f1", "weighted_f1"]]
    ax = plot_frame.plot(kind="bar", figsize=(8, 4.8), ylim=(0, 1.08),
                         color=["#286E58", "#4B83C0", "#D88C3A"], width=.72)
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.set_title("Five-shot OpenAI classification on 500 held-out PlantVillage images")
    ax.legend(["Accuracy", "Macro F1", "Weighted F1"], fontsize=8)
    ax.grid(axis="y", alpha=.25)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig(OUTPUT / "crop_metrics_comparison.png", dpi=220, bbox_inches="tight")
    plt.close()

    # Confusion-matrix dashboard, with a separate matrix per crop task.
    fig, axes = plt.subplots(1, len(RUNS), figsize=(14, 4.5), dpi=180)
    for axis, (plant, prefix, folder, _) in zip(axes, RUNS):
        actual_col = "actual_class"
        pred_col = "predicted_class"
        frame = predictions[predictions["plant"] == plant]
        labels = sorted(set(frame[actual_col]) | set(frame[pred_col]))
        cm = confusion_matrix(frame[actual_col], frame[pred_col], labels=labels)
        axis.imshow(cm, cmap="Blues", vmin=0)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                axis.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)
        display = [label.replace(prefix, "").replace("_", " ") for label in labels]
        axis.set_xticks(range(len(labels)), display, rotation=35, ha="right", fontsize=7)
        axis.set_yticks(range(len(labels)), display, fontsize=7)
        axis.set_title(f"{plant} (n={len(frame)})", fontsize=10)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
    fig.suptitle("Few-shot PlantVillage confusion matrices by crop")
    fig.tight_layout()
    fig.savefig(OUTPUT / "confusion_matrices_all_crops.png", bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# OpenAI five-shot PlantVillage experiment — 500-image summary",
        "",
        "Each query request included five labeled support images per class for its crop. The model weights were not fine-tuned. Support and test images are disjoint within each crop.",
        "",
        f"- Total test images and API calls: {total_n}",
        f"- Correct predictions: {total_correct}/{total_n}",
        f"- Pooled image accuracy: {aggregate['accuracy_all_images']:.3%}",
        f"- Mean macro F1 across nine crop-specific classes: {aggregate['macro_f1_mean_across_all_9_classes']:.3%}",
        f"- Pooled support-weighted F1: {aggregate['weighted_f1_pooled_by_class_support']:.3%}",
        f"- Parse errors: {aggregate['parse_errors']}",
        "",
        "| Crop | Test N | Support images per request | Accuracy | Macro F1 | Weighted F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(f"| {s['plant']} | {s['test_images_selected']} | {s['support_images_per_prompt']} | {s['accuracy']:.3%} | {s['macro_f1']:.3%} | {s['weighted_f1']:.3%} |")
    lines.extend([
        "",
        "Class-level metrics, predictions, manifests, and confusion matrices are saved in this folder and in each crop-specific folder. The pooled accuracy is a descriptive summary across three separate crop-specific tasks; it is not one universal classifier across all crops.",
    ])
    (OUTPUT / "experiment_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(aggregate, indent=2))
    print(f"Saved combined artifacts to {OUTPUT}")


if __name__ == "__main__":
    main()
