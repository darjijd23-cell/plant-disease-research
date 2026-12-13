"""Train and evaluate a ResNet-18 classifier for one plant in the balanced PlantVillage subset."""

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_records(dataset_path: Path, plant: str) -> pd.DataFrame:
    """Collect every balanced-subset image whose folder belongs to the selected plant."""
    records = []
    for class_dir in sorted(dataset_path.iterdir(), key=lambda path: path.name.lower()):
        if not class_dir.is_dir() or not class_dir.name.startswith(f"{plant}___"):
            continue
        for image_path in sorted(class_dir.iterdir(), key=lambda path: path.name.lower()):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                records.append({"image_path": str(image_path.resolve()), "label": class_dir.name})
    return pd.DataFrame(records).drop_duplicates("image_path").reset_index(drop=True)


def plot_training_history(history: list[dict], output_path: Path) -> None:
    frame = pd.DataFrame(history)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].plot(frame["epoch"], frame["train_loss"], marker="o", label="Train")
    axes[0].plot(frame["epoch"], frame["validation_loss"], marker="o", label="Validation")
    axes[0].set_title("Loss by Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(frame["epoch"], frame["train_accuracy"], marker="o", label="Train")
    axes[1].plot(frame["epoch"], frame["validation_accuracy"], marker="o", label="Validation")
    axes[1].set_title("Accuracy by Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_confusion_matrix(matrix: np.ndarray, classes: list[str], output_path: Path) -> None:
    names = [label.split("___", maxsplit=1)[1].replace("_", " ") for label in classes]
    figure, axis = plt.subplots(figsize=(max(6, len(classes) * 1.1), max(5, len(classes) * 0.95)))
    display = ConfusionMatrixDisplay(matrix, display_labels=names)
    display.plot(ax=axis, cmap="Blues", colorbar=False, xticks_rotation=35, values_format="d")
    axis.set_title("ResNet Test Confusion Matrix")
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_one_vs_rest(metrics: pd.DataFrame, output_path: Path) -> None:
    labels = metrics["class"].str.split("___").str[-1].str.replace("_", " ", regex=False)
    positions = np.arange(len(metrics))
    figure, axis = plt.subplots(figsize=(max(9, len(metrics) * 1.2), 5.5))
    width = 0.2
    for offset, column, name, color in (
        (-1.5 * width, "precision", "Precision", "#2563eb"),
        (-0.5 * width, "recall", "Recall", "#16a34a"),
        (0.5 * width, "f1", "F1", "#9333ea"),
        (1.5 * width, "specificity", "Specificity", "#ea580c"),
    ):
        axis.bar(positions + offset, metrics[column], width, label=name, color=color)
    axis.set_xticks(positions, labels, rotation=28, ha="right")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Score")
    axis.set_title("ResNet One-vs-Rest Test Metrics")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(ncol=4)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_thresholds(thresholds: pd.DataFrame, output_path: Path) -> None:
    classes = thresholds["class"].drop_duplicates().tolist()
    columns = min(3, len(classes))
    rows = (len(classes) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 3.4 * rows), squeeze=False, sharex=True, sharey=True)
    for axis, class_name in zip(axes.flat, classes):
        frame = thresholds[thresholds["class"] == class_name]
        axis.plot(frame["threshold"], frame["precision"], label="Precision", color="#2563eb")
        axis.plot(frame["threshold"], frame["recall"], label="Recall", color="#16a34a")
        axis.plot(frame["threshold"], frame["f1"], label="F1", color="#9333ea")
        axis.set_title(class_name.split("___", maxsplit=1)[1].replace("_", " "), fontsize=10)
        axis.set_ylim(0, 1.05)
        axis.grid(alpha=0.25)
    for axis in axes.flat[len(classes):]:
        axis.set_visible(False)
    axes.flat[0].legend(loc="best", fontsize=8)
    figure.supxlabel("Class probability threshold")
    figure.supylabel("Score")
    figure.suptitle("ResNet Precision, Recall, and F1 by Threshold")
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="plantvillage_disease_subset_200")
    parser.add_argument("--plant", required=True, choices=["Apple", "Strawberry", "Tomato"])
    parser.add_argument(
        "--split-dir",
        help="Directory containing pre-created train.csv, validation.csv, and test.csv manifests.",
    )
    parser.add_argument("--output", help="Output directory; defaults to experiment_results_resnet_<plant>.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0, help="Use 0 on Windows for safest execution.")
    parser.add_argument("--no-pretrained", action="store_true", help="Do not initialize from ImageNet weights.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 32:
        parser.error("epochs and batch-size must be positive; image-size must be at least 32")

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models, transforms

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = torch.cuda.is_available()

    dataset_path = Path(args.dataset).resolve()
    if args.split_dir:
        split_dir = Path(args.split_dir).resolve()
        split_frames = {}
        for name in ("train", "validation", "test"):
            path = split_dir / f"{name}.csv"
            if not path.exists():
                raise RuntimeError(f"Missing fixed split manifest: {path}")
            split_frames[name] = pd.read_csv(path)
            required = {"image_path", "label"}
            if not required.issubset(split_frames[name].columns):
                raise RuntimeError(f"{path} must contain columns: {', '.join(sorted(required))}")
        train_df, validation_df, test_df = (split_frames[name] for name in ("train", "validation", "test"))
        records = pd.concat([train_df, validation_df, test_df], ignore_index=True)
        path_sets = [set(frame.image_path) for frame in (train_df, validation_df, test_df)]
        if path_sets[0] & path_sets[1] or path_sets[0] & path_sets[2] or path_sets[1] & path_sets[2]:
            raise RuntimeError("Fixed split manifests overlap; training is stopped to prevent leakage.")
        if not records.label.str.startswith(f"{args.plant}___").all():
            raise RuntimeError("Fixed split manifests contain labels from another plant.")
        if not records.image_path.map(lambda value: Path(value).is_file()).all():
            raise RuntimeError("A fixed split manifest references a missing image file.")
    else:
        records = collect_records(dataset_path, args.plant)
        if records.empty:
            raise RuntimeError(f"No {args.plant} images were found under {dataset_path}")
        train_df, held_df = train_test_split(records, test_size=0.30, random_state=args.seed, stratify=records["label"])
        validation_df, test_df = train_test_split(held_df, test_size=0.50, random_state=args.seed, stratify=held_df["label"])
    classes = sorted(records["label"].unique())
    counts = records["label"].value_counts()
    if len(classes) < 2:
        raise RuntimeError("At least two class folders are required for classification.")
    if counts.min() < 7:
        raise RuntimeError("Each class needs at least 7 images for stratified train/validation/test splits.")

    output_dir = Path(args.output or f"experiment_results_resnet_{args.plant.lower()}").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (("train", train_df), ("validation", validation_df), ("test", test_df)):
        frame.to_csv(output_dir / f"{name}_manifest.csv", index=False)
    print("Split sizes:", {"train": len(train_df), "validation": len(validation_df), "test": len(test_df)})
    print("Class counts:\n" + counts.sort_index().to_string())

    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    train_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
        transforms.ToTensor(), transforms.Normalize(mean, std),
    ])
    evaluation_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)), transforms.ToTensor(), transforms.Normalize(mean, std),
    ])

    class LeafDataset(Dataset):
        def __init__(self, frame: pd.DataFrame, transform):
            self.frame = frame.reset_index(drop=True)
            self.transform = transform

        def __len__(self):
            return len(self.frame)

        def __getitem__(self, index):
            row = self.frame.iloc[index]
            with Image.open(row.image_path) as image:
                image = image.convert("RGB")
            return self.transform(image), classes.index(row.label)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = {
        "train": DataLoader(LeafDataset(train_df, train_transform), batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda"),
        "validation": DataLoader(LeafDataset(validation_df, evaluation_transform), batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda"),
        "test": DataLoader(LeafDataset(test_df, evaluation_transform), batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda"),
    }

    weights = None if args.no_pretrained else models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0001)
    criterion = nn.CrossEntropyLoss()
    best_loss, best_state, history = float("inf"), None, []

    for epoch in range(1, args.epochs + 1):
        epoch_stats = {"epoch": epoch}
        for phase in ("train", "validation"):
            model.train(phase == "train")
            loss_total = correct = seen = 0
            with torch.set_grad_enabled(phase == "train"):
                for images, labels in loaders[phase]:
                    images, labels = images.to(device), labels.to(device)
                    if phase == "train":
                        optimizer.zero_grad(set_to_none=True)
                    logits = model(images)
                    loss = criterion(logits, labels)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                    loss_total += loss.item() * labels.size(0)
                    correct += (logits.argmax(1) == labels).sum().item()
                    seen += labels.size(0)
            epoch_stats[f"{phase}_loss"] = loss_total / seen
            epoch_stats[f"{phase}_accuracy"] = correct / seen
        history.append(epoch_stats)
        print(f"Epoch {epoch:02d}/{args.epochs}: train loss {epoch_stats['train_loss']:.4f}, "
              f"val loss {epoch_stats['validation_loss']:.4f}, val accuracy {epoch_stats['validation_accuracy']:.4f}")
        if epoch_stats["validation_loss"] < best_loss:
            best_loss = epoch_stats["validation_loss"]
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(device).eval()
    probability_batches, label_batches = [], []
    with torch.inference_mode():
        for images, labels in loaders["test"]:
            probability_batches.append(torch.softmax(model(images.to(device)), dim=1).cpu().numpy())
            label_batches.extend(labels.numpy().tolist())
    probabilities = np.concatenate(probability_batches)
    y_true = np.asarray(label_batches)
    y_pred = probabilities.argmax(axis=1)
    accuracy = accuracy_score(y_true, y_pred)

    pd.DataFrame(classification_report(y_true, y_pred, labels=range(len(classes)), target_names=classes, output_dict=True, zero_division=0)).transpose().to_csv(output_dir / "classification_report.csv")
    matrix = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    pd.DataFrame(matrix, index=classes, columns=classes).to_csv(output_dir / "confusion_matrix.csv")
    plot_confusion_matrix(matrix, classes, output_dir / "confusion_matrix.png")

    predictions = test_df.reset_index(drop=True).copy()
    predictions["predicted_class"] = [classes[index] for index in y_pred]
    predictions["confidence"] = probabilities.max(axis=1)
    for index, class_name in enumerate(classes):
        predictions[f"probability_{class_name}"] = probabilities[:, index]
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)

    metric_rows, threshold_rows = [], []
    for index, class_name in enumerate(classes):
        actual = (y_true == index).astype(int)
        predicted = (probabilities[:, index] >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
        precision, recall, f1, _ = precision_recall_fscore_support(actual, predicted, average="binary", zero_division=0)
        metric_rows.append({
            "class": class_name, "threshold": 0.5, "positive_images": int(actual.sum()),
            "negative_images": int((actual == 0).sum()), "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
            "precision": precision, "recall": recall, "f1": f1,
            "specificity": tn / (tn + fp) if tn + fp else 0.0, "accuracy": (tp + tn) / len(actual),
        })
        for threshold in (value / 100 for value in range(101)):
            at_threshold = (probabilities[:, index] >= threshold).astype(int)
            threshold_precision, threshold_recall, threshold_f1, _ = precision_recall_fscore_support(actual, at_threshold, average="binary", zero_division=0)
            threshold_rows.append({
                "class": class_name, "threshold": threshold, "precision": threshold_precision,
                "recall": threshold_recall, "f1": threshold_f1, "predicted_positive": int(at_threshold.sum()),
            })
    metrics = pd.DataFrame(metric_rows)
    thresholds = pd.DataFrame(threshold_rows)
    metrics.to_csv(output_dir / "one_vs_rest_confusion_metrics.csv", index=False)
    thresholds.to_csv(output_dir / "one_vs_rest_threshold_metrics.csv", index=False)
    plot_one_vs_rest(metrics, output_dir / "one_vs_rest_metric_comparison.png")
    plot_thresholds(thresholds, output_dir / "one_vs_rest_threshold_graph.png")
    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    plot_training_history(history, output_dir / "training_history.png")

    config = vars(args) | {"classes": classes, "class_to_index": {label: index for index, label in enumerate(classes)}, "best_validation_loss": best_loss, "device": str(device), "test_accuracy": accuracy}
    torch.save({"state_dict": best_state, "config": config}, output_dir / "resnet18_plantvillage_subset.pt")
    (output_dir / "training_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"\nTest accuracy: {accuracy:.4f}")
    print(metrics[["class", "TP", "TN", "FP", "FN", "precision", "recall", "f1"]].to_string(index=False))
    print(f"Saved checkpoint and reports to {output_dir}")


if __name__ == "__main__":
    main()
