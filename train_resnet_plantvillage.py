"""Train and evaluate a ResNet grape-leaf classifier on PlantVillage."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

CLASSES = [
    "Grape___Black_rot",
    "Grape___Esca",
    "Grape___Leaf_blight",
    "Grape___healthy",
]
CLASS_DIRS = {
    # Grape_abc was verified against the archive's Black_rot folder: the two
    # directories contain the exact same 1,180 filenames.
    "Grape___Black_rot": {"Grape___Black_rot", "Grape_abc"},
    "Grape___Esca": {"Grape___Esca", "Grape___Esca_(Black_Measles)"},
    "Grape___Leaf_blight": {
        "Grape___Leaf_blight",
        "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    },
    "Grape___healthy": {"Grape___healthy"},
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_records(dataset_path):
    """Read image paths from matching PlantVillage class directories."""
    aliases = {directory: label for label, names in CLASS_DIRS.items() for directory in names}
    records = []
    for path in Path(dataset_path).rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            label = aliases.get(path.parent.name)
            if label:
                records.append({"image_path": str(path.resolve()), "label": label})
    return pd.DataFrame(records).drop_duplicates("image_path").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="PlantVillage raw/color folder or its parent")
    parser.add_argument("--output", default="experiment_results_resnet", help="Output folder for splits, metrics, and checkpoint")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=384, help="Square image size; use 224 for a faster run")
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0, help="Data loader processes (0 is safest on Windows)")
    parser.add_argument("--no-pretrained", action="store_true", help="Train from random initialization instead of ImageNet weights")
    parser.add_argument("--one-vs-rest", choices=CLASSES,
                        help="Train a binary model for this class versus all other grape classes")
    parser.add_argument("--decision-threshold", type=float, default=0.5,
                        help="Positive probability threshold for --one-vs-rest evaluation")
    args = parser.parse_args()

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models, transforms

    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 32:
        parser.error("epochs and batch-size must be positive; image-size must be at least 32")
    if not 0.0 <= args.decision_threshold <= 1.0:
        parser.error("decision-threshold must be between 0 and 1")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = torch.cuda.is_available()

    records = collect_records(args.dataset)
    if records.empty:
        raise RuntimeError(f"No grape PlantVillage images found under {args.dataset}")
    missing = [label for label in CLASSES if label not in set(records.label)]
    if missing:
        raise RuntimeError("Missing grape class folders/images: " + ", ".join(missing))
    counts = records.label.value_counts()
    if counts.min() < 7:
        raise RuntimeError("Each class needs at least 7 images for stratified train/validation/test splits")

    train_df, held_df = train_test_split(
        records, test_size=0.30, random_state=args.seed, stratify=records.label
    )
    val_df, test_df = train_test_split(
        held_df, test_size=0.50, random_state=args.seed, stratify=held_df.label
    )
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (("train", train_df), ("validation", val_df), ("test", test_df)):
        frame.to_csv(output_dir / f"{name}_manifest.csv", index=False)
    print("Split sizes:", {"train": len(train_df), "validation": len(val_df), "test": len(test_df)})
    print("Class counts:\n", records.label.value_counts().sort_index().to_string())

    binary_mode = args.one_vs_rest is not None
    output_classes = ["Other grape classes", args.one_vs_rest] if binary_mode else CLASSES

    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    train_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
        transforms.ToTensor(), transforms.Normalize(mean, std),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(), transforms.Normalize(mean, std),
    ])

    class LeafDataset(Dataset):
        def __init__(self, frame, transform):
            self.frame = frame.reset_index(drop=True)
            self.transform = transform

        def __len__(self):
            return len(self.frame)

        def __getitem__(self, index):
            row = self.frame.iloc[index]
            with Image.open(row.image_path) as image:
                image = image.convert("RGB")
            if binary_mode:
                label_index = int(row.label == args.one_vs_rest)
            else:
                label_index = CLASSES.index(row.label)
            return self.transform(image), label_index

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    loaders = {
        "train": DataLoader(LeafDataset(train_df, train_transform), batch_size=args.batch_size,
                             shuffle=True, num_workers=args.workers, pin_memory=pin_memory),
        "validation": DataLoader(LeafDataset(val_df, eval_transform), batch_size=args.batch_size,
                                 shuffle=False, num_workers=args.workers, pin_memory=pin_memory),
        "test": DataLoader(LeafDataset(test_df, eval_transform), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers, pin_memory=pin_memory),
    }

    weights = None if args.no_pretrained else models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(output_classes))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0001)
    if binary_mode:
        positive_count = int((train_df.label == args.one_vs_rest).sum())
        negative_count = len(train_df) - positive_count
        class_weights = torch.tensor([
            len(train_df) / (2 * negative_count),
            len(train_df) / (2 * positive_count),
        ], dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print(f"Binary target: {args.one_vs_rest} vs all other grape classes")
        print(f"Weighted training counts: positive={positive_count}, negative={negative_count}")
    else:
        criterion = nn.CrossEntropyLoss()
    best_val_loss = float("inf")
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        epoch_stats = {"epoch": epoch}
        for phase in ("train", "validation"):
            model.train(phase == "train")
            running_loss, correct, seen = 0.0, 0, 0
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
                    running_loss += loss.item() * labels.size(0)
                    correct += (logits.argmax(1) == labels).sum().item()
                    seen += labels.size(0)
            loss_value = running_loss / seen
            epoch_stats[f"{phase}_loss"] = loss_value
            epoch_stats[f"{phase}_accuracy"] = correct / seen
        history.append(epoch_stats)
        print(f"Epoch {epoch:02d}/{args.epochs}: train loss {epoch_stats['train_loss']:.4f}, "
              f"val loss {epoch_stats['validation_loss']:.4f}, "
              f"val accuracy {epoch_stats['validation_accuracy']:.4f}")
        if epoch_stats["validation_loss"] < best_val_loss:
            best_val_loss = epoch_stats["validation_loss"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(device).eval()
    all_probs, all_labels = [], []
    with torch.inference_mode():
        for images, labels in loaders["test"]:
            probs = torch.softmax(model(images.to(device)), dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.extend(labels.numpy().tolist())
    probabilities = np.concatenate(all_probs)
    y_true = np.asarray(all_labels)
    if binary_mode:
        y_pred = (probabilities[:, 1] >= args.decision_threshold).astype(int)
    else:
        y_pred = probabilities.argmax(axis=1)
    report = classification_report(y_true, y_pred, labels=range(len(output_classes)),
                                   target_names=output_classes, output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().to_csv(output_dir / "classification_report.csv")
    cm = confusion_matrix(y_true, y_pred, labels=range(len(output_classes)))
    pd.DataFrame(cm, index=output_classes, columns=output_classes).to_csv(output_dir / "confusion_matrix.csv")
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(cm, cmap="Blues")
    for row_index in range(cm.shape[0]):
        for column_index in range(cm.shape[1]):
            axis.text(column_index, row_index, str(cm[row_index, column_index]),
                      ha="center", va="center", fontsize=13)
    axis.set_xticks(range(len(output_classes)), output_classes, rotation=15, ha="right")
    axis.set_yticks(range(len(output_classes)), output_classes)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("Actual class")
    axis.set_title("ResNet confusion matrix")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=220, bbox_inches="tight")
    plt.close(figure)
    pred_df = test_df.reset_index(drop=True).copy()
    pred_df["predicted_class"] = [output_classes[index] for index in y_pred]
    pred_df["confidence"] = probabilities.max(axis=1)
    for index, label in enumerate(output_classes):
        pred_df[f"probability_{label}"] = probabilities[:, index]
    if binary_mode:
        pred_df["actual_binary"] = np.where(y_true == 1, "Target", "Other")
        pred_df["predicted_binary"] = np.where(y_pred == 1, "Target", "Other")
    pred_df.to_csv(output_dir / "test_predictions.csv", index=False)

    binary_rows = []
    metric_classes = [(1, args.one_vs_rest)] if binary_mode else list(enumerate(CLASSES))
    for index, label in metric_classes:
        y_binary = (y_true == index).astype(int)
        threshold = args.decision_threshold if binary_mode else 0.5
        predicted_binary = (probabilities[:, index] >= threshold).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_binary, predicted_binary, average="binary", zero_division=0
        )
        tn, fp, fn, tp = confusion_matrix(y_binary, predicted_binary, labels=[0, 1]).ravel()
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        specificity = tn / (tn + fp) if tn + fp else 0.0
        binary_rows.append({
            "class": label,
            "positive_definition": label,
            "negative_definition": "all other grape classes",
            "threshold": threshold,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "specificity": specificity,
            "balanced_accuracy": (recall + specificity) / 2,
            "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
            "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0,
            "true_positive": tp,
            "false_positive": fp,
            "true_negative": tn,
            "false_negative": fn,
        })
    pd.DataFrame(binary_rows).to_csv(output_dir / "one_vs_rest_metrics.csv", index=False)

    metric_graph = pd.DataFrame(binary_rows).iloc[0]
    metric_names = ["accuracy", "precision", "recall", "f1", "specificity", "balanced_accuracy"]
    figure, axis = plt.subplots(figsize=(9, 5))
    bars = axis.bar([name.replace("_", " ").title() for name in metric_names],
                    [metric_graph[name] for name in metric_names],
                    color=["#287660", "#4b83c0", "#8a6fbc", "#d88c3a", "#ca6c67", "#5b9b63"])
    axis.bar_label(bars, fmt="%.2f", padding=3)
    axis.set_ylim(0, 1.12)
    axis.set_ylabel("Score")
    axis.set_title("ResNet one-vs-rest metrics")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "one_vs_rest_metrics.png", dpi=220, bbox_inches="tight")
    plt.close(figure)

    config = vars(args) | {"classes": output_classes, "data_classes": CLASSES,
                           "class_to_index": {label: i for i, label in enumerate(output_classes)},
                           "best_validation_loss": best_val_loss, "device": str(device)}
    torch.save({"state_dict": best_state, "config": config}, output_dir / "resnet18_plantvillage.pt")
    (output_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\nTest accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"One-vs-rest metrics (probability threshold {args.decision_threshold if binary_mode else 0.5}):")
    print(pd.DataFrame(binary_rows)[["class", "accuracy", "precision", "recall", "f1", "specificity", "true_positive", "true_negative", "false_positive", "false_negative"]].to_string(index=False))
    print(f"\nSaved checkpoint and reports to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
