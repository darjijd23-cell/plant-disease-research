"""Classify one image or a folder using a trained PlantVillage ResNet checkpoint."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
HEALTHY_CLASS = "Grape___healthy"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="experiment_results_resnet/resnet18_plantvillage.pt",
                        help="Path to resnet18_plantvillage.pt")
    parser.add_argument("--image", required=True, help="Image file or directory of images to classify")
    parser.add_argument("--output", default=None, help="Optional CSV path for saving predictions")
    parser.add_argument("--graph", default=None, help="Optional PNG path for the prediction summary graph")
    args = parser.parse_args()

    import torch
    from torch import nn
    from torchvision import models, transforms

    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    classes = config["classes"]
    image_size = config["image_size"]
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    target = Path(args.image)
    if target.is_file():
        image_paths = [target]
    elif target.is_dir():
        image_paths = sorted(path for path in target.rglob("*")
                             if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    else:
        raise FileNotFoundError(f"Image path does not exist: {target}")
    if not image_paths:
        raise RuntimeError(f"No supported images found at: {target}")

    rows = []
    with torch.inference_mode():
        for image_path in image_paths:
            try:
                with Image.open(image_path) as image:
                    tensor = transform(image.convert("RGB")).unsqueeze(0)
            except Exception as error:
                print(f"Skipping {image_path}: {error}")
                continue
            probabilities = torch.softmax(model(tensor), dim=1)[0]
            prediction_index = int(probabilities.argmax())
            predicted_class = classes[prediction_index]
            status = "HEALTHY" if predicted_class == HEALTHY_CLASS else "DISEASED"
            row = {
                "image_path": str(image_path.resolve()),
                "status": status,
                "predicted_class": predicted_class,
                "confidence": float(probabilities[prediction_index]),
            }
            row.update({f"probability_{label}": float(probabilities[i])
                        for i, label in enumerate(classes)})
            rows.append(row)
            diagnosis = "Healthy" if status == "HEALTHY" else predicted_class.replace("Grape___", "").replace("_", " ")
            print(f"{image_path}: {status} — {diagnosis} "
                  f"(confidence {row['confidence']:.1%})")

    if args.output and rows:
        pd.DataFrame(rows).to_csv(args.output, index=False)
        print(f"\nSaved predictions to {Path(args.output).resolve()}")
    if len(image_paths) > 1 and rows:
        healthy_count = sum(row["status"] == "HEALTHY" for row in rows)
        print(f"\nProcessed {len(rows)} images: {healthy_count} healthy, "
              f"{len(rows) - healthy_count} diseased")
    if rows:
        summary = pd.Series([row["predicted_class"] for row in rows]).value_counts()
        summary = summary.reindex(classes, fill_value=0)
        labels = ["Healthy" if label == HEALTHY_CLASS else
                  label.replace("Grape___", "").replace("_", " ")
                  for label in classes]
        colors = ["#5b9b63" if label == HEALTHY_CLASS else "#d87845"
                  for label in classes]
        figure, axis = plt.subplots(figsize=(9, 5))
        bars = axis.bar(labels, [summary[label] for label in classes], color=colors)
        axis.set_title("ResNet grape leaf prediction summary")
        axis.set_ylabel("Number of images")
        axis.set_xlabel("Predicted class")
        axis.bar_label(bars, padding=3)
        axis.set_ylim(0, max(summary.max(), 1) * 1.15)
        figure.tight_layout()
        graph_path = Path(args.graph) if args.graph else (
            Path(args.output).with_name("prediction_summary.png")
            if args.output else Path.cwd() / "prediction_summary.png"
        )
        graph_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(graph_path, dpi=160)
        plt.close(figure)
        print(f"Saved prediction graph to {graph_path.resolve()}")


if __name__ == "__main__":
    main()
