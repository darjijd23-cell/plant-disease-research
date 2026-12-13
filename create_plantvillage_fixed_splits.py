"""Create auditable stratified train, validation, and test manifests for the 200-image subset."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PLANTS = ("Apple", "Strawberry", "Tomato")


def collect_records(dataset_root: Path, plant: str) -> pd.DataFrame:
    records = []
    for class_dir in sorted(dataset_root.iterdir(), key=lambda path: path.name.lower()):
        if not class_dir.is_dir() or not class_dir.name.startswith(f"{plant}___"):
            continue
        for image_path in sorted(class_dir.iterdir(), key=lambda path: path.name.lower()):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                records.append({"image_path": str(image_path.resolve()), "label": class_dir.name})
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="plantvillage_disease_subset_200")
    parser.add_argument("--output", default="plantvillage_200_fixed_splits")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset_root = Path(args.dataset).resolve()
    output_root = Path(args.output).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    all_summary = []
    for plant in PLANTS:
        records = collect_records(dataset_root, plant)
        if records.empty:
            raise RuntimeError(f"No {plant} images found under {dataset_root}")
        counts = records.label.value_counts()
        if counts.nunique() != 1:
            raise RuntimeError(f"{plant} classes are not balanced:\n{counts.to_string()}")
        train, held_out = train_test_split(records, test_size=0.30, random_state=args.seed, stratify=records.label)
        validation, test = train_test_split(held_out, test_size=0.50, random_state=args.seed, stratify=held_out.label)
        split_dir = output_root / plant.lower()
        split_dir.mkdir(exist_ok=True)
        for name, frame in (("train", train), ("validation", validation), ("test", test)):
            frame.sort_values(["label", "image_path"]).to_csv(split_dir / f"{name}.csv", index=False)
            for label, value in frame.label.value_counts().sort_index().items():
                all_summary.append({"plant": plant, "split": name, "class": label, "images": int(value)})
        split_paths = [set(frame.image_path) for frame in (train, validation, test)]
        if split_paths[0] & split_paths[1] or split_paths[0] & split_paths[2] or split_paths[1] & split_paths[2]:
            raise RuntimeError(f"Overlap detected in {plant} split manifests")
        print(f"{plant}: train={len(train)}, validation={len(validation)}, test={len(test)}, overlap=0")
    pd.DataFrame(all_summary).to_csv(output_root / "split_summary.csv", index=False)
    print(f"Saved fixed manifests to {output_root}")


if __name__ == "__main__":
    main()
