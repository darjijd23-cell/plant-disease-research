"""Create a balanced PlantVillage subset for Apple, Grape, Tomato, and Strawberry diseases."""

import argparse
import csv
import random
import shutil
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PLANTS = ("Apple", "Grape", "Tomato", "Strawberry")


def selected_class_folders(dataset_root: Path, class_names: list[str] | None) -> list[Path]:
    """Return requested disease folders, or explicitly requested class folders."""
    folders = []
    for folder in dataset_root.iterdir():
        if not folder.is_dir() or "___" not in folder.name:
            continue
        plant, category = folder.name.split("___", maxsplit=1)
        if class_names and folder.name in class_names:
            folders.append(folder)
        elif not class_names and plant in PLANTS and category.lower() != "healthy":
            folders.append(folder)
    return sorted(folders, key=lambda path: path.name.lower())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        required=True,
        help="PlantVillage raw/color directory containing the class folders.",
    )
    parser.add_argument(
        "--output",
        default="plantvillage_disease_subset_200",
        help="Directory that will receive class folders and the CSV manifest.",
    )
    parser.add_argument("--per-class", type=int, default=200, help="Images sampled from each disease class.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed used for reproducible selection.")
    parser.add_argument("--class-name", action="append", help="Explicit class folder to add; may be repeated.")
    parser.add_argument("--append", action="store_true", help="Add only new class folders to an existing subset.")
    args = parser.parse_args()

    source_root = Path(args.dataset).expanduser().resolve()
    output_root = Path(args.output).expanduser().resolve()
    if not source_root.is_dir():
        parser.error(f"Dataset folder does not exist: {source_root}")
    if args.per_class < 1:
        parser.error("--per-class must be at least 1")
    if output_root.exists() and not args.append:
        parser.error(f"Output already exists: {output_root}. Choose a new --output path or use --append.")
    if args.append and not output_root.exists():
        parser.error(f"Cannot append because output does not exist: {output_root}")

    class_folders = selected_class_folders(source_root, args.class_name)
    if not class_folders:
        raise RuntimeError("No requested PlantVillage class folders were found.")

    rng = random.Random(args.seed)
    selected_by_class: dict[str, list[Path]] = {}
    for folder in class_folders:
        images = sorted(
            (path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda path: path.name.lower(),
        )
        if len(images) < args.per_class:
            raise RuntimeError(f"{folder.name} has {len(images)} images; needs {args.per_class}.")
        selected_by_class[folder.name] = rng.sample(images, args.per_class)

    output_root.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for class_name, images in selected_by_class.items():
        destination_class = output_root / class_name
        if destination_class.exists():
            raise RuntimeError(f"Destination class folder already exists: {destination_class}")
        destination_class.mkdir()
        for source_path in images:
            destination_path = destination_class / source_path.name
            shutil.copy2(source_path, destination_path)
            manifest_rows.append({
                "plant": class_name.split("___", maxsplit=1)[0],
                "disease_class": class_name,
                "source_image": str(source_path),
                "subset_image": str(destination_path),
            })

    manifest_path = output_root / "manifest.csv"
    append_manifest = args.append and manifest_path.exists()
    with manifest_path.open("a" if append_manifest else "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["plant", "disease_class", "source_image", "subset_image"])
        if not append_manifest:
            writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Created {output_root}")
    print(f"Classes: {len(selected_by_class)} | Images: {len(manifest_rows)} | Per class: {args.per_class}")
    for class_name in selected_by_class:
        print(f"  {class_name}: {len(selected_by_class[class_name])}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
