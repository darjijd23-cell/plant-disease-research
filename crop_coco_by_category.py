#!/usr/bin/env python3
"""Crop every COCO bounding box into one folder per category.

Searches data_root for split folders (train/, valid/, test/, ...) that contain
the annotation file, and writes crops for all splits into:
    out_dir/<category_name>/<split>_<image_stem>_<ann_id>.jpg
"""
import argparse
import json
import os

from PIL import Image


def find_split_dirs(data_root, ann_name):
    """Return every folder under data_root that holds the annotation file."""
    split_dirs = []
    for dirpath, _, filenames in os.walk(data_root):
        if ann_name in filenames:
            split_dirs.append(dirpath)
    return sorted(split_dirs)


def crop_box(img, bbox, margin):
    """Crop a COCO [x, y, w, h] box, expanded by margin * box size, clipped to the image."""
    x, y, w, h = bbox
    dx, dy = w * margin, h * margin
    left = max(0, int(round(x - dx)))
    top = max(0, int(round(y - dy)))
    right = min(img.width, int(round(x + w + dx)))
    bottom = min(img.height, int(round(y + h + dy)))
    if right <= left or bottom <= top:
        return None
    return img.crop((left, top, right, bottom))


def process_split(split_dir, ann_path, out_dir, margin, data_root):
    with open(ann_path) as f:
        coco = json.load(f)

    cat_names = {c["id"]: c["name"] for c in coco["categories"]}
    images = {im["id"]: im for im in coco["images"]}

    anns_by_image = {}
    for a in coco["annotations"]:
        anns_by_image.setdefault(a["image_id"], []).append(a)

    split_name = os.path.relpath(split_dir, data_root).replace(os.sep, "_")
    if split_name == ".":
        split_name = "data"

    counts = {}
    skipped = 0
    for image_id, anns in anns_by_image.items():
        im_info = images[image_id]
        img_path = split_dir + "/" + im_info["file_name"]
        if not os.path.exists(img_path):
            print(f"  missing image: {img_path}")
            skipped += len(anns)
            continue

        stem = os.path.splitext(im_info.get("extra", {}).get("name", im_info["file_name"]))[0]
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            for a in anns:
                crop = crop_box(img, a["bbox"], margin)
                if crop is None:
                    skipped += 1
                    continue
                cat = cat_names[a["category_id"]]
                cat_dir = out_dir + "/" + cat
                os.makedirs(cat_dir, exist_ok=True)
                crop.save(cat_dir + "/" + f"{split_name}_{stem}_{a['id']}.jpg", quality=95)
                counts[cat] = counts.get(cat, 0) + 1

    print(f"{split_name}: {sum(counts.values())} crops, {skipped} skipped")
    for cat in sorted(counts):
        print(f"  {cat}: {counts[cat]}")
    return counts


def main():
    parser = argparse.ArgumentParser(description="Crop COCO boxes into one folder per category.")
    parser.add_argument("--data_root", type=str, required=True,
                        help="Dataset root; searched for split folders containing the annotation file")
    parser.add_argument("--ann", type=str, default="_annotations.coco.json",
                        help="Annotation file name inside each split folder")
    parser.add_argument("--out_dir", type=str, required=True,
                        help="Output folder; one subfolder per category is created here")
    parser.add_argument("--margin", type=float, default=0.1,
                        help="Fraction of box width/height added on each side (0 = exact box)")
    args = parser.parse_args()

    if os.path.abspath(args.out_dir).startswith(os.path.abspath(args.data_root) + os.sep):
        parser.error("--out_dir must be outside --data_root so existing data is never touched")

    split_dirs = find_split_dirs(args.data_root, args.ann)
    if not split_dirs:
        parser.error(f"no {args.ann} found under {args.data_root}")

    totals = {}
    for split_dir in split_dirs:
        counts = process_split(split_dir, split_dir + "/" + args.ann, args.out_dir,
                               args.margin, args.data_root)
        for cat, n in counts.items():
            totals[cat] = totals.get(cat, 0) + n

    print("Total per category:")
    for cat in sorted(totals):
        print(f"  {cat}: {totals[cat]}")


if __name__ == "__main__":
    main()
