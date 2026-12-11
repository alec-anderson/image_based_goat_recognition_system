"""Create a body-only snapshot from nonempty body annotations; exclude unknown images."""
import argparse
import csv
import hashlib
import math
import random
import shutil
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps
from body_runtime import DATASET, HERE, write_json

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-class", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = HERE / "prepared"
    if output.exists():
        raise FileExistsError("Prepared snapshot already exists. Preserve it; use a new version for updated annotations.")
    all_images = sorted(p for p in (DATASET / "images").rglob("*") if p.suffix.lower() in EXTENSIONS and p.is_file())
    by_relative = {}
    for image in all_images:
        key = image.relative_to(DATASET / "images").with_suffix("").as_posix()
        if key in by_relative:
            raise ValueError(f"Ambiguous image stem: {key}")
        by_relative[key] = image
    records = []
    skipped = []
    for label in sorted((DATASET / "labels").rglob("*.txt")):
        key = label.relative_to(DATASET / "labels").with_suffix("").as_posix()
        if key not in by_relative:
            raise FileNotFoundError(f"Label has no image: {label}")
        rows = []
        for lineno, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            values = [float(x) for x in line.split()]
            if len(values) != 5 or not all(math.isfinite(x) for x in values):
                raise ValueError(f"Invalid detection row: {label}:{lineno}")
            cls, x, y, w, h = values
            if cls != int(cls) or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError(f"Invalid box: {label}:{lineno}")
            if int(cls) == args.source_class:
                row = (x, y, w, h)
                if row not in rows:
                    rows.append(row)
        if not rows:
            skipped.append(key)
            continue
        image = by_relative[key]
        with Image.open(image) as im:
            im.load()
            im = ImageOps.exif_transpose(im)
            width, height = im.size
            pixels = list(im.convert("L").resize((9, 8)).getdata())
            dhash = sum((pixels[y*9+x] > pixels[y*9+x+1]) << (y*8+x) for y in range(8) for x in range(8))
        records.append({"image": image, "label": label, "rows": rows, "width": width, "height": height,
                        "sha256": hashlib.sha256(image.read_bytes()).hexdigest(), "dhash": dhash})
    if len(records) < 10:
        raise ValueError("Too few labeled body images for a development split.")
    if len({r["image"].name for r in records}) != len(records):
        raise ValueError("Image basenames are not unique; revise snapshot naming before preparing.")
    parent = list(range(len(records)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    similar_pairs = []
    for i, a in enumerate(records):
        for j in range(i + 1, len(records)):
            b = records[j]
            ratio_a, ratio_b = a["width"]/a["height"], b["width"]/b["height"]
            distance = (a["dhash"] ^ b["dhash"]).bit_count()
            if a["sha256"] == b["sha256"] or (distance <= 5 and abs(ratio_a-ratio_b)/max(ratio_a,ratio_b) < 0.08):
                parent[find(j)] = find(i)
                similar_pairs.append({"a":a["image"].name, "b":b["image"].name, "dhash_distance":distance})
    groups = {}
    for i in range(len(records)):
        groups.setdefault(find(i), []).append(i)
    groups = list(groups.values())
    random.Random(args.seed).shuffle(groups)
    target = round(len(records)*0.2)
    validation = set()
    for group in groups:
        if len(validation) < target:
            validation.update(group)
    if not validation or len(validation) == len(records):
        raise ValueError("Cannot form disjoint development splits.")
    output.mkdir()
    manifest_rows = []
    for i, r in enumerate(records):
        split = "val" if i in validation else "train"
        image_out = output / "images" / split / r["image"].name
        label_out = output / "labels" / split / (r["image"].stem + ".txt")
        image_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r["image"], image_out)
        label_out.write_text("".join("0 " + " ".join(f"{v:.8f}" for v in row) + "\n" for row in r["rows"]), encoding="utf-8")
        manifest_rows.append({"split": split, "source_image": str(r["image"]), "source_label": str(r["label"]),
                              "prepared_image": str(image_out), "boxes": len(r["rows"]), "sha256": r["sha256"], "group":find(i)})
    train_hashes = {r["sha256"] for r in manifest_rows if r["split"] == "train"}
    val_hashes = {r["sha256"] for r in manifest_rows if r["split"] == "val"}
    assert not train_hashes & val_hashes
    for group in groups:
        assert len({i in validation for i in group}) == 1
    labeled_sources = {r["image"] for r in records}
    # A label file without body boxes is also unknown, not an assumed negative.
    unlabeled = [p for p in all_images if p not in labeled_sources]
    (output / "unlabeled.txt").write_text("".join(p.as_posix()+"\n" for p in unlabeled), encoding="utf-8")
    with (output / "split_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    write_json(output / "data.yaml", {"path":output.as_posix(), "train":"images/train", "val":"images/val",
                                     "nc":1, "names":["body"]})
    report = {"source_images":len(all_images), "labeled_images":len(records), "body_boxes":sum(len(r["rows"]) for r in records),
              "unlabeled_images_excluded":len(unlabeled), "source_class":args.source_class, "training_class":0,
              "seed":args.seed, "splits":dict(Counter(r["split"] for r in manifest_rows)),
              "split_boxes":{s:sum(r["boxes"] for r in manifest_rows if r["split"]==s) for s in ("train","val")},
              "similar_pairs_kept_together":similar_pairs, "skipped_labels_without_body":skipped,
              "note":"Development validation only. Exact/dHash grouping cannot prove independence of source sessions or animals. All visible labelable bodies in each selected image are assumed annotated."}
    write_json(output / "dataset_audit.json", report)
    print(__import__("json").dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
