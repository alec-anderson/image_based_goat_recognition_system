"""Read-only YOLO detection audit; writes only the requested JSON report."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".dng", ".mpo", ".pfm", ".heic"}


def audit(root: Path, verify_images: bool = False) -> dict:
    report = {"dataset_root": str(root), "splits": {}}
    sizes = defaultdict(list)
    source_groups = defaultdict(Counter)
    names = defaultdict(list)
    unreadable_images = []
    image_dimensions = Counter()
    if verify_images:
        from PIL import Image
    for split in ("train", "valid", "test"):
        images = sorted(p for p in (root / split / "images").rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        labels = sorted((root / split / "labels").rglob("*.txt"))
        image_map = {p.stem: p for p in images}
        label_map = {p.stem: p for p in labels}
        invalid, outside, duplicates, empty = [], [], [], []
        classes = Counter()
        total_bytes = 0
        boxes = 0
        for image_index, p in enumerate(images, 1):
            size = p.stat().st_size
            total_bytes += size
            sizes[size].append(p)
            names[p.name].append(split)
            if "@" in p.stem:
                source_groups[p.stem.rsplit("@", 1)[0]][split] += 1
            if verify_images:
                try:
                    with Image.open(p) as im:
                        image_dimensions[f"{im.width}x{im.height}"] += 1
                        im.verify()
                except Exception as exc:
                    unreadable_images.append({"image": p.relative_to(root).as_posix(), "error": str(exc)})
                if image_index % 500 == 0 or image_index == len(images):
                    print(f"Verified {split}: {image_index}/{len(images)} images", file=sys.stderr, flush=True)
        for p in labels:
            rows = p.read_text(encoding="utf-8-sig").splitlines()
            if not any(row.strip() for row in rows):
                empty.append(p.name)
            seen = set()
            for lineno, row in enumerate(rows, 1):
                if not row.strip():
                    continue
                location = {"label": p.name, "line": lineno}
                fields = row.split()
                if len(fields) != 5:
                    invalid.append({**location, "reason": "expected 5 columns", "text": row})
                    continue
                try:
                    values = tuple(float(x) for x in fields)
                except ValueError:
                    invalid.append({**location, "reason": "non-numeric value", "text": row})
                    continue
                cls, x, y, w, h = values
                boxes += 1
                classes[str(cls)] += 1
                if not all(math.isfinite(v) for v in values) or cls != 0 or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    invalid.append({**location, "reason": "class/coordinate range", "values": values})
                if x - w / 2 < -1e-5 or y - h / 2 < -1e-5 or x + w / 2 > 1 + 1e-5 or y + h / 2 > 1 + 1e-5:
                    outside.append({**location, "values": values})
                if values in seen:
                    duplicates.append(location)
                seen.add(values)
        report["splits"][split] = {
            "images": len(images), "labels": len(labels), "boxes": boxes,
            "classes": dict(classes), "image_bytes": total_bytes,
            "extensions": dict(Counter(p.suffix.lower() for p in images)),
            "missing_labels": sorted(set(image_map) - set(label_map)),
            "orphan_labels": sorted(set(label_map) - set(image_map)),
            "empty_labels": empty, "invalid_rows": invalid,
            "out_of_image_boxes": outside, "duplicate_rows": duplicates,
            "duplicate_image_stems": len(images) - len(image_map),
        }
    # Exact duplicates must have equal sizes, so hash only those candidates.
    hashes = defaultdict(list)
    candidate_bytes = 0
    candidate_files = 0
    for paths in sizes.values():
        if len(paths) > 1:
            for p in paths:
                with p.open("rb") as file:
                    digest = hashlib.file_digest(file, "sha256").hexdigest()
                hashes[digest].append(p)
                candidate_files += 1
                candidate_bytes += p.stat().st_size
    duplicate_groups = []
    train_exclusions = []
    for digest, paths in hashes.items():
        if len(paths) <= 1:
            continue
        relpaths = [p.relative_to(root) for p in paths]
        splits = {p.parts[0] for p in relpaths}
        label_texts = []
        for p in relpaths:
            label = root / p.parts[0] / "labels" / (p.stem + ".txt")
            label_texts.append(label.read_text(encoding="utf-8-sig").strip())
        duplicate_groups.append({
            "sha256": digest, "images": [p.as_posix() for p in relpaths],
            "cross_split": len(splits) > 1,
            "identical_label_text": len(set(label_texts)) == 1,
        })
        training = sorted(p.as_posix() for p in relpaths if p.parts[0] == "train")
        train_exclusions.extend(training if len(splits) > 1 else training[1:])
    report.update({
        "matching_names_across_splits": {k: v for k, v in names.items() if len(set(v)) > 1},
        "exact_duplicate_groups": duplicate_groups,
        "recommended_train_exclusions": sorted(train_exclusions),
        "image_verification": {
            "performed": verify_images, "method": "Pillow Image.verify (not full pixel decode)",
            "unreadable_images": unreadable_images, "dimensions": dict(image_dimensions),
        },
        "duplicate_hash_scan": {"candidate_files": candidate_files, "candidate_bytes": candidate_bytes, "algorithm": "sha256"},
        "filename_source_groups": {k: dict(v) for k, v in sorted(source_groups.items())},
        "shared_filename_source_group_count": sum(len(v) > 1 for v in source_groups.values()),
        "notes": [
            "Audit checks image filenames and sizes, label syntax/ranges, and exact file duplicates. Optional Pillow verification does not fully decode pixels.",
            "Source groups use the filename prefix before the final @. Shared groups suggest related frames/sessions across splits; visual similarity was not quantified.",
            "Recommended training exclusions retain held-out images and one copy of train-only duplicates. No dataset files were modified.",
        ],
    })
    excluded_box_count = sum(len([line for line in (root / "train" / "labels" / (Path(p).stem + ".txt")).read_text(encoding="utf-8-sig").splitlines() if line.strip()]) for p in train_exclusions)
    report["effective_splits"] = {
        split: {"images": entry["images"] - (len(train_exclusions) if split == "train" else 0), "boxes": entry["boxes"] - (excluded_box_count if split == "train" else 0)}
        for split, entry in report["splits"].items()
    }
    report["warnings"] = []
    cross_count = sum(g["cross_split"] for g in duplicate_groups)
    if duplicate_groups:
        report["warnings"].append(f"Found {len(duplicate_groups)} exact duplicate image groups ({cross_count} across splits); exclude {len(train_exclusions)} training images using the generated manifest.")
    outside_count = sum(len(entry["out_of_image_boxes"]) for entry in report["splits"].values())
    if outside_count:
        report["warnings"].append(f"{outside_count} boxes extend slightly beyond image boundaries; original labels are preserved.")
    if report["shared_filename_source_group_count"]:
        report["warnings"].append(f"{report['shared_filename_source_group_count']} filename source groups occur in multiple splits. Related frames/sessions may produce optimistic evaluation metrics; exact deduplication does not address visual similarity.")
    if unreadable_images:
        report["warnings"].append(f"{len(unreadable_images)} images failed Pillow verification.")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("dataset_audit.json"))
    parser.add_argument("--verify-images", action="store_true")
    args = parser.parse_args()
    report = audit(args.data_root, verify_images=args.verify_images)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "splits": {k: {field: v[field] for field in ("images", "labels", "boxes", "image_bytes")} for k, v in report["splits"].items()},
        "duplicate_groups": len(report["exact_duplicate_groups"]),
        "cross_split_duplicate_groups": sum(g["cross_split"] for g in report["exact_duplicate_groups"]),
        "recommended_train_exclusions": len(report["recommended_train_exclusions"]),
    }, indent=2))


if __name__ == "__main__":
    main()
