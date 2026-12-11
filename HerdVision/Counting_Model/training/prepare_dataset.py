"""Audit original YOLO data and create a deduplicated training manifest.

Original images/labels and the validation/test split membership are preserved.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from audit_dataset import IMAGE_EXTENSIONS, audit


def prepare(data_root: Path, output: Path) -> dict:
    data_root = data_root.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = audit(data_root, verify_images=True)
    report_path = output / "dataset_audit.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    fatal = []
    for split, entry in report["splits"].items():
        if not entry["images"]:
            fatal.append(f"{split}: no images")
        for field in ("invalid_rows", "missing_labels", "orphan_labels", "duplicate_image_stems"):
            if entry[field]:
                fatal.append(f"{split}: {field}")
    if report["image_verification"]["unreadable_images"]:
        fatal.append("unreadable images")
    if fatal:
        raise ValueError("Dataset audit failed: " + "; ".join(fatal) + f". See {report_path}")

    exclusions = set(report["recommended_train_exclusions"])
    training = sorted(p for p in (data_root / "train" / "images").rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and p.relative_to(data_root).as_posix() not in exclusions)
    if not training:
        raise ValueError("No training images remain after deduplication")
    manifest = output / "train.txt"
    manifest.write_text("\n".join(p.as_posix() for p in training) + "\n", encoding="utf-8")
    # JSON syntax is valid YAML, and safely preserves Windows paths/spaces.
    config = {
        "path": data_root.as_posix(),
        "train": manifest.as_posix(),
        "val": "valid/images",
        "test": "test/images",
        "nc": 1,
        "names": ["goat"],
    }
    data_yaml = output / "data.yaml"
    data_yaml.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    summary = {
        "data_yaml": str(data_yaml), "train_manifest": str(manifest), "audit_report": str(report_path),
        "original_train_images": report["splits"]["train"]["images"],
        "effective_splits": report["effective_splits"], "warnings": report["warnings"],
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "prepared")
    args = parser.parse_args()
    print(json.dumps(prepare(args.data_root, args.output), indent=2))


if __name__ == "__main__":
    main()
