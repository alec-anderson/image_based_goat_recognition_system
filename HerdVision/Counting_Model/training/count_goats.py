"""Detect and count goats using a locally trained single-class checkpoint.

Video output reports goats visible in each frame, not unique goats over time.
The same confidence/NMS settings are recorded with predictions and test metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".mpo", ".dng", ".pfm", ".heic"}
VIDEO_EXTENSIONS = {".asf", ".avi", ".gif", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".ts", ".wmv", ".webm"}


def validate_settings(conf: float, iou: float, imgsz: int, max_det: int) -> None:
    if not (0 <= conf <= 1 and 0 <= iou <= 1):
        raise ValueError("Confidence and IoU thresholds must be between 0 and 1.")
    if imgsz <= 0 or max_det <= 0:
        raise ValueError("Image size and maximum detections must be positive.")


def validate_model(model) -> None:
    names = model.names
    if isinstance(names, list):
        names = dict(enumerate(names))
    if names != {0: "goat"} or model.task != "detect":
        raise ValueError(f"Expected a single-class goat detector; got task={model.task!r}, names={names!r}.")


def summarize_counts(rows: list[dict]) -> dict:
    """Compute count error; positive bias means overcounting."""
    if not rows:
        raise ValueError("No images were evaluated.")
    errors = [row["predicted_count"] - row["true_count"] for row in rows]
    return {
        "images": len(rows),
        "mean_absolute_error": sum(abs(error) for error in errors) / len(errors),
        "root_mean_squared_error": math.sqrt(sum(error ** 2 for error in errors) / len(errors)),
        "mean_bias": sum(errors) / len(errors),
        "exact_count_accuracy": sum(error == 0 for error in errors) / len(errors),
        "total_ground_truth_instances": sum(row["true_count"] for row in rows),
        "total_predicted_instances": sum(row["predicted_count"] for row in rows),
    }


def label_count(label: Path) -> int:
    if not label.is_file():
        raise FileNotFoundError(f"Missing ground-truth label: {label}")
    count = 0
    for number, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Expected 5 YOLO detection columns in {label}:{number}")
        values = [float(value) for value in fields]
        if values[0] != 0 or not all(math.isfinite(value) for value in values):
            raise ValueError(f"Expected finite single-class goat label in {label}:{number}")
        count += 1
    return count


def evaluate_counts(model, images_dir, output_dir, conf=0.25, iou=0.7, imgsz=640, device="0", max_det=300) -> dict:
    """Compare predicted and annotated image counts without tuning on this split.

    `images_dir` must have an adjacent `labels` folder in YOLO format. Writes
    `test_counts.csv`, `count_metrics.json`, and the evaluated image manifest.
    Model must already be loaded from the locally trained goat checkpoint.
    """
    validate_settings(conf, iou, imgsz, max_det)
    validate_model(model)
    images_dir = Path(images_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if not images_dir.is_dir():
        raise NotADirectoryError(images_dir)
    images = sorted(path for path in images_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise ValueError(f"No images found in {images_dir}")
    truth = {
        image: label_count(images_dir.parent / "labels" / image.relative_to(images_dir).with_suffix(".txt"))
        for image in images
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "count_evaluation_images.txt"
    manifest.write_text("\n".join(image.as_posix() for image in images) + "\n", encoding="utf-8")
    rows = []
    seen = set()
    results = model.predict(source=str(manifest), stream=True, conf=conf, iou=iou,
                            imgsz=imgsz, device=device, max_det=max_det, classes=[0],
                            save=False, verbose=False)
    for result in results:
        image = Path(result.path).resolve()
        if image not in truth or image in seen:
            raise ValueError(f"Unexpected or repeated prediction path: {image}")
        seen.add(image)
        predicted = len(result.boxes) if result.boxes is not None else 0
        rows.append({"image": image.relative_to(images_dir).as_posix(),
                     "true_count": truth[image], "predicted_count": predicted,
                     "error": predicted - truth[image], "absolute_error": abs(predicted - truth[image])})
    if seen != set(truth):
        raise RuntimeError(f"Only {len(seen)} of {len(truth)} test images produced predictions.")
    rows.sort(key=lambda row: row["image"])
    csv_path = output_dir / "test_counts.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = {**summarize_counts(rows), "confidence_threshold": conf, "nms_iou_threshold": iou,
               "max_detections_per_image": max_det, "image_size": imgsz,
               "per_image_csv": str(csv_path), "images_dir": str(images_dir),
               "note": "Per-image visible goat counts; confidence threshold was fixed before test evaluation."}
    (output_dir / "count_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def overlay_count(result, count):
    import cv2

    annotated = result.plot()
    height, width = annotated.shape[:2]
    scale = max(0.4, min(width / 800, 1.5))
    thickness = max(1, round(scale * 2))
    text = f"Goats: {count}"
    (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.rectangle(annotated, (0, 0), (min(width - 1, text_width + 20), min(height - 1, text_height + baseline + 20)), (25, 25, 25), -1)
    cv2.putText(annotated, text, (10, text_height + 10), cv2.FONT_HERSHEY_SIMPLEX, scale, (80, 255, 80), thickness, cv2.LINE_AA)
    return annotated


def predict_counts(model, source: Path, output: Path, conf=0.25, iou=0.7, imgsz=640, device="0", max_det=300) -> Path:
    import cv2

    validate_settings(conf, iou, imgsz, max_det)
    validate_model(model)
    source = Path(source).resolve()
    output = Path(output).resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output folder must be new or empty: {output}")
    candidates = sorted(source.rglob("*")) if source.is_dir() else [source]
    files = [path for path in candidates if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS]
    if not files:
        raise ValueError(f"No supported images or videos found in {source}")
    base = source if source.is_dir() else source.parent
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "counts.csv"
    settings = {"confidence_threshold": conf, "nms_iou_threshold": iou, "image_size": imgsz,
                "max_detections_per_image": max_det, "source": str(source),
                "note": "Video counts are goats visible in each processed frame, not unique goats across time. Saved videos have no audio."}
    (output / "counting_settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        csv_writer = csv.DictWriter(handle, fieldnames=["source", "media_type", "frame_index", "goat_count", "confidence_threshold", "nms_iou_threshold", "max_detections"])
        csv_writer.writeheader()
        for path in files:
            is_video = path.suffix.lower() in VIDEO_EXTENSIONS
            relative = path.relative_to(base)
            # Preserve the original extension in output names to avoid stem collisions.
            target = output / "annotated" / relative.parent / (relative.name + (".counted.mp4" if is_video else ".counted.png"))
            target.parent.mkdir(parents=True, exist_ok=True)
            fps = 30.0
            if is_video:
                capture = cv2.VideoCapture(str(path))
                if not capture.isOpened():
                    capture.release()
                    raise RuntimeError(f"Cannot open video: {path}")
                measured_fps = capture.get(cv2.CAP_PROP_FPS)
                capture.release()
                if math.isfinite(measured_fps) and measured_fps > 0:
                    fps = measured_fps
            video_writer = None
            results = model.predict(source=str(path), stream=True, conf=conf, iou=iou,
                                    imgsz=imgsz, device=device, max_det=max_det, classes=[0],
                                    save=False, verbose=False, vid_stride=1)
            frame_count = 0
            try:
                for frame_count, result in enumerate(results, 1):
                    count = len(result.boxes) if result.boxes is not None else 0
                    annotated = overlay_count(result, count)
                    if is_video:
                        if video_writer is None:
                            height, width = annotated.shape[:2]
                            video_writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                            if not video_writer.isOpened():
                                raise RuntimeError(f"Cannot create annotated video: {target}")
                        video_writer.write(annotated)
                    elif not cv2.imwrite(str(target), annotated):
                        raise RuntimeError(f"Cannot save annotated image: {target}")
                    csv_writer.writerow({"source": relative.as_posix(), "media_type": "video" if is_video else "image",
                                         "frame_index": frame_count if is_video else "", "goat_count": count,
                                         "confidence_threshold": conf, "nms_iou_threshold": iou, "max_detections": max_det})
                    handle.flush()
            finally:
                if video_writer is not None:
                    video_writer.release()
                if hasattr(results, "close"):
                    results.close()
            if frame_count == 0:
                raise RuntimeError(f"No predictions produced for {path}")
            print(f"Counted {relative}: {frame_count} {'frames' if is_video else 'image'}", flush=True)
    return csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path, help="Existing best.pt trained on the goat dataset")
    parser.add_argument("--source", required=True, type=Path, help="Local image, video, or folder")
    parser.add_argument("--output", type=Path, default=HERE / "count_predictions", help="New or empty output folder")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--max-det", type=int, default=300)
    args = parser.parse_args()
    weights = args.weights.resolve()
    if not weights.is_file() or weights.suffix.lower() != ".pt":
        parser.error("--weights must point to an existing locally trained .pt file; pretrained weights are never downloaded.")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(HERE / ".ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".matplotlib"))
    os.environ["YOLO_OFFLINE"] = "true"
    from ultralytics import YOLO, settings

    settings.update({key: False for key in ("sync", "hub", "wandb", "mlflow", "comet") if key in settings})
    model = YOLO(str(weights))
    csv_path = predict_counts(model, args.source, args.output, args.conf, args.iou, args.imgsz, args.device, args.max_det)
    print(f"Counts: {csv_path}")
    print("Video rows report visible goats per frame; they do not measure unique goats over time.")


if __name__ == "__main__":
    main()
