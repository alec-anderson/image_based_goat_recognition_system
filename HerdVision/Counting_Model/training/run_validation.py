"""Evaluate the saved goat detector and save counts and annotated validation images."""
import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ['YOLO_CONFIG_DIR'] = str(HERE / '.ultralytics')
os.environ['MPLCONFIGDIR'] = str(HERE / '.matplotlib')
os.environ['YOLO_OFFLINE'] = 'true'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,default=HERE.parents[1]/"models/goat_count_best.pt")
    parser.add_argument("--data",type=Path,default=HERE/"prepared/data.yaml")
    parser.add_argument("--images",type=Path,default=HERE.parent/"valid/images")
    parser.add_argument("--output",type=Path,default=HERE/"runs"/("validation_"+datetime.now().strftime("%Y%m%d_%H%M%S")))
    parser.add_argument("--device",default="0")
    args=parser.parse_args()
    import cv2
    from ultralytics import YOLO, settings
    from count_goats import IMAGE_EXTENSIONS, label_count, overlay_count, summarize_counts, validate_model
    from keep_awake import keep_awake

    settings.update({key: False for key in ('sync', 'hub', 'wandb', 'mlflow', 'comet') if key in settings})
    weights = args.weights.resolve()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    images_dir = args.images.resolve()
    labels_dir = images_dir.parent / 'labels'
    images = sorted(p.resolve() for p in images_dir.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise ValueError('No validation images found')
    truth = {p: label_count(labels_dir / p.relative_to(images_dir).with_suffix('.txt')) for p in images}
    output = args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    annotated = output / 'annotated'
    annotated.mkdir()
    manifest = output / 'images.txt'
    manifest.write_text('\n'.join(p.as_posix() for p in images) + '\n', encoding='utf-8')
    model = YOLO(str(weights))
    validate_model(model)
    rows = []
    seen = set()
    print(f'Output folder: {output}', flush=True)
    with keep_awake():
        detection = model.val(data=str(args.data), split='val', imgsz=640,
                              batch=4, device=args.device, workers=0, plots=True, max_det=300,
                              project=str(output), name='detection', exist_ok=False)
        results = model.predict(source=str(manifest), stream=True, conf=0.25, iou=0.7,
                                imgsz=640, device=args.device, max_det=300, classes=[0], save=False, verbose=False)
        for result in results:
            image_path = Path(result.path).resolve()
            if image_path not in truth or image_path in seen:
                raise ValueError(f'Unexpected prediction: {image_path}')
            seen.add(image_path)
            relative = image_path.relative_to(images_dir)
            destination = annotated / relative.parent / (relative.name + '.counted.jpg')
            destination.parent.mkdir(parents=True, exist_ok=True)
            count = len(result.boxes) if result.boxes is not None else 0
            if not cv2.imwrite(str(destination), overlay_count(result, count), [cv2.IMWRITE_JPEG_QUALITY, 92]):
                raise IOError(f'Could not save {destination}')
            rows.append({'image': relative.as_posix(), 'true_count': truth[image_path],
                         'predicted_count': count, 'error': count - truth[image_path],
                         'absolute_error': abs(count - truth[image_path]),
                         'annotated_image': destination.relative_to(output).as_posix()})
            if len(rows) % 50 == 0 or len(rows) == len(images):
                print(f'Annotated and counted {len(rows)}/{len(images)} validation images', flush=True)
    if seen != set(truth):
        raise RuntimeError('Not every validation image produced a prediction')
    rows.sort(key=lambda r: r['image'])
    csv_path = output / 'validation_counts.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = summarize_counts(rows)
    counts.update(confidence_threshold=0.25, nms_iou_threshold=0.7, image_size=640,
                  max_detections_per_image=300, exact_images=sum(r['absolute_error'] == 0 for r in rows),
                  within_one_images=sum(r['absolute_error'] <= 1 for r in rows),
                  within_two_images=sum(r['absolute_error'] <= 2 for r in rows))
    summary = {'state': 'complete', 'split': 'val', 'weights': str(weights), 'output_dir': str(output),
               'detection_metrics': {k: float(v) for k, v in detection.results_dict.items()},
               'count_metrics': counts, 'per_image_csv': str(csv_path), 'annotated_images': len(rows),
               'note': 'This validation split was used for model selection during training; it is not an independent test set.'}
    (output / 'validation_metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
