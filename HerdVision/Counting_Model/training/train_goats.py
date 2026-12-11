"""Train a single-class goat detector from scratch and evaluate detection/counting."""

import argparse
import json
import multiprocessing
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(HERE / ".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".matplotlib"))
# Training uses the installed model architecture and local data only.
os.environ["YOLO_OFFLINE"] = "true"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "prepared" / "data.yaml")
    parser.add_argument("--model", default="yolo11s.yaml", help="YOLO architecture YAML; fresh runs reject weight files")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--name", default="goat_count_scratch")
    parser.add_argument("--count-conf", type=float, default=0.25, help="Fixed confidence threshold for count evaluation")
    parser.add_argument("--count-iou", type=float, default=0.7, help="NMS IoU threshold for count evaluation")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--resume", type=Path, help="Resume an interrupted run from weights/last.pt")
    parser.add_argument("--smoke", action="store_true", help="One epoch on 1 percent of train; no test evaluation")
    parser.add_argument("--evaluate", type=Path, help="Evaluate an existing best.pt on test without training")
    return parser.parse_args()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def main():
    args = parse_args()
    if args.resume and args.evaluate:
        raise ValueError("Choose either --resume or --evaluate")
    if args.smoke and (args.resume or args.evaluate):
        raise ValueError("--smoke is only for a new scratch run")
    if not (args.resume or args.evaluate) and Path(args.model).suffix.lower() not in (".yaml", ".yml"):
        raise ValueError("Fresh runs require an architecture YAML, not pretrained weights. Use yolo11s.yaml.")
    if not 0 <= args.count_conf <= 1 or not 0 <= args.count_iou <= 1 or args.max_det < 1:
        raise ValueError("Count thresholds must be between 0 and 1; --max-det must be positive")
    args.data = args.data.resolve()
    if args.resume:
        args.resume = args.resume.resolve()
    if args.evaluate:
        args.evaluate = args.evaluate.resolve()
    if Path(args.model).is_file():
        args.model = str(Path(args.model).resolve())
    os.chdir(HERE)
    if Path(args.name).name != args.name or args.name in (".", ".."):
        raise ValueError("--name must be a simple run folder name")
    status_path = HERE / "logs" / f"{args.name}.status.json"
    status = {"state": "starting", "pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat()}

    def update(**changes):
        status.update(changes, updated_utc=datetime.now(timezone.utc).isoformat())
        write_json(status_path, status)

    update()
    try:
        import torch
        import ultralytics
        from ultralytics.utils import YAML
        from ultralytics import YOLO, settings

        settings.update({key: False for key in ("sync", "hub", "wandb", "mlflow", "comet") if key in settings})
        if args.device != "cpu" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Run setup_training.ps1 to install GPU PyTorch, or pass --device cpu explicitly.")
        if not args.data.is_file():
            raise FileNotFoundError(f"Missing {args.data}. Run prepare_dataset.py first (see README_TRAINING.md).")
        data_config = YAML.load(args.data)
        if data_config.get("nc", 1) != 1 or data_config.get("names") not in (["goat"], {0: "goat"}):
            raise ValueError("This project requires exactly one class, 0: goat")
        print(f"Python {sys.version.split()[0]}, Ultralytics {ultralytics.__version__}, PyTorch {torch.__version__}", flush=True)
        if args.device != "cpu":
            print(f"GPU: {torch.cuda.get_device_name(int(args.device))}", flush=True)

        def progress(trainer):
            epoch = trainer.epoch + 1
            update(state="training", epoch=epoch, epochs=trainer.epochs,
                   save_dir=str(trainer.save_dir), metrics=trainer.metrics)
            print(f"CHECKPOINT: epoch {epoch}/{trainer.epochs}; {trainer.save_dir}", flush=True)

        if args.evaluate:
            best = args.evaluate
            if not best.is_file():
                raise FileNotFoundError(best)
            save_dir = HERE / "runs" / (args.name + "_evaluation")
        else:
            if args.resume:
                if not args.resume.is_file():
                    raise FileNotFoundError(args.resume)
                model = YOLO(str(args.resume))
                model.add_callback("on_fit_epoch_end", progress)
                update(state="training", resume=str(args.resume))
                model.train(resume=True, device=args.device, workers=args.workers, batch=args.batch)
            else:
                target = HERE / "runs" / args.name
                if target.exists():
                    raise FileExistsError(f"Run already exists: {target}. Use --resume or a different --name.")
                model = YOLO(args.model)
                model.add_callback("on_fit_epoch_end", progress)
                update(state="training", model=args.model, data=str(args.data), initialization="random", pretrained=False)
                print("Starting a new goat detection/counting model with random weights.", flush=True)
                model.train(
                    data=str(args.data), epochs=1 if args.smoke else args.epochs,
                    imgsz=args.imgsz, batch=args.batch, device=args.device,
                    workers=args.workers, project=str(HERE / "runs"), name=args.name,
                    patience=args.patience, pretrained=False, optimizer="auto",
                    # Some Ultralytics versions use a stock model for the AMP check.
                    # Full precision avoids that compatibility check entirely.
                    seed=42, deterministic=True, amp=False, cache=False,
                    save=True, save_period=10, plots=True, val=True,
                    max_det=args.max_det,
                    close_mosaic=0 if args.smoke else min(10, args.epochs),
                    fraction=0.01 if args.smoke else 1.0,
                )
            save_dir = Path(model.trainer.save_dir)
            best = save_dir / "weights" / "best.pt"
        if not best.is_file():
            raise FileNotFoundError(f"Training produced no best checkpoint: {best}")
        if args.smoke:
            update(state="smoke_complete", best=str(best), save_dir=str(save_dir))
            print(f"Smoke check passed. Checkpoint: {best}", flush=True)
            return

        update(state="evaluating_test", best=str(best))
        detector = YOLO(str(best))
        metrics = detector.val(
            data=str(args.data), split="test", imgsz=args.imgsz, batch=args.batch,
            device=args.device, workers=args.workers, plots=True,
            max_det=args.max_det,
            project=str(save_dir), name="test", exist_ok=False,
        )
        result = {"best_weights": str(best), "split": "test",
                  "metrics": {key: float(value) for key, value in metrics.results_dict.items()},
                  "evaluation_dir": str(metrics.save_dir), "speed_ms_per_image": metrics.speed}
        write_json(save_dir / "test_metrics.json", result)
        from count_goats import evaluate_counts

        test_images = Path(data_config["test"])
        if not test_images.is_absolute():
            dataset_root = Path(data_config["path"])
            if not dataset_root.is_absolute():
                dataset_root = args.data.parent / dataset_root
            test_images = dataset_root / test_images
        update(state="evaluating_counts", best=str(best))
        count_metrics = evaluate_counts(
            detector, test_images, save_dir / "count_test", conf=args.count_conf,
            iou=args.count_iou, imgsz=args.imgsz, device=args.device, max_det=args.max_det,
        )
        result["count_metrics"] = count_metrics
        write_json(save_dir / "test_metrics.json", result)
        update(state="complete", **result)
        print(json.dumps(result, indent=2), flush=True)
    except BaseException as exc:
        update(state="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        traceback.print_exc()
        raise


if __name__ == "__main__":
    multiprocessing.freeze_support()
    from keep_awake import keep_awake
    with keep_awake():
        main()
