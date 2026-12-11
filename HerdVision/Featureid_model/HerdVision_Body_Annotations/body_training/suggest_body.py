"""Export review-only body suggestions separately from human annotations."""
import argparse
import csv
import json
from pathlib import Path
from body_runtime import HERE, DATASET, configure, keep_awake, write_json


def suggest(weights, source, output, limit=24, conf=0.35, images_root=None):
    import cv2
    from ultralytics import YOLO
    weights = Path(weights).resolve()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if not 0 < conf < 1 or limit < 0:
        raise ValueError("Require 0 < confidence < 1 and limit >= 0.")
    images = [Path(x).resolve() for x in Path(source).read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    if limit and len(images) > limit:
        images = [images[round(i*(len(images)-1)/(limit-1))] for i in range(limit)] if limit > 1 else images[:1]
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    (output / "labels").mkdir()
    (output / "selected_images.txt").write_text("".join(p.as_posix()+"\n" for p in images),encoding="utf-8")
    model = YOLO(str(weights))
    if model.names != {0:"body"}:
        raise ValueError(f"Expected body-only model, got {model.names}")
    review = []
    with keep_awake():
        for result in model.predict(source=str(output/"selected_images.txt"), stream=True, imgsz=640, device=0,
                                    conf=conf, iou=0.6, classes=[0], max_det=100, save=False, verbose=False):
            p = Path(result.path)
            relative = p.relative_to(Path(images_root).resolve() if images_root else DATASET/"images")
            label = output/"labels"/relative.with_suffix(".txt")
            label.parent.mkdir(parents=True,exist_ok=True)
            boxes = result.boxes.xywhn.cpu().tolist()
            scores = result.boxes.conf.cpu().tolist()
            # Preserve source dataset's class 4; model internally uses class 0.
            label.write_text("".join("4 "+" ".join(f"{v:.8f}" for v in b)+"\n" for b in boxes),encoding="utf-8")
            annotated = output/"images"/relative.with_suffix(".jpg")
            annotated.parent.mkdir(parents=True,exist_ok=True)
            if not cv2.imwrite(str(annotated),result.plot(),[cv2.IMWRITE_JPEG_QUALITY,92]):
                raise IOError(annotated)
            review.append({"source_image":str(p), "proposed_bodies":len(boxes), "confidences":scores,
                           "boxes_xywhn":boxes, "label_file":str(label), "annotated_image":str(annotated),
                           "review_status":"unreviewed"})
    assert len(review)==len(images)
    write_json(output/"suggestions.json", {"weights":str(weights), "confidence":conf, "export_class_id":4,
               "note":"Machine suggestions only. Review every box before importing or using as training labels. An empty proposal is NOT proof that the image contains no body.", "images":review})
    with (output/"review.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=["source_image","proposed_bodies","label_file","annotated_image","review_status"])
        writer.writeheader()
        writer.writerows({k:r[k] for k in writer.fieldnames} for r in review)
    return {"images":len(review),"proposed_boxes":sum(r["proposed_bodies"] for r in review),"folder":str(output)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,default=HERE.parents[2]/"models/body_v2_best.pt")
    parser.add_argument("--source",type=Path,default=HERE/"prepared_v3/unlabeled.txt")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--limit",type=int,default=24,help="Evenly sample this many images; 0 means all.")
    parser.add_argument("--conf",type=float,default=0.35)
    parser.add_argument("--images-root",type=Path,default=DATASET/"images")
    args=parser.parse_args()
    configure()
    print(json.dumps(suggest(args.weights,args.source,args.output,args.limit,args.conf,images_root=args.images_root),indent=2))


if __name__=="__main__":
    main()
