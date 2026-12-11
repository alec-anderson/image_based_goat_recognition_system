"""Fine-tune the local goat detector to shoulder-to-rump body boxes."""
import argparse
import json
import multiprocessing
import os
import traceback
from datetime import datetime, timezone
from pathlib import Path
from body_runtime import HERE, configure, keep_awake, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="body_v1")
    parser.add_argument("--epochs",type=int,default=60)
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--resume",type=Path)
    args=parser.parse_args()
    if Path(args.name).name != args.name:
        raise ValueError("Run name must be a simple folder name")
    os.chdir(HERE)
    status_path=HERE/"logs"/(args.name+".status.json")
    status={"state":"starting","pid":os.getpid(),"started_utc":datetime.now(timezone.utc).isoformat()}
    def update(**values):
        status.update(values,updated_utc=datetime.now(timezone.utc).isoformat())
        write_json(status_path,status)
    update()
    try:
        import cv2
        import torch
        from ultralytics import YOLO
        configure()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU unavailable")
        data=HERE/"prepared/data.yaml"
        if not data.is_file():
            raise FileNotFoundError("Run prepare_body.py first")
        def progress(trainer):
            epoch=min(trainer.epoch+1,trainer.epochs)
            update(state="training",epoch=epoch,epochs=trainer.epochs,save_dir=str(trainer.save_dir),metrics=trainer.metrics)
            print(f"EPOCH {epoch}/{trainer.epochs}: {trainer.metrics}",flush=True)
        with keep_awake():
            if args.resume:
                checkpoint=args.resume.resolve()
                if not checkpoint.is_file():
                    raise FileNotFoundError(checkpoint)
                model=YOLO(str(checkpoint))
                model.add_callback("on_fit_epoch_end",progress)
                model.train(resume=True,device=0,batch=args.batch,workers=args.workers)
            else:
                if (HERE/"runs"/args.name).exists():
                    raise FileExistsError("Run exists; use --resume or a new --name")
                initial=HERE.parents[2]/"models/goat_count_best.pt"
                if not initial.is_file():
                    raise FileNotFoundError(initial)
                model=YOLO(str(initial))
                model.add_callback("on_fit_epoch_end",progress)
                update(state="training",initial_weights=str(initial),initialization="user_trained_goat_detector")
                model.train(data=str(data),epochs=args.epochs,imgsz=640,batch=args.batch,workers=args.workers,
                            device=0,project=str(HERE/"runs"),name=args.name,pretrained=True,cls_remap=False,
                            freeze=10,optimizer="AdamW",lr0=0.0005,lrf=0.1,cos_lr=True,warmup_epochs=3,
                            patience=15,seed=42,deterministic=True,amp=True,cache=False,
                            mosaic=0.3,scale=0.3,fliplr=0.5,close_mosaic=min(10,args.epochs),
                            save=True,save_period=10,plots=True,val=True,max_det=100)
            save_dir=Path(model.trainer.save_dir)
            best=save_dir/"weights/best.pt"
            if not best.is_file():
                raise FileNotFoundError(best)
            update(state="evaluating",best_weights=str(best))
            detector=YOLO(str(best))
            assert detector.names=={0:"body"}, detector.names
            metrics=detector.val(data=str(data),split="val",imgsz=640,batch=args.batch,device=0,
                                 workers=args.workers,plots=True,project=str(save_dir),name="validation",max_det=100)
            preview=save_dir/"validation_preview"
            preview.mkdir(exist_ok=False)
            n=0
            for result in detector.predict(source=str(HERE/"prepared/images/val"),stream=True,conf=0.25,iou=0.6,
                                           device=0,imgsz=640,max_det=100,save=False,verbose=False):
                dest=preview/(Path(result.path).name+".body.jpg")
                if not cv2.imwrite(str(dest),result.plot(),[cv2.IMWRITE_JPEG_QUALITY,92]):
                    raise IOError(dest)
                n+=1
            summary={"best_weights":str(best),"class_names":detector.names,"validation_images":n,
                     "validation_metrics":{k:float(v) for k,v in metrics.results_dict.items()},
                     "validation_preview":str(preview),
                     "note":"Small development split, used for model selection; not independent production accuracy. Model localizes bodies, not individual goat identities."}
            write_json(save_dir/"evaluation.json",summary)
            update(state="creating_label_suggestions",**summary)
            from suggest_body import suggest
            suggestions=suggest(best,HERE/"prepared/unlabeled.txt",save_dir/"proposal_preview",24,0.35)
            summary["suggestions"]=suggestions
            write_json(save_dir/"evaluation.json",summary)
            update(state="complete",**summary)
            print(json.dumps(summary,indent=2),flush=True)
    except BaseException as exc:
        update(state="interrupted" if isinstance(exc,KeyboardInterrupt) else "failed",error=str(exc))
        traceback.print_exc()
        raise


if __name__=="__main__":
    multiprocessing.freeze_support()
    main()
