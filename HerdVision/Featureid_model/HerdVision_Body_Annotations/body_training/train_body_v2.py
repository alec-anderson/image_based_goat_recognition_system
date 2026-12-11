"""Train body_v2 on corrected prepared_v3; evaluate both versions on corrected validation."""
import csv, json, multiprocessing, os, time, traceback
from datetime import datetime, timezone
from pathlib import Path
from body_runtime import HERE, configure, keep_awake, write_json

def main():
    os.chdir(HERE)
    name="body_v2"
    run=HERE/"runs"/name
    data=HERE/"prepared_v3/data.yaml"
    initial=HERE.parents[2]/"models/goat_count_best.pt"
    previous=HERE.parents[2]/"models/body_v1_best.pt"
    if run.exists() or (HERE/"runs/body_v2_baseline").exists():
        raise FileExistsError("Version 2 output exists; preserve it.")
    for p in (data,initial,previous):
        if not p.is_file(): raise FileNotFoundError(p)
    started=time.monotonic()
    status={"pid":os.getpid(),"started_utc":datetime.now(timezone.utc).isoformat(),
            "data":str(data),"initial_weights":str(initial),"epochs":60}
    def update(**values):
        status.update(values,updated_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=round(time.monotonic()-started,1))
        write_json(HERE/"logs/body_v2.status.json",status)
    def epoch_count(trainer):
        results=Path(trainer.save_dir)/"results.csv"
        if results.exists():
            with results.open() as f: rows=list(csv.DictReader(f))
            if rows: return int(float(rows[-1]["epoch"]))
        return min(trainer.epoch+1,trainer.epochs)
    def progress(trainer):
        epoch=epoch_count(trainer)
        update(state="training",epoch=epoch,metrics=trainer.metrics,save_dir=str(trainer.save_dir))
        print("EPOCH "+str(epoch)+"/"+str(trainer.epochs),flush=True)
    def metrics_dict(result):
        return {k:float(v) for k,v in result.results_dict.items()}
    update(state="starting")
    try:
        configure()
        import torch, cv2
        from ultralytics import YOLO
        if not torch.cuda.is_available(): raise RuntimeError("CUDA GPU not available")
        with keep_awake():
            update(state="evaluating_previous_model")
            old=YOLO(str(previous))
            baseline=metrics_dict(old.val(data=str(data),split="val",imgsz=640,batch=8,device=0,workers=2,
                plots=False,project=str(HERE/"runs"),name="body_v2_baseline",max_det=100))
            write_json(HERE/"runs/body_v2_baseline/evaluation.json",dict(weights=str(previous),data=str(data),metrics=baseline))
            del old
            torch.cuda.empty_cache()
            model=YOLO(str(initial))
            model.add_callback("on_fit_epoch_end",progress)
            update(state="training",epoch=0,baseline_metrics=baseline,
                   initialization="fresh fine-tune from user's goat-counting weights")
            model.train(data=str(data),epochs=60,imgsz=640,batch=8,workers=2,device=0,
                project=str(HERE/"runs"),name=name,pretrained=True,cls_remap=False,
                freeze=10,optimizer="AdamW",lr0=.0005,lrf=.1,cos_lr=True,warmup_epochs=3,
                patience=15,seed=42,deterministic=True,amp=True,cache=False,
                mosaic=.3,scale=.3,fliplr=.5,close_mosaic=10,save=True,save_period=10,
                plots=True,val=True,max_det=100)
            completed=epoch_count(model.trainer)
            best=run/"weights/best.pt"
            if not best.is_file(): raise FileNotFoundError(best)
            update(state="evaluating",epoch=completed,best_weights=str(best))
            detector=YOLO(str(best))
            assert detector.names=={0:"body"},detector.names
            result=detector.val(data=str(data),split="val",imgsz=640,batch=8,device=0,workers=2,
                plots=True,project=str(run),name="validation",max_det=100)
            final=metrics_dict(result)
            update(state="creating_validation_previews",validation_metrics=final)
            preview=run/"validation_preview"
            preview.mkdir(exist_ok=False)
            count=0
            for item in detector.predict(source=str(HERE/"prepared_v3/images/val"),stream=True,conf=.35,iou=.6,
                                         device=0,imgsz=640,max_det=100,save=False,verbose=False):
                if not cv2.imwrite(str(preview/(Path(item.path).stem+".jpg")),item.plot(),[cv2.IMWRITE_JPEG_QUALITY,92]):
                    raise IOError(item.path)
                count+=1
            assert count==54
            audit=json.loads((HERE/"prepared_v3/dataset_audit.json").read_text(encoding="utf-8"))
            summary=dict(best_weights=str(best),data=str(data),completed_epochs=completed,
                validation_images=count,validation_metrics=final,body_v1_corrected_validation_metrics=baseline,
                metric_differences={k:final[k]-baseline[k] for k in final},
                validation_preview=str(preview),preview_confidence=.35,preview_nms_iou=.6,
                dataset_images=audit["images"],dataset_splits=audit["splits"],
                note="Both models evaluated on the same 54 held-out images with corrected annotations. Small development split used for model selection; not independent production accuracy. Body location only, not goat identity.")
            write_json(run/"evaluation.json",summary)
            update(state="complete",**summary)
            print(json.dumps(summary,indent=2),flush=True)
    except BaseException as exc:
        update(state="interrupted" if isinstance(exc,KeyboardInterrupt) else "failed",error=str(exc))
        traceback.print_exc()
        raise

if __name__=="__main__":
    multiprocessing.freeze_support()
    main()
