"""Save a reproducible random sample of counting predictions with compact labels."""
import argparse,csv,json,os,random,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
COUNT=ROOT/"Counting_Model/training"
sys.path.insert(0,str(COUNT))
os.environ.setdefault("YOLO_CONFIG_DIR",str(COUNT/".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR",str(COUNT/".matplotlib"))
os.environ["YOLO_OFFLINE"]="true"
def draw(image, boxes, scores):
    import cv2
    h,w=image.shape[:2]; font=cv2.FONT_HERSHEY_SIMPLEX
    scale=max(.45,min(min(w,h)/1600,1.8)); thick=max(1,round(scale))
    for box,score in zip(boxes,scores):
        x1,y1,x2,y2=map(round,box); color=(255,100,0)
        cv2.rectangle(image,(x1,y1),(x2,y2),color,max(1,round(min(w,h)/1100)))
        text=f"goat {score:.2f}"; (tw,th),bl=cv2.getTextSize(text,font,scale,thick)
        x=max(0,min(x1,w-tw-8)); bottom=y1-4 if y1>th+bl+12 else min(h-1,y1+th+bl+10)
        cv2.rectangle(image,(x,max(0,bottom-th-bl-8)),(min(w-1,x+tw+8),bottom),color,-1)
        cv2.putText(image,text,(x+4,bottom-bl-4),font,scale,(255,255,255),thick,cv2.LINE_AA)
    text=f"Predicted goats: {len(boxes)}"; scale=max(.65,min(min(w,h)/1000,2.5)); thick=max(1,round(scale))
    (tw,th),bl=cv2.getTextSize(text,font,scale,thick)
    cv2.rectangle(image,(0,0),(min(w-1,tw+24),th+bl+24),(25,25,25),-1)
    cv2.putText(image,text,(12,th+12),font,scale,(80,255,80),thick,cv2.LINE_AA)
    return image
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--weights",type=Path,default=ROOT/"models/goat_count_best.pt")
    p.add_argument("--limit",type=int,default=24); p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",default="0"); p.add_argument("--conf",type=float,default=.25); p.add_argument("--iou",type=float,default=.7)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    if not a.weights.is_file(): raise FileNotFoundError(a.weights)
    from count_goats import IMAGE_EXTENSIONS,validate_model,validate_settings
    validate_settings(a.conf,a.iou,640,300)
    images=sorted(x.resolve() for x in a.source.rglob("*") if x.is_file() and x.suffix.lower() in IMAGE_EXTENSIONS)
    if not images or a.limit<1: raise ValueError("No images or invalid limit")
    selected=sorted(random.Random(a.seed).sample(images,min(a.limit,len(images))))
    a.output.mkdir(parents=True); (a.output/"annotated").mkdir()
    manifest=a.output/"selected_images.txt"; manifest.write_text("".join(p.as_posix()+"\n" for p in selected))
    import cv2
    from ultralytics import YOLO,settings
    settings.update({k:False for k in ("sync","hub","wandb","mlflow","comet") if k in settings})
    model=YOLO(str(a.weights)); validate_model(model)
    rows=[]
    for i,result in enumerate(model.predict(source=str(manifest),stream=True,conf=a.conf,iou=a.iou,imgsz=640,device=a.device,max_det=300,classes=[0],verbose=False)):
        boxes=result.boxes.xyxy.cpu().tolist(); scores=result.boxes.conf.cpu().tolist()
        destination=a.output/"annotated"/f"{i:03d}_{Path(result.path).stem}.jpg"
        if not cv2.imwrite(str(destination),draw(result.orig_img.copy(),boxes,scores),[cv2.IMWRITE_JPEG_QUALITY,95]):raise IOError(destination)
        rows.append(dict(source=result.path,image=destination.name,predicted_goats=len(boxes),boxes_xyxy=boxes,confidence=scores))
    assert len(rows)==len(selected)
    with (a.output/"counts.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["source","image","predicted_goats"]);w.writeheader();w.writerows({k:r[k] for k in w.fieldnames} for r in rows)
    (a.output/"predictions.json").write_text(json.dumps(dict(weights=str(a.weights.resolve()),seed=a.seed,conf=a.conf,iou=a.iou,predictions=rows),indent=2))
    print(f"Saved {len(rows)} annotated images to {a.output}")
if __name__=="__main__":main()
