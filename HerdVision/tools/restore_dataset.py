"""Restore a versioned YOLO dataset using local images and repository annotations."""
import argparse, csv, hashlib, json, shutil
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
def restore(snapshot, images_root, output):
    snapshot, images_root, output = map(lambda p:Path(p).resolve(), (snapshot, images_root, output))
    if output.exists(): raise FileExistsError(output)
    with (snapshot/"manifest.csv").open(encoding="utf-8") as f: rows=list(csv.DictReader(f))
    if not rows: raise ValueError("Empty manifest")
    jobs=[]
    for row in rows:
        source=(images_root/row["source_relative_image"]).resolve()
        dest=(output/row["image"]).resolve()
        label=(snapshot/row["label"]).resolve()
        target_label=(output/row["label"]).resolve()
        if not source.is_relative_to(images_root) or not dest.is_relative_to(output) or not label.is_relative_to(snapshot) or not target_label.is_relative_to(output):
            raise ValueError("Manifest path escapes its root")
        if not source.is_file() or not label.is_file(): raise FileNotFoundError(source if not source.is_file() else label)
        if row.get("sha256") and hashlib.sha256(source.read_bytes()).hexdigest()!=row["sha256"]:
            raise ValueError(f"Image hash mismatch: {source}")
        jobs.append((source,dest,label,target_label))
    output.mkdir(parents=True)
    for source,dest,label,target_label in jobs:
        dest.parent.mkdir(parents=True,exist_ok=True); target_label.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,dest); shutil.copy2(label,target_label)
    config=json.loads((snapshot/"dataset.json").read_text())
    config["path"]=output.as_posix()
    (output/"data.yaml").write_text(json.dumps(config,indent=2),encoding="utf-8")
    if snapshot.name=="body_v3":
        known={row["source_relative_image"] for row in rows}
        remaining=[p for p in sorted(images_root.rglob("*")) if p.is_file() and p.suffix.lower() in {".jpg",".jpeg",".png",".webp"} and p.relative_to(images_root).as_posix() not in known]
        (output/"unlabeled.txt").write_text("".join(p.as_posix()+"\n" for p in remaining),encoding="utf-8")
    print(f"Restored {len(rows)} images to {output}")
    return len(rows)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot",type=Path,required=True)
    p.add_argument("--images-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(); restore(a.snapshot,a.images_root,a.output)
