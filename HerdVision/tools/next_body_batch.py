"""Select unreviewed images, run body detection, and export clean images plus native CVAT XML."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
BODY=Path(__file__).resolve().parents[1]/"Featureid_model/HerdVision_Body_Annotations/body_training"
sys.path.insert(0,str(BODY))
from body_runtime import configure
from suggest_body import suggest
from package_cvat_review import package
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images-root",type=Path,required=True,help="Original body dataset images folder")
    p.add_argument("--weights",type=Path,default=BODY.parents[2]/"models/body_v2_best.pt")
    p.add_argument("--reviewed-manifest",type=Path,default=BODY.parents[2]/"datasets/body_v3/manifest.csv")
    p.add_argument("--previous-batches",type=Path,nargs="*",default=[],help="Folders containing review_manifest.csv, or portable issued_*.csv files")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--limit",type=int,default=100)
    p.add_argument("--conf",type=float,default=.35)
    a=p.parse_args()
    root=a.images_root.resolve(); out=a.output.resolve()
    if out.exists(): raise FileExistsError(out)
    if a.limit<1: raise ValueError("limit must be positive")
    with a.reviewed_manifest.open(encoding="utf-8-sig") as f: reviewed=list(csv.DictReader(f))
    names={Path(r.get("image",r.get("source_image",""))).name for r in reviewed}
    hashes={r["sha256"] for r in reviewed if r.get("sha256")}
    for previous in a.previous_batches:
        manifest=previous/"review_manifest.csv" if previous.is_dir() else previous
        with manifest.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                names.add(row["filename"])
                if row.get("sha256"): hashes.add(row["sha256"])
    eligible=[]
    for image in sorted(root.rglob("*")):
        if not image.is_file() or image.suffix.lower() not in {".jpg",".jpeg",".png",".webp"} or image.name in names: continue
        digest=hashlib.sha256(image.read_bytes()).hexdigest()
        if digest in hashes: continue
        hashes.add(digest); eligible.append(image)
    if not eligible: raise ValueError("No unreviewed images remain")
    n=min(a.limit,len(eligible))
    selected=[eligible[round(i*(len(eligible)-1)/(n-1))] for i in range(n)] if n>1 else eligible[:1]
    out.mkdir(parents=True)
    manifest=out/"selected_images.txt"
    manifest.write_text("".join(x.as_posix()+"\n" for x in selected),encoding="utf-8")
    configure()
    suggest(a.weights,manifest,out/"proposals",0,a.conf,images_root=root)
    package(out/"proposals",out/"cvat",images_root=root)
    (out/"batch_info.json").write_text(json.dumps(dict(weights=str(a.weights.resolve()),images=n,confidence=a.conf,selection="evenly spaced remaining filenames"),indent=2))
if __name__=="__main__":main()
