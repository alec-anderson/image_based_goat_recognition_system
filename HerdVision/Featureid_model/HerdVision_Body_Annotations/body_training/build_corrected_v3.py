"""Build corrected body dataset v3; original rework wins duplicate annotation conflicts."""
import argparse, csv, hashlib, io, json, math, re, shutil, zipfile
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps
from body_runtime import HERE, DATASET, write_json

def digest(data): return hashlib.sha256(data).hexdigest()
def signature(data):
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        assert im.getexif().get(274,1) == 1, "Image has EXIF rotation; verify coordinate orientation"
        w,h=im.size
        p=list(im.convert("L").resize((9,8)).get_flattened_data())
        return w,h,sum((p[y*9+x]>p[y*9+x+1])<<(y*8+x) for y in range(8) for x in range(8))
def read_csv(p):
    with p.open(encoding="utf-8-sig") as f: return list(csv.DictReader(f))
def main(apply=False, batch002=None, original_rework=None):
    old=read_csv(HERE/"prepared/split_manifest.csv")
    split_by_name={Path(r["source_image"]).name:r["split"] for r in old}
    sets={
      "batch001":{r["filename"] for r in read_csv(HERE/"cvat_body_review_24/review_manifest.csv")},
      "batch002":{r["filename"] for r in read_csv(HERE/"cvat_body_review_100_batch002/review_manifest.csv")}}
    archives={
      "batch001":HERE/"reviewed_batches/batch_001/corrected_export.zip",
      "batch002":Path(batch002),
      "original_rework":Path(original_rework)}
    # Last source wins, explicitly replacing conflicting reviewed labels.
    merged={}; archive_reports={}; conflicts=[]; additional=[]
    for group,archive in archives.items():
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None: raise ValueError("Corrupt archive")
            names=z.namelist()
            assert len(names)==len(set(names)), "Duplicate ZIP member"
            image_members=[n for n in names if n.startswith("images/") and not n.endswith("/")]
            label_members=[n for n in names if n.startswith("labels/") and n.endswith(".txt")]
            images={Path(n).name:n for n in image_members}
            labels={Path(n).stem:n for n in label_members}
            assert len(images)==len(image_members) and len(labels)==len(label_members)
            assert len({Path(n).stem for n in images})==len(images)
            assert set(labels)<={Path(n).stem for n in images}
            classes={int(k):v.strip().strip("'\"") for k,v in re.findall(r"^\s+(\d+):\s*(.+)$",z.read("data.yaml").decode("utf-8-sig"),re.M)}
            assert len([v for v in classes.values() if v=="body"])==1
            if group=="original_rework":
                requested=set(split_by_name)|{n for n in images if Path(n).stem in labels}
                additional=sorted(requested-set(split_by_name)-sets["batch001"]-sets["batch002"])
                assert set(split_by_name)<=set(images)
            else:
                requested=sets[group]
                assert set(images)==requested, f"Unexpected {group} images"
            archive_reports[group]=dict(path=str(archive),sha256=digest(archive.read_bytes()),classes=classes,archive_images=len(images),used_images=len(requested))
            for name in sorted(requested):
                member=labels.get(Path(name).stem)
                lines=z.read(member).decode("utf-8-sig").splitlines() if member else []
                boxes=[]
                for line in lines:
                    if not line.strip(): continue
                    v=list(map(float,line.split()))
                    assert len(v)==5 and all(math.isfinite(x) for x in v), (name,line)
                    cls,x,y,w,h=v
                    assert cls==int(cls) and classes[int(cls)]=="body", (name,line)
                    assert 0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1
                    assert x-w/2>=-1e-5 and y-h/2>=-1e-5 and x+w/2<=1+1e-5 and y+h/2<=1+1e-5, (name,line)
                    assert tuple(v[1:]) not in boxes, "Duplicate annotation row"
                    boxes.append(tuple(v[1:]))
                data=z.read(images[name])
                source=DATASET/"images/train/pics"/name
                assert source.is_file() and data==source.read_bytes(), f"Export image differs: {name}"
                size=signature(data)
                record=dict(name=name,source=str(source),archive_group=group,archive_member=member,
                            boxes=boxes,sha256=digest(data),signature=size)
                if name in merged:
                    previous=merged[name]
                    assert previous["sha256"]==record["sha256"]
                    if sorted(previous["boxes"])!=sorted(boxes):
                        conflicts.append(dict(image=name,old_source=previous["archive_group"],selected_source=group,
                                              old_boxes=previous["boxes"],selected_boxes=boxes))
                merged[name]=record
    # Keep original memberships. Hold new near-duplicates of validation aside.
    vals=[r for n,r in merged.items() if split_by_name.get(n)=="val"]
    related=[]
    for name,r in merged.items():
        r["split"]=split_by_name.get(name,"train")
        if name in split_by_name: continue
        w,h,dh=r["signature"]
        for v in vals:
            vw,vh,vd=v["signature"]
            distance=(dh^vd).bit_count()
            aspect=abs(w/h-vw/vh)/max(w/h,vw/vh)
            if r["sha256"]==v["sha256"] or (distance<=5 and aspect<.08):
                r["split"]="held_out_related"
                related.append(dict(image=name,validation_image=v["name"],dhash_distance=distance))
    training_hashes={r["sha256"] for r in merged.values() if r["split"]=="train"}
    validation_hashes={r["sha256"] for r in merged.values() if r["split"]=="val"}
    assert not training_hashes & validation_hashes
    changed={"train":0,"val":0}
    for n,split in split_by_name.items():
        p=HERE/"prepared/labels"/split/(Path(n).stem+".txt")
        old_boxes=[tuple(map(float,line.split()[1:])) for line in p.read_text().splitlines() if line.strip()]
        new_boxes=merged[n]["boxes"]
        if len(old_boxes)!=len(new_boxes) or any(max(abs(x-y) for x,y in zip(a,b))>1e-5 for a,b in zip(sorted(old_boxes),sorted(new_boxes))):
            changed[split]+=1
    report=dict(images=len(merged),body_boxes=sum(len(r["boxes"]) for r in merged.values()),
        splits=dict(Counter(r["split"] for r in merged.values())),
        split_boxes={s:sum(len(r["boxes"]) for r in merged.values() if r["split"]==s) for s in set(r["split"] for r in merged.values())},
        negatives=[n for n,r in merged.items() if not r["boxes"]],
        additional_original_images=additional,changed_original_labels=changed,
        duplicate_conflicts=conflicts,validation_related_excluded=related,archives=archive_reports,
        note="Only known reviewed original images, positive extra reworked annotations, and fully reviewed batches are included. Unlabeled extra images are unknown, not negatives. Original validation membership retained, annotations corrected. Earlier validation metrics are not directly comparable; reevaluate body_v1 on corrected validation.")
    print(json.dumps(report,indent=2),flush=True)
    if not apply: return
    out=HERE/"prepared_v3"
    evidence=HERE/"reviewed_batches"/"rework_20261129"
    if out.exists() or evidence.exists(): raise FileExistsError("Output already exists")
    evidence.mkdir(parents=True)
    for group,path in archives.items():
        if group!="batch001": shutil.copy2(path,evidence/(group+".zip"))
    out.mkdir()
    manifest=[]
    for name,r in sorted(merged.items()):
        split=r["split"]
        image_out=out/"images"/split/name
        label_out=out/"labels"/split/(Path(name).stem+".txt")
        image_out.parent.mkdir(parents=True,exist_ok=True)
        label_out.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(r["source"],image_out)
        label_out.write_text("".join("0 "+" ".join(f"{x:.8f}" for x in b)+"\n" for b in r["boxes"]),encoding="utf-8")
        manifest.append(dict(split=split,source_image=r["source"],prepared_image=str(image_out),
            source_archive=str(archives[r["archive_group"]]),source_member=r["archive_member"] or "[reviewed negative; missing label]",
            boxes=len(r["boxes"]),sha256=r["sha256"],review_group=r["archive_group"],
            review_status="reviewed_body" if r["boxes"] else "reviewed_no_body"))
    with (out/"split_manifest.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(manifest[0])); w.writeheader(); w.writerows(manifest)
    remaining=[p for p in sorted((DATASET/"images/train/pics").glob("*")) if p.is_file() and p.name not in merged]
    (out/"unlabeled.txt").write_text("".join(p.as_posix()+"\n" for p in remaining),encoding="utf-8")
    write_json(out/"data.yaml",dict(path=out.as_posix(),train="images/train",val="images/val",nc=1,names=["body"]))
    report["remaining_unreviewed"]=len(remaining)
    write_json(out/"dataset_audit.json",report)
    write_json(evidence/"import_report.json",report)
    for r in manifest:
        p=Path(r["prepared_image"]); assert digest(p.read_bytes())==r["sha256"]
        lines=(out/"labels"/r["split"]/(p.stem+".txt")).read_text().splitlines()
        assert len(lines)==r["boxes"] and all(l.split()[0]=="0" for l in lines)
    assert {p.name for p in (out/"images/val").iterdir()}=={n for n,s in split_by_name.items() if s=="val"}
    print("Snapshot verified: "+str(out),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--apply",action="store_true")
    p.add_argument("--batch002",type=Path,required=True)
    p.add_argument("--original-rework",type=Path,required=True)
    a=p.parse_args(); main(a.apply,a.batch002,a.original_rework)
