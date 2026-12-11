"""Import the user-confirmed, fully reviewed first CVAT body batch into prepared_v2."""
import argparse
import csv, hashlib, io, json, math, re, shutil, zipfile
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps
from body_runtime import HERE, write_json

def sha(data):
    return hashlib.sha256(data).hexdigest()

def signature(data):
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        im = ImageOps.exif_transpose(im)
        width, height = im.size
        px = list(im.convert("L").resize((9, 8)).get_flattened_data())
        h = sum((px[y*9+x] > px[y*9+x+1]) << (y*8+x) for y in range(8) for x in range(8))
        return width, height, h

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    archive=parser.parse_args().archive.resolve()
    old, out = HERE/"prepared", HERE/"prepared_v2"
    evidence = HERE/"reviewed_batches"/"batch_001"
    if out.exists() or evidence.exists():
        raise FileExistsError("Version/batch already exists; never overwrite reviewed snapshots.")
    review = list(csv.DictReader((HERE/"cvat_body_review_24/review_manifest.csv").open(encoding="utf-8-sig")))
    existing = list(csv.DictReader((old/"split_manifest.csv").open(encoding="utf-8")))
    known = {Path(r["source_image"]).name for r in existing}
    new_names = {r["filename"] for r in review}
    assert len(new_names) == len(review) == 24 and not new_names & known
    val_signatures = [(p.name, sha(p.read_bytes()), signature(p.read_bytes())) for p in (old/"images/val").iterdir()]
    items = []
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(set(z.namelist()))
        images = {Path(n).name:n for n in z.namelist() if n.startswith("images/") and not n.endswith("/")}
        labels = {Path(n).stem:n for n in z.namelist() if n.startswith("labels/") and n.endswith(".txt")}
        assert len(images) == len([n for n in z.namelist() if n.startswith("images/") and not n.endswith("/")])
        assert set(images) == new_names
        assert set(labels) <= {Path(n).stem for n in new_names}
        metadata = z.read("data.yaml").decode("utf-8-sig")
        classes = {int(k):v.strip().strip("'\"") for k,v in re.findall(r"^\s+(\d+):\s*(.+)$", metadata, re.M)}
        body_ids = [k for k,v in classes.items() if v == "body"]
        assert len(body_ids) == 1, classes
        body_id = body_ids[0]
        for r in review:
            source = Path(r["source_image"])
            data = z.read(images[r["filename"]])
            assert sha(data) == r["sha256"] == sha(source.read_bytes()), source
            width,height,dhash = signature(data)
            for name,digest,(vw,vh,vdhash) in val_signatures:
                distance = (dhash ^ vdhash).bit_count()
                aspect_delta = abs(width/height-vw/vh)/max(width/height,vw/vh)
                if sha(data) == digest or (distance <= 5 and aspect_delta < .08):
                    raise ValueError(f"Validation overlap requires review: {source.name} vs {name}")
            member = labels.get(source.stem)
            text = z.read(member).decode("utf-8-sig") if member else ""
            boxes = []
            for line in text.splitlines():
                if not line.strip():
                    continue
                values = list(map(float,line.split()))
                assert len(values) == 5 and all(math.isfinite(v) for v in values)
                cls,x,y,w,h = values
                assert cls == body_id, f"Unexpected class: {line}"
                assert 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
                assert x-w/2 >= -1e-5 and y-h/2 >= -1e-5 and x+w/2 <= 1+1e-5 and y+h/2 <= 1+1e-5
                assert tuple(values[1:]) not in boxes, "Duplicate reviewed box"
                boxes.append(tuple(values[1:]))
            items.append((source,data,boxes,member))
    evidence.mkdir(parents=True)
    shutil.copy2(archive, evidence/"corrected_export.zip")
    out.mkdir()
    for sub in ("images","labels"):
        for split in ("train","val"):
            shutil.copytree(old/sub/split,out/sub/split)
    manifest = []
    for r in existing:
        r = dict(r)
        r["prepared_image"] = str(out/"images"/r["split"]/Path(r["source_image"]).name)
        r["review_batch"] = "original"
        r["review_status"] = "original_human_annotation"
        manifest.append(r)
    for source,data,boxes,member in items:
        image_out = out/"images/train"/source.name
        image_out.write_bytes(data)
        label_out = out/"labels/train"/(source.stem+".txt")
        label_out.write_text("".join("0 "+" ".join(f"{v:.8f}" for v in b)+"\n" for b in boxes),encoding="utf-8")
        manifest.append(dict(split="train",source_image=str(source),
            source_label=str(evidence/"corrected_export.zip")+"::"+(member or "[no label file; user reviewed all images]"),
            prepared_image=str(image_out),boxes=len(boxes),sha256=sha(data),group="review001_"+source.stem,
            review_batch="batch_001",review_status="reviewed_body" if boxes else "reviewed_no_body"))
    with (out/"split_manifest.csv").open("w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f,fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    remaining = [p for p in (old/"unlabeled.txt").read_text(encoding="utf-8").splitlines() if Path(p).name not in new_names]
    assert len(remaining) == 1384
    (out/"unlabeled.txt").write_text("".join(p+"\n" for p in remaining),encoding="utf-8")
    write_json(out/"data.yaml",dict(path=out.as_posix(),train="images/train",val="images/val",nc=1,names=["body"]))
    report = dict(source_archive=str(archive),archive_sha256=sha(archive.read_bytes()),reviewed_images=24,
        reviewed_body_boxes=sum(len(b) for _,_,b,_ in items),reviewed_negatives=[s.name for s,_,b,_ in items if not b],
        export_class_names=classes,training_class=0,review_confirmation="User confirmed all 24 images verified and corrected",
        splits=dict(Counter(r["split"] for r in manifest)),
        split_boxes={s:sum(int(r["boxes"]) for r in manifest if r["split"]==s) for s in ("train","val")},
        remaining_unreviewed=len(remaining),validation_unchanged=True,validation_similarity_matches=[],
        note="Filename test set.zip is the returned review batch, not an independent test split. Reviewed images added only to training. Small development validation remains unchanged.")
    for sub in ("images","labels"):
        for p in (old/sub/"val").iterdir():
            assert p.read_bytes() == (out/sub/"val"/p.name).read_bytes()
    for r in manifest:
        p=Path(r["prepared_image"])
        assert sha(p.read_bytes()) == r["sha256"]
        label=out/"labels"/r["split"]/(p.stem+".txt")
        rows=[line for line in label.read_text().splitlines() if line.strip()]
        assert len(rows)==int(r["boxes"]) and all(line.split()[0]=="0" for line in rows)
    assert not {r["sha256"] for r in manifest if r["split"]=="train"} & {r["sha256"] for r in manifest if r["split"]=="val"}
    write_json(out/"dataset_audit.json",report)
    write_json(evidence/"import_report.json",report)
    (out/"README.txt").write_text("Reviewed dataset version 2. Internal class 0 = body.\n242 training images (including 2 reviewed negatives), 54 unchanged validation images.\nExisting training launcher still targets prepared/ (version 1); no retraining performed.\nUse this version's data.yaml explicitly for the next model run.\nOriginal labels, images, previous prepared data, and model weights preserved.\n",encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__ == "__main__":
    main()
