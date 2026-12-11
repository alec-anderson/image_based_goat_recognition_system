"""Build native CVAT XML and clean image ZIP from a proposal manifest."""
import argparse, csv, hashlib, io, json, math, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image
from body_runtime import DATASET

def package(proposals, output, images_root=None):
    proposals, output = Path(proposals).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    metadata = json.loads((proposals/"suggestions.json").read_text(encoding="utf-8"))
    assert metadata["export_class_id"] == 4
    records = sorted(metadata["images"],key=lambda r:Path(r["source_image"]).name)
    assert len({Path(r["source_image"]).stem for r in records})==len(records)
    doc=ET.Element("annotations")
    ET.SubElement(doc,"version").text="1.1"
    task=ET.SubElement(ET.SubElement(doc,"meta"),"task")
    for k,v in dict(id="0",name=output.name,size=str(len(records)),mode="annotation",overlap="0",flipped="False",start_frame="0",stop_frame=str(len(records)-1)).items():
        ET.SubElement(task,k).text=v
    labels=ET.SubElement(task,"labels")
    for name in ["face","eye","mouth","ear","body"]:
        label=ET.SubElement(labels,"label")
        ET.SubElement(label,"name").text=name
        ET.SubElement(label,"type").text="rectangle"
        ET.SubElement(label,"attributes")
    images=[]
    manifest=[]
    for index,r in enumerate(records):
        source=Path(r["source_image"]).resolve()
        assert source.is_relative_to(Path(images_root).resolve() if images_root else (DATASET/"images").resolve())
        data=source.read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            width,height=im.size
        name="obj_train_data/"+source.name
        node=ET.SubElement(doc,"image",id=str(index),name=name,width=str(width),height=str(height))
        rows=[line.split() for line in Path(r["label_file"]).read_text().splitlines() if line.strip()]
        assert len(rows)==r["proposed_bodies"]
        for row in rows:
            assert len(row)==5 and row[0]=="4"
            cx,cy,bw,bh=map(float,row[1:])
            coords=[(cx-bw/2)*width,(cy-bh/2)*height,(cx+bw/2)*width,(cy+bh/2)*height]
            assert all(math.isfinite(x) for x in coords)
            assert -.01<=coords[0]<coords[2]<=width+.01 and -.01<=coords[1]<coords[3]<=height+.01
            coords=[max(0,min(width,coords[0])),max(0,min(height,coords[1])),max(0,min(width,coords[2])),max(0,min(height,coords[3]))]
            ET.SubElement(node,"box",label="body",source="auto",occluded="0",z_order="0",
                **dict(zip(["xtl","ytl","xbr","ybr"],[f"{x:.6f}" for x in coords])))
        images.append((name,data))
        manifest.append(dict(filename=source.name,source_image=str(source),sha256=hashlib.sha256(data).hexdigest(),
                             proposed_boxes=len(rows),review_status="unreviewed"))
    ET.indent(doc,space="  ")
    xml=ET.tostring(doc,encoding="utf-8",xml_declaration=True)
    parsed=ET.fromstring(xml)
    assert len(parsed.findall("image"))==len(records)
    assert len(parsed.findall("./image/box"))==sum(r["proposed_boxes"] for r in manifest)
    output.mkdir(parents=True)
    with zipfile.ZipFile(output/"images.zip","x",compression=zipfile.ZIP_DEFLATED) as z:
        for name,data in images:
            z.writestr(name,data)
    (output/"annotations_cvat_1_1.xml").write_bytes(xml)
    with (output/"review_manifest.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    (output/"README_CVAT.txt").write_text(
        "Create a NEW CVAT task in your existing project (must have a body rectangle label).\n"
        "Upload images.zip as the clean image data.\n"
        "After creation: Actions -> Upload annotations -> CVAT 1.1; select annotations_cvat_1_1.xml.\n"
        "This uses native CVAT XML, the format that worked for the first batch.\n"
        "Review EVERY image: resize body boxes, delete incorrect boxes, add missing bodies.\n"
        "Images with zero predictions still need review. Save corrections before export.\n"
        "Export Ultralytics YOLO Detection with images and provide the corrected ZIP for the next merge.\n"
        "Do not import into the completed previous task. No original annotations are overwritten.\n"
        f"Model weights: {metadata['weights']}\n"
        "This is a review package, not training ground truth.\n",encoding="utf-8")
    with zipfile.ZipFile(output/"images.zip") as z:
        assert z.testzip() is None
        for name,data in images:
            assert z.read(name)==data
    print(json.dumps(dict(output=str(output),images=len(records),boxes=sum(r["proposed_boxes"] for r in manifest),verified=True)))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--proposals",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--images-root",type=Path)
    a=p.parse_args()
    package(a.proposals,a.output,a.images_root)
