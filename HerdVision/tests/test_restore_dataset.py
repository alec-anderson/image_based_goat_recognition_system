"""Tests for portable dataset restoration and path protection."""
import csv,hashlib,importlib.util,json,tempfile,unittest
from pathlib import Path
FILE=Path(__file__).resolve().parents[1]/"tools/restore_dataset.py"
spec=importlib.util.spec_from_file_location("restore_dataset",FILE)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
class RestoreTests(unittest.TestCase):
    def fixture(self,base,source="a.jpg",digest=None):
        images=base/"images";images.mkdir()
        (images/"a.jpg").write_bytes(b"test-image-bytes")
        snapshot=base/"snapshot";snapshot.mkdir();(snapshot/"labels").mkdir()
        (snapshot/"labels/a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
        with (snapshot/"manifest.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=["source_relative_image","image","label","sha256"])
            w.writeheader();w.writerow(dict(source_relative_image=source,image="images/train/a.jpg",label="labels/a.txt",sha256=digest or hashlib.sha256(b"test-image-bytes").hexdigest()))
        (snapshot/"dataset.json").write_text(json.dumps(dict(train="images/train",val="images/val",names=["body"])))
        return snapshot,images,base/"out"
    def test_copy_and_local_config(self):
        with tempfile.TemporaryDirectory() as d:
            snapshot,images,out=self.fixture(Path(d))
            self.assertEqual(module.restore(snapshot,images,out),1)
            self.assertEqual((out/"images/train/a.jpg").read_bytes(),b"test-image-bytes")
            self.assertEqual(json.loads((out/"data.yaml").read_text())["path"],out.as_posix())
            with self.assertRaises(FileExistsError):module.restore(snapshot,images,out)
    def test_wrong_image_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as d:
            snapshot,images,out=self.fixture(Path(d),digest="bad")
            with self.assertRaises(ValueError):module.restore(snapshot,images,out)
            self.assertFalse(out.exists())
    def test_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            snapshot,images,out=self.fixture(Path(d),source="../outside.jpg")
            with self.assertRaises(ValueError):module.restore(snapshot,images,out)
            self.assertFalse(out.exists())
if __name__=="__main__":unittest.main()
