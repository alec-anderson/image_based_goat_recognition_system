"""Checks count evaluation arithmetic and complete image/label coverage without GPU dependencies."""

import csv
import json
from pathlib import Path
import tempfile
import types
import unittest

from count_goats import evaluate_counts, predict_counts, summarize_counts


class FakeDetector:
    names = {0: "goat"}
    task = "detect"

    def __init__(self, counts, omit_last=False):
        self.counts = counts
        self.omit_last = omit_last

    def predict(self, **kwargs):
        self.arguments = kwargs
        images = Path(kwargs["source"]).read_text(encoding="utf-8").splitlines()
        if self.omit_last:
            images = images[:-1]
        for path in images:
            yield types.SimpleNamespace(path=path, boxes=[None] * self.counts[Path(path).name])


class CountingTests(unittest.TestCase):
    def test_error_metrics_include_zero_counts_and_bias_direction(self):
        metrics = summarize_counts([{"true_count": 0, "predicted_count": 0},
                                    {"true_count": 3, "predicted_count": 1},
                                    {"true_count": 1, "predicted_count": 4}])
        self.assertAlmostEqual(metrics["mean_absolute_error"], 5 / 3)
        self.assertAlmostEqual(metrics["root_mean_squared_error"], (13 / 3) ** 0.5)
        self.assertAlmostEqual(metrics["mean_bias"], 1 / 3)
        self.assertAlmostEqual(metrics["exact_count_accuracy"], 1 / 3)

    def test_evaluation_pairs_nested_labels_and_preserves_fixed_threshold(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images = root / "test" / "images"
            labels = root / "test" / "labels"
            (images / "nested").mkdir(parents=True)
            (labels / "nested").mkdir(parents=True)
            (images / "empty.jpg").touch()
            (images / "nested" / "herd.jpg").touch()
            (labels / "empty.txt").write_text("")
            (labels / "nested" / "herd.txt").write_text("0 .5 .5 .2 .2\n0 .8 .7 .1 .1\n")
            detector = FakeDetector({"empty.jpg": 0, "herd.jpg": 1})
            metrics = evaluate_counts(detector, images, root / "metrics", conf=0.4, device="cpu")
            self.assertEqual(metrics["images"], 2)
            self.assertEqual(metrics["mean_absolute_error"], 0.5)
            self.assertEqual(metrics["mean_bias"], -0.5)
            self.assertEqual(detector.arguments["conf"], 0.4)
            self.assertEqual(detector.arguments["classes"], [0])
            self.assertEqual(json.loads((root / "metrics" / "count_metrics.json").read_text())["confidence_threshold"], 0.4)
            self.assertIn("nested/herd.jpg", (root / "metrics" / "test_counts.csv").read_text())
            with self.assertRaisesRegex(RuntimeError, "Only 1 of 2"):
                evaluate_counts(FakeDetector({"empty.jpg": 0}, omit_last=True), images, root / "incomplete", device="cpu")
            (labels / "empty.txt").unlink()
            with self.assertRaises(FileNotFoundError):
                evaluate_counts(detector, images, root / "missing", device="cpu")

    def test_saved_image_and_video_have_counts_and_per_frame_csv(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("OpenCV and NumPy are required for media output verification")

        class MediaDetector:
            names = {0: "goat"}
            task = "detect"

            def predict(self, **kwargs):
                path = Path(kwargs["source"])
                if path.suffix == ".png":
                    frame = cv2.imread(str(path))
                    yield types.SimpleNamespace(boxes=[None], plot=lambda: frame.copy())
                else:
                    capture = cv2.VideoCapture(str(path))
                    try:
                        index = 0
                        while True:
                            ok, frame = capture.read()
                            if not ok:
                                break
                            yield types.SimpleNamespace(boxes=[None] * index, plot=lambda frame=frame: frame.copy())
                            index += 1
                    finally:
                        capture.release()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "input"
            source.mkdir()
            pixels = np.zeros((120, 160, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(source / "image.png"), pixels))
            video = cv2.VideoWriter(str(source / "clip.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (160, 120))
            if not video.isOpened():
                self.skipTest("MJPG video encoder unavailable")
            for _ in range(3):
                video.write(pixels)
            video.release()
            csv_path = predict_counts(MediaDetector(), source, root / "output", device="cpu")
            with csv_path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            frames = [row for row in rows if row["media_type"] == "video"]
            self.assertEqual([row["goat_count"] for row in frames], ["0", "1", "2"])
            self.assertEqual([row["frame_index"] for row in frames], ["1", "2", "3"])
            self.assertEqual([row["goat_count"] for row in rows if row["media_type"] == "image"], ["1"])
            self.assertGreater(cv2.imread(str(root / "output" / "annotated" / "image.png.counted.png")).sum(), 0)
            saved_video = cv2.VideoCapture(str(root / "output" / "annotated" / "clip.avi.counted.mp4"))
            self.assertEqual(int(saved_video.get(cv2.CAP_PROP_FRAME_COUNT)), 3)
            saved_video.release()


if __name__ == "__main__":
    unittest.main()
