# Legacy converter

convert-json.py is the original dataset annotation-to-CSV utility. It operates on the working directory and is preserved for provenance, not used by the current training pipeline. It requires OpenCV, numpy, pandas and imagesize. Run only on a disposable copy of a dataset. Current CVAT interchange uses native XML via package_cvat_review.py.
