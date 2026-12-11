# Trained model assets

Files are stored with Git LFS. Run git lfs pull after cloning. manifest.json contains exact file sizes and SHA-256 hashes.

- goat_count_best.pt: single-class goat counting detector, YOLO11s trained from scratch.
- body_v1_best.pt: first body localization baseline; retained for corrected-validation comparisons.
- body_v2_best.pt: latest body localization model, trained on corrected body dataset v3.
- face_yolov4_best.weights: existing YOLOv4 facial-region detector; paired config/classes are in Featureid_model/Weights.

Only load checkpoints from sources you trust. These checkpoints are the files from the project's local training runs.
