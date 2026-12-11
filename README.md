# HerdVision: image-based goat recognition

Code, reviewed annotations, trained models, and evaluation records for the goat
counting, body-localization, and facial-feature workflows.

## Current models

| Model | Evaluation | Precision | Recall | mAP50 |
|---|---|---:|---:|---:|
| Goat counting (YOLO11s, trained from scratch) | 636 test images | 94.8% | 87.3% | 92.3% |
| Body v2 (fine-tuned from the goat model) | 54 corrected development-validation images | 71.8% | 61.0% | 66.9% |

Counting MAE is 0.594 goats/image and exact-count accuracy is 63.2% at confidence
0.25 and NMS IoU 0.70. Body v2 uses 348 training images and 54 validation images,
with 843 body boxes across the combined dataset. Body v2 improved recall and mAP
over v1 on the corrected validation labels, while precision declined.
The body model localizes torso regions; it does not identify individual goats.
The face model detects facial regions. The ResNet18 identity classifier is an
experimental prototype with no validated performance claim.

See [evaluation records](HerdVision/reports), [model assets](HerdVision/models),
and [transfer notes](HerdVision/TRANSFER_NOTES.md).

## Installation

Python 3.14.2, PyTorch 2.10.0+cu128, torchvision 0.25.0+cu128 and Ultralytics
8.4.215 were used locally. GPU workflows were tested on an NVIDIA RTX A2000
8 GB laptop GPU. Exact environment snapshots are included beside each trainer.

Install Git LFS before cloning so model files download correctly:

```powershell
git lfs install
git clone https://github.com/alec-anderson/image_based_goat_recognition_system.git
cd image_based_goat_recognition_system
git lfs pull
powershell -ExecutionPolicy Bypass -File .\HerdVision\Counting_Model\training\setup_training.ps1 -Python python
$python = (Resolve-Path .\HerdVision\Counting_Model\training\.venv-yolo\Scripts\python.exe).Path
```

The setup script installs the recorded CUDA package pair and verifies the GPU.
For a CPU-only environment, install the appropriate CPU PyTorch build and
`HerdVision/requirements.txt`; prediction commands accept `--device cpu`
where indicated by `--help`. Body training launchers currently target GPU 0.
Do not assume model metric reproducibility across library/hardware changes.

## Predict and count goats

```powershell
& $python .\HerdVision\Counting_Model\training\count_goats.py --weights .\HerdVision\models\goat_count_best.pt --source "C:\data\goat_images" --output "C:\results\goat_counts"
& $python .\HerdVision\tools\counting_preview.py --source "C:\data\counting\test\images" --output "C:\results\test_examples" --limit 24
```

The preview tool samples with seed 42 and draws boxes, confidence scores and
counts. Counts are visible goats per image/frame, not unique animals over time.

## Restore training data and retrain

Full image datasets are not committed. Reviewed YOLO labels and portable manifests
are in [HerdVision/datasets](HerdVision/datasets). Obtain the corresponding original
images from the project's data owner. Missing labels on arbitrary images must
never be treated as verified negatives.

Restore the current body dataset using the original `images` directory:

```powershell
& $python .\HerdVision\tools\restore_dataset.py --snapshot .\HerdVision\datasets\body_v3 --images-root "C:\data\HerdVision_Body_Annotations\images" --output .\HerdVision\Featureid_model\HerdVision_Body_Annotations\body_training\prepared_v3
powershell -ExecutionPolicy Bypass -File .\HerdVision\Featureid_model\HerdVision_Body_Annotations\body_training\start_body_v2.ps1
```

This retains the 54 validation-image memberships and corrected annotations,
verifies image hashes, and writes a machine-local `data.yaml`. The v2 trainer
evaluates the shipped v1 checkpoint on corrected validation labels, then starts
a new fine-tune from the shipped goat-counting checkpoint. It saves checkpoints,
status, evaluation metrics and previews. Existing runs are protected.

Restore counting data from an image root containing `train/images`,
`valid/images` and `test/images`:

```powershell
& $python .\HerdVision\tools\restore_dataset.py --snapshot .\HerdVision\datasets\counting --images-root "C:\data\Counting_Model" --output .\HerdVision\Counting_Model\restored_data
& $python .\HerdVision\Counting_Model\training\prepare_dataset.py --data-root .\HerdVision\Counting_Model\restored_data
powershell -ExecutionPolicy Bypass -File .\HerdVision\Counting_Model\training\start_training.ps1 -Name goat_count_new
```

Counting preparation audits labels/images and excludes duplicate training images.
It leaves validation/test membership unchanged. The counting trainer initializes
random YOLO11s weights for new runs; the included best checkpoint is for inference,
evaluation and body-model transfer. Use `train_goats.py --help` for resume, evaluation,
CPU selection and other settings.

## Build the next CVAT body-review batch

Batch 003 (100 images, 145 proposals) was issued using body_v2. Its corrections
have not yet been imported into the current 402-image reviewed snapshot.

```powershell
& $python .\HerdVision\tools\next_body_batch.py --images-root "C:\data\HerdVision_Body_Annotations\images" --previous-batches .\HerdVision\datasets\issued_cvat_body_review_100_batch003.csv --output "C:\results\body_batch004" --limit 100
```

Create a new CVAT task from the resulting `cvat/images.zip`. Upload
`cvat/annotations_cvat_1_1.xml` using **CVAT 1.1**. Review every image, including
zero-prediction images, then export Ultralytics YOLO Detection with images.
The helper excludes the reviewed snapshot and supplied previously issued batches.
Always pass all outstanding batch manifests. Native CVAT XML avoids the image
metadata lookup failure encountered with the earlier YOLO-only ZIP.
Standalone YOLO proposal labels use original class 4; model-internal labels and
the versioned body dataset use class 0. XML maps by the name `body`.

## Facial features and experimental identification

The legacy face model needs a separate OpenCV 4 environment. OpenCV 5 removed
the Darknet loader ([migration notes](https://github.com/opencv/opencv/wiki/OpenCV-4-to-5-migration)).
The transferred face workflow was tested using OpenCV 4.10.0 and NumPy 2.4.0.
Keep the counting/body environment unchanged.

```powershell
python -m venv .venv-face
.\.venv-face\Scripts\python.exe -m pip install -r .\HerdVision\requirements-face.txt
$facePython = (Resolve-Path .\.venv-face\Scripts\python.exe).Path
```

```powershell
& $facePython .\faceidmodel.py --source "C:\data\goat.jpg" --output "C:\results\goat_faces.jpg"
& $facePython .\HerdVision\Featureid_model\batch_processing.py --source "C:\data\goat_id_folders" --output "C:\results\face_crops"
& $python .\HerdVision\experiments\train_resnet18.py --data "C:\data\identity" --output "C:\results\goat_resnet18.pt"
```

The face CLI uses the existing YOLOv4 weights/configuration; GUI display is optional
with `--show`. The batch cropper preserves the existing highest-face-score policy.
Identity data must contain `train/<goat-id>` and `val/<goat-id>` folders. The
experimental classifier downloads ImageNet initialization on first use and has
not been trained or validated as part of this transfer.

## Validation and limits

```powershell
& $python -m unittest discover -s .\HerdVision\Counting_Model\training -p test_counting.py
& $python -m unittest discover -s .\HerdVision\tests
```

Related recording-session frames may span the original counting splits, so
test metrics can be optimistic for new farms/sessions. Body validation is small
and was used for model selection. Some body-label inconsistencies remain
(e.g. the head-inclusive box in 1115.jpg). Keep human review in the labeling loop.
