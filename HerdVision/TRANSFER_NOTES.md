# Transfer decisions

Prepared from the current HerdVision working folder and selected external scripts.
Original working files and older dataset/model versions were not modified.

Included:
- Current counting scratch-training, preparation/audit, inference/counting,
  validation, tests, GPU setup and background launch/sleep-protection scripts.
- Body v1/v2 training, reviewed-data preparation/import scripts, prediction and
  native CVAT packaging. Historical import replays now accept archive paths.
- Reusable batch-selection and compact counting-preview tools, replacing steps
  previously executed as inline commands.
- Current YOLOv4 face detector and face cropper with command-line paths.
  Existing top-level faceidmodel.py and HerdVision/src/batch_processing.py
  remain compatibility entry points.
- External ResNet18 classifier prototype from Documents/Python Scripts,
  clearly marked experimental, with Windows-safe entry point.
- External YOLO annotation viewer from Downloads; old CSV conversion utility
  retained under tools/legacy. These are optional legacy utilities.
- Body v3 reviewed labels and exact split/hash manifest (402 images, 843 boxes),
  original counting labels/splits (run prepare_dataset for deduplication),
  reviewed/issued batch membership, metrics and training curves in CSV form.
- Best counting, body v1, body v2 and YOLOv4 face checkpoints via Git LFS,
  with file hashes in models/manifest.json.

Excluded:
- Obsolete herdvision_yolo and counting_model_setup staging copies in Altus outputs.
  Their deployment scripts were tied to the old staging layout; the retained
  setup/prepare/train commands replace that bootstrap sequence.
- Duplicate repository checkouts, virtual environments, caches, live status/PID
  files, logs, raw image collections, CVAT ZIPs, annotated image copies,
  interim epoch/resume checkpoints, and the unused YOLOv4-tiny weights.
- External face-test screenshots referenced by the old face script. They are
  sample media, not code dependencies; --source now selects the input.
- Dataset archives in Downloads: reviewed annotation content and provenance
  are retained, while full original images stay outside Git.

Archive replay scripts are historical utilities, not required to use the current
models or restore the committed body snapshot. Their local review manifests and
original export ZIPs must be supplied if replaying the old import sequence.
For ordinary use, restore_dataset.py is the supported path.

The latest original rework wins the conflicting annotation for 1007.jpg.
The rework added six extra labeled images and corrected six validation labels.
Body batch 003 is still recorded as unreviewed; proposal labels are not training
ground truth. Whole-dataset images without known review status are not negatives.

TRANSFER_MANIFEST.json records copied source-file hashes before portability edits.
models/manifest.json records exact transferred model hashes. Evaluation JSON
paths use placeholders instead of the originating user's absolute machine paths.
