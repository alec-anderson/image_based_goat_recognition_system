# Reviewed annotation snapshots

body_v3: 402 reviewed images, 348 train / 54 validation, 843 boxes. Includes 12 reviewed negatives. Internal class 0 is body.

counting: original train/valid/test labels and image membership. Run Counting_Model/training/prepare_dataset.py after restoring images to audit and deduplicate the training set.

Raw images are not committed. Use tools/restore_dataset.py with the corresponding local image root; see the repository README. Body image hashes are checked. Counting source hashes were not recorded here; its full audit runs after restoration.

issued_*.csv files prevent reissuing images. Batch 003 remains unreviewed and is excluded from training ground truth.
