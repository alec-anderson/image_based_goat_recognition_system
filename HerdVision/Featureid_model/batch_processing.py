"""Crop the highest-scoring face from each image in goat-ID subfolders."""
import argparse
import cv2
import numpy as np
from pathlib import Path
def main():
    here=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--config",type=Path,default=here/"Weights/yolov4-custom.cfg")
    parser.add_argument("--weights",type=Path,default=here.parent/"models/face_yolov4_best.weights")
    args=parser.parse_args()
    if not hasattr(cv2.dnn,"readNetFromDarknet"):
        raise RuntimeError("This YOLOv4 model requires the separate OpenCV 4 face environment. Install HerdVision/requirements-face.txt in a separate venv; see README.")
    # --------------------------------------------------
    # PATHS
    # --------------------------------------------------

    base = Path(__file__).resolve().parent

    cfg_path = args.config
    weights_path = args.weights

    dataset_path = args.source.resolve()
    output_path = args.output.resolve()

    output_path.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------

    net = cv2.dnn.readNetFromDarknet(
        str(cfg_path),
        str(weights_path)
    )

    layer_names = net.getLayerNames()

    output_layers = [
        layer_names[i - 1]
        for i in net.getUnconnectedOutLayers().flatten()
    ]

    print("Model loaded.")

    # --------------------------------------------------
    # SETTINGS
    # --------------------------------------------------

    CONF_THRESHOLD = 0.50
    FACE_CLASS_ID = 0

    valid_extensions = {
        ".jpg",
        ".jpeg",
        ".png"
    }

    total_images = 0
    faces_found = 0
    failures = []

    # --------------------------------------------------
    # PROCESS EACH GOAT FOLDER
    # --------------------------------------------------

    for goat_folder in dataset_path.iterdir():

        if not goat_folder.is_dir():
            continue

        goat_id = goat_folder.name

        goat_output = output_path / goat_id
        goat_output.mkdir(parents=True, exist_ok=True)

        print(f"\nProcessing goat {goat_id}")

        for image_path in goat_folder.iterdir():

            if image_path.suffix.lower() not in valid_extensions:
                continue

            total_images += 1

            image = cv2.imread(str(image_path))

            if image is None:
                failures.append(
                    (str(image_path), "Could not read image")
                )
                continue

            h, w = image.shape[:2]

            # ------------------------------------------
            # PREPARE IMAGE
            # ------------------------------------------

            blob = cv2.dnn.blobFromImage(
                image,
                scalefactor=1 / 255.0,
                size=(608, 608),
                swapRB=True,
                crop=False
            )

            net.setInput(blob)

            outputs = net.forward(output_layers)

            # ------------------------------------------
            # FIND BEST FACE DETECTION
            # ------------------------------------------

            best_confidence = 0
            best_box = None

            for output in outputs:

                for detection in output:

                    scores = detection[5:]

                    class_id = int(
                        np.argmax(scores)
                    )

                    confidence = float(
                        scores[class_id]
                    )

                    if (
                        class_id == FACE_CLASS_ID
                        and confidence > CONF_THRESHOLD
                        and confidence > best_confidence
                    ):

                        center_x = int(
                            detection[0] * w
                        )

                        center_y = int(
                            detection[1] * h
                        )

                        box_w = int(
                            detection[2] * w
                        )

                        box_h = int(
                            detection[3] * h
                        )

                        x = int(
                            center_x - box_w / 2
                        )

                        y = int(
                            center_y - box_h / 2
                        )

                        best_confidence = confidence

                        best_box = (
                            x,
                            y,
                            box_w,
                            box_h
                        )

            # ------------------------------------------
            # SAVE FACE CROP
            # ------------------------------------------

            if best_box is None:

                failures.append(
                    (
                        str(image_path),
                        "No face detected"
                    )
                )

                continue

            x, y, box_w, box_h = best_box

            # Add padding around face
            padding = 0.15

            pad_x = int(
                box_w * padding
            )

            pad_y = int(
                box_h * padding
            )

            x1 = max(
                0,
                x - pad_x
            )

            y1 = max(
                0,
                y - pad_y
            )

            x2 = min(
                w,
                x + box_w + pad_x
            )

            y2 = min(
                h,
                y + box_h + pad_y
            )

            face_crop = image[
                y1:y2,
                x1:x2
            ]

            if face_crop.size == 0:

                failures.append(
                    (
                        str(image_path),
                        "Empty crop"
                    )
                )

                continue

            save_path = (
                goat_output
                / image_path.name
            )

            cv2.imwrite(
                str(save_path),
                face_crop
            )

            faces_found += 1

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n------------------------------")
    print("Processing complete")
    print("------------------------------")

    print(
        f"Total images: {total_images}"
    )

    print(
        f"Faces found: {faces_found}"
    )

    print(
        f"Failures: {len(failures)}"
    )

    if total_images > 0:

        print(
            f"Detection rate: "
            f"{faces_found / total_images * 100:.2f}%"
        )

    # Save failure log

    failure_file = (
        output_path
        / "failed_images.txt"
    )

    with open(
        failure_file,
        "w"
    ) as f:

        for filename, reason in failures:

            f.write(
                f"{filename}\t{reason}\n"
            )

    print(
        f"\nFailure log saved to:"
        f"\n{failure_file}"
    )

if __name__=="__main__": main()
