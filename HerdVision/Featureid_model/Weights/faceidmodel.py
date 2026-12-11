"""Detect facial regions with the existing YOLOv4 model."""
import argparse
import cv2
import numpy as np
from pathlib import Path

def main():
    here=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--weights",type=Path,default=here.parents[1]/"models/face_yolov4_best.weights")
    parser.add_argument("--config",type=Path,default=here/"yolov4-custom.cfg")
    parser.add_argument("--conf",type=float,default=.25)
    parser.add_argument("--show",action="store_true")
    args=parser.parse_args()
    if not hasattr(cv2.dnn,"readNetFromDarknet"):
        raise RuntimeError("This YOLOv4 model requires the separate OpenCV 4 face environment. Install HerdVision/requirements-face.txt in a separate venv; see README.")
    # --------------------------------------------------
    # PATHS
    # --------------------------------------------------
    base = Path(__file__).resolve().parent
    cfg_path = args.config
    weights_path = args.weights
    image_path = args.source.resolve()
    classes_path = base / "classes.txt"

    # --------------------------------------------------
    # LOAD CLASS NAMES
    # --------------------------------------------------
    with open(classes_path, "r") as f:
        classes = [
            line.strip()
            for line in f.readlines()
            if line.strip()
        ]

    print("Classes:", classes)

    # --------------------------------------------------
    # LOAD NETWORK
    # --------------------------------------------------
    net = cv2.dnn.readNetFromDarknet(str(cfg_path), str(weights_path))

    stored_values = 0
    for name in net.getLayerNames():
        layer = net.getLayer(net.getLayerId(name))
        for blob in layer.blobs:
            stored_values += blob.size

    print(f"Stored parameter values exposed by OpenCV: {stored_values:,}")

    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

    print("YOLOv4 model loaded successfully")

    # --------------------------------------------------
    # LOAD IMAGE
    # --------------------------------------------------
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    h, w = image.shape[:2]

    # --------------------------------------------------
    # CREATE BLOB
    # --------------------------------------------------
    blob = cv2.dnn.blobFromImage(
        image,
        scalefactor=1/255.0,
        size=(608, 608),
        swapRB=True,
        crop=False
    )

    net.setInput(blob)

    # --------------------------------------------------
    # FORWARD PASS
    # --------------------------------------------------
    outputs = net.forward(output_layers)

    for name, output in zip(output_layers, outputs):
        print(f"{name}: shape={output.shape}")
        if output.size:
            print("  sample prediction vector:", output.reshape(-1, output.shape[-1])[0])

    # --------------------------------------------------
    # PARSE DETECTIONS
    # --------------------------------------------------
    boxes = []
    confidences = []
    class_ids = []

    conf_threshold = args.conf
    nms_threshold = 0.4

    for output in outputs:
        for detection in output:
            objectness = float(detection[4])
            class_scores = detection[5:]
            class_id = int(np.argmax(class_scores))
            confidence = objectness * float(class_scores[class_id])

            if confidence > conf_threshold:
                center_x = int(detection[0] * w)
                center_y = int(detection[1] * h)
                box_w = int(detection[2] * w)
                box_h = int(detection[3] * h)

                x = int(center_x - box_w / 2)
                y = int(center_y - box_h / 2)

                boxes.append([x, y, box_w, box_h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # --------------------------------------------------
    # NON-MAX SUPPRESSION
    # --------------------------------------------------
    indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_threshold, nms_threshold)

    # --------------------------------------------------
    # DRAW RESULTS
    # --------------------------------------------------
    colors = {
        "face": (0, 255, 0),    # green
        "eye": (255, 0, 0),     # blue
        "mouth": (0, 0, 255),   # red
        "ear": (0, 255, 255)    # yellow
    }

    if len(indices) > 0:
        for i in indices.flatten():
            x, y, box_w, box_h = boxes[i]
            class_name = classes[class_ids[i]]
            conf = confidences[i]

            color = colors.get(class_name, (255, 255, 255))

            cv2.rectangle(image, (x, y), (x + box_w, y + box_h), color, 2)
            label = f"{class_name}: {conf:.2f}"
            cv2.putText(
                image,
                label,
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            print(f"Detected {class_name} with confidence {conf:.3f} at [{x}, {y}, {box_w}, {box_h}]")
    else:
        print("No detections found.")

    # --------------------------------------------------
    # SAVE OUTPUT
    # --------------------------------------------------
    output_path = args.output
    output_path.parent.mkdir(parents=True,exist_ok=True)
    cv2.imwrite(str(output_path), image)

    print(f"Saved output image to: {output_path}")

    # Optional display
    if args.show:
        cv2.imshow("Detections", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__=="__main__": main()
