import cv2
import numpy as np
from pathlib import Path

# --------------------------------------------------
# PATHS
# --------------------------------------------------
base = Path(r"C:\Users\aalec\OneDrive - Oklahoma A and M System\HerdVision\Weights")
image_base=Path(r"C:\Users\aalec\OneDrive - Oklahoma A and M System\Stone, Ethan John's files - HerdVision\Images and Media\Sprint 3\Screenshot 2026-10-18 191131")
cfg_path = base / "yolov4-custom.cfg"
weights_path = base / "yolov4-custom_best.weights"
imagename= "Screenshot 2026-10-18 192231"
image_path = image_base / f"{imagename}.png"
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

# --------------------------------------------------
# PARSE DETECTIONS
# --------------------------------------------------
boxes = []
confidences = []
class_ids = []

conf_threshold = 0.25
nms_threshold = 0.4

for output in outputs:
    for detection in output:
        scores = detection[5:]
        class_id = np.argmax(scores)
        confidence = scores[class_id]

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
output_path = base / f"{imagename}_detected.png"
cv2.imwrite(str(output_path), image)

print(f"Saved output image to: {output_path}")

# Optional display
cv2.imshow("Detections", image)
cv2.waitKey(0)
cv2.destroyAllWindows()