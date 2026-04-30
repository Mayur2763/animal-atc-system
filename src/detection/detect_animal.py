from ultralytics import YOLO
import cv2

# Load model once
model = YOLO("models/animal_detector.pt")

# ✅ IMPORTANT: Update these after checking your model labels
VALID_CLASSES = [0, 1]   # Example: 0=cow, 1=buffalo

def detect_animal(image_path):

    img = cv2.imread(image_path)

    if img is None:
        return None

    results = model(image_path)

    best_box = None
    best_conf = 0

    for r in results:

        if r.boxes is None:
            continue

        for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):

            label = int(cls)
            confidence = float(conf)

            # 🔍 Debug (use once if needed)
            # print("Detected:", label, "Confidence:", confidence)

            # ❌ Ignore low confidence
            if confidence < 0.5:
                continue

            # ❌ Ignore non-animal classes
            if label not in VALID_CLASSES:
                continue

            # ✅ Pick BEST detection (highest confidence)
            if confidence > best_conf:
                best_conf = confidence
                best_box = box

    # ❌ No valid animal found
    if best_box is None:
        return None

    # ✅ Crop best animal
    x1, y1, x2, y2 = map(int, best_box)

    # Safety clipping
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(img.shape[1], x2)
    y2 = min(img.shape[0], y2)

    animal = img[y1:y2, x1:x2]

    # ❌ Avoid empty crop
    if animal.size == 0:
        return None

    return animal