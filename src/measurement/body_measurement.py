import cv2
import numpy as np
import math

def extract_body_features(image):

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Edge detection
    edges = cv2.Canny(gray, 50, 150)

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        raise Exception("No animal detected")

    # Select largest contour (animal body)
    largest = max(contours, key=cv2.contourArea)

    # Bounding box
    x, y, w, h = cv2.boundingRect(largest)

    # ================= BASIC FEATURES =================
    body_length = w
    height_withers = h
    chest_width = int(w * 0.35)

    body_depth = int(h * 0.6)
    heart_girth = int(w * 0.8)
    rump_width = int(w * 0.5)

    # ================= ANGLE =================
    [vx, vy, x0, y0] = cv2.fitLine(largest, cv2.DIST_L2, 0, 0.01, 0.01)
    vx, vy = float(vx), float(vy)

    angle = math.degrees(math.atan2(vy, vx))
    rump_angle = abs(int(angle))

    # ================= SHAPE FEATURES =================
    aspect_ratio = round(w / h, 2)

    area = int(cv2.contourArea(largest))  # 🔥 NEW
    bounding_area = w * h
    compactness = round(area / bounding_area, 2)

    perimeter = int(cv2.arcLength(largest, True))

    diagonal = int((w**2 + h**2) ** 0.5)

    shoulder_width = int(w * 0.6)
    abdomen_width = int(w * 0.7)

    hl_ratio = round(h / w, 2)

    rectangularity = round(w / h, 2)  # 🔥 NEW

    # ================= SYMMETRY (ADVANCED) =================
    try:
        roi = image[y:y+h, x:x+w]

        left = roi[:, :w//2]
        right = roi[:, w//2:]

        right_flipped = cv2.flip(right, 1)

        # Resize to match shapes if needed
        min_width = min(left.shape[1], right_flipped.shape[1])
        left = left[:, :min_width]
        right_flipped = right_flipped[:, :min_width]

        symmetry = round(np.mean(cv2.absdiff(left, right_flipped)), 2)
    except:
        symmetry = 0

    # ================= RESULT IMAGE =================
    result = image.copy()

    # ================= RETURN =================
    return (
        body_length, height_withers, chest_width, rump_angle,
        body_depth, heart_girth, rump_width,
        aspect_ratio, compactness,
        area, perimeter, diagonal,
        shoulder_width, abdomen_width,
        hl_ratio, rectangularity, symmetry,
        result
    )