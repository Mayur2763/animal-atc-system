import sys
import os
import cv2

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flask import Flask, request, jsonify

from src.detection.detect_animal import detect_animal
from src.measurement.body_measurement import extract_body_features
from src.scoring.atc_score import calculate_atc_score
from src.database.db import save_record
from src.breed.breed_classifier import classify_breed   # ✅ NEW

app = Flask(__name__)

UPLOAD_FOLDER = "web/static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ================= HOME =================
@app.route("/")
def home():
    return "ATC API is running. Use POST /api/atc"


# ================= VALIDATION =================
def validate_animal_shape(image):

    h, w, _ = image.shape
    ratio = w / h

    if ratio < 0.5 or ratio > 3:
        return False

    if h < 100 or w < 100:
        return False

    return True


# ================= API =================
@app.route("/api/atc", methods=["POST"])
def analyze_animal():

    if 'image' not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files['image']

    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    # ===== DETECT =====
    animal = detect_animal(path)

    if animal is None or not validate_animal_shape(animal):
        return jsonify({"error": "Invalid cattle/buffalo image"}), 400

    # ===== BREED =====
    try:
        breed = classify_breed(animal)
    except:
        breed = "Unknown"

    # ===== FEATURES =====
    try:
        (
            length, height, chest, rump,
            body_depth, heart_girth, rump_width,
            aspect_ratio, compactness,
            body_area, perimeter, diagonal,
            shoulder_width, abdomen_width,
            hl_ratio, rectangularity, symmetry,
            _
        ) = extract_body_features(animal)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    # ===== SCORE =====
    score = calculate_atc_score(length, height, chest, rump)

    # ===== SAVE =====
    save_record(length, height, chest, rump, score)

    # ===== UNIT CONVERSION =====
    px_to_cm = 0.45

    # ================= RESPONSE =================
    return jsonify({

        # 🔥 BASIC
        "breed": breed,

        "body_length_px": length,
        "body_length_cm": round(length * px_to_cm),

        "height_px": height,
        "height_cm": round(height * px_to_cm),

        "chest_width_px": chest,
        "chest_width_cm": round(chest * px_to_cm),

        "rump_angle": rump,

        "body_depth": body_depth,
        "heart_girth": heart_girth,
        "rump_width": rump_width,

        # 🔥 ADVANCED
        "aspect_ratio": aspect_ratio,
        "compactness": compactness,
        "body_area": body_area,
        "perimeter": perimeter,
        "diagonal_length": diagonal,
        "shoulder_width": shoulder_width,
        "abdomen_width": abdomen_width,
        "height_length_ratio": hl_ratio,
        "rectangularity": rectangularity,
        "symmetry_score": symmetry,

        # 🔥 FINAL
        "atc_score": score
    })


# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)