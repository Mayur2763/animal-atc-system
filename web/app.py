import sys
import os
import cv2
import base64
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flask import Flask, render_template, request, jsonify
from reportlab.pdfgen import canvas

from src.detection.detect_animal import detect_animal
from src.measurement.body_measurement import extract_body_features
from src.scoring.atc_score import calculate_atc_score
from src.database.db import save_record
from src.breed.breed_classifier import classify_breed

app = Flask(__name__)

UPLOAD_FOLDER = "web/static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# ================= HOME =================
@app.route("/")
def home():
    return render_template("index.html")


# ================= UPLOAD =================
@app.route("/analyze", methods=["POST"])
def analyze():

    if "image" not in request.files:
        return "No image uploaded ❌"

    file = request.files["image"]

    if file.filename == "":
        return "No file selected ❌"

    path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(path)

    return process_image(path, file.filename)


# ================= MOBILE CAMERA =================
@app.route("/capture_browser", methods=["POST"])
def capture_browser():

    data = request.json.get("image")

    if data is None:
        return "No image received ❌"

    try:
        image_data = data.split(",")[1]
        image_bytes = base64.b64decode(image_data)

        np_arr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if img is None:
            return "Image decoding failed ❌"

        filename = "browser_capture.jpg"
        path = os.path.join(app.config["UPLOAD_FOLDER"], filename)

        cv2.imwrite(path, img)

        return process_image(path, filename)

    except Exception as e:
        return f"Camera error ❌: {str(e)}"


# ================= VALIDATION =================
def validate_animal_shape(image):

    h, w, _ = image.shape
    ratio = w / h

    if ratio < 0.5 or ratio > 3:
        return False

    if h < 100 or w < 100:
        return False

    return True


# ================= MAIN PROCESS =================
def process_image(path, filename):

    animal = detect_animal(path)

    if animal is None or not validate_animal_shape(animal):
        return "Please upload cattle or buffalo image only ❌"

    try:
        breed = classify_breed(animal)
    except:
        breed = "Unknown"

    (
        length, height, chest, rump,
        body_depth, heart_girth, rump_width,
        aspect_ratio, compactness,
        body_area, perimeter, diagonal,
        shoulder_width, abdomen_width,
        hl_ratio, rectangularity, symmetry,
        output_img
    ) = extract_body_features(animal)

    score = calculate_atc_score(length, height, chest, rump)

    save_record(length, height, chest, rump, score)

    px_to_cm = 0.45

    length_cm = round(length * px_to_cm)
    height_cm = round(height * px_to_cm)
    chest_cm = round(chest * px_to_cm)

    result_filename = "result_" + filename
    result_path = os.path.join(app.config["UPLOAD_FOLDER"], result_filename)
    cv2.imwrite(result_path, output_img)

    # ================= PDF =================
    pdf_filename = "report_" + filename.split(".")[0] + ".pdf"
    pdf_path = os.path.join(app.config["UPLOAD_FOLDER"], pdf_filename)

    c = canvas.Canvas(pdf_path)

    c.setFont("Helvetica-Bold", 18)
    c.drawString(140, 800, "ATC Classification Report")

    c.drawImage(result_path, 100, 470, width=400, height=280)

    y = 440
    c.setFont("Helvetica-Bold", 13)
    c.drawString(100, y, "Basic Measurements")
    y -= 20

    c.setFont("Helvetica", 11)

    basic = [
        f"Breed : {breed}",
        f"Body Length : {length}px (~{length_cm} cm)",
        f"Height : {height}px (~{height_cm} cm)",
        f"Chest Width : {chest}px (~{chest_cm} cm)",
        f"Body Depth : {body_depth}px",
        f"Heart Girth : {heart_girth}px",
        f"Rump Width : {rump_width}px",
        f"Rump Angle : {rump}°"
    ]

    for f in basic:
        c.drawString(100, y, f)
        y -= 18

    y -= 10
    c.setFont("Helvetica-Bold", 13)
    c.drawString(100, y, "Advanced Features")
    y -= 20

    c.setFont("Helvetica", 11)

    advanced = [
        f"Aspect Ratio : {aspect_ratio}",
        f"Compactness : {compactness}",
        f"Body Area : {body_area} px²",
        f"Perimeter : {perimeter} px",
        f"Diagonal : {diagonal} px",
        f"Shoulder Width : {shoulder_width} px",
        f"Abdomen Width : {abdomen_width} px",
        f"H/L Ratio : {hl_ratio}",
        f"Rectangularity : {rectangularity}",
        f"Symmetry : {symmetry}"
    ]

    for f in advanced:
        c.drawString(100, y, f)
        y -= 18

    y -= 10
    c.setFont("Helvetica-Bold", 14)
    c.drawString(100, y, f"ATC Score : {score}")

    c.save()

    return render_template(
        "index.html",
        result_image="static/uploads/" + result_filename,
        breed=breed,
        length=length,
        height=height,
        chest=chest,
        rump=rump,
        body_depth=body_depth,
        heart_girth=heart_girth,
        rump_width=rump_width,
        aspect_ratio=aspect_ratio,
        compactness=compactness,
        score=score,
        length_cm=length_cm,
        height_cm=height_cm,
        chest_cm=chest_cm,
        pdf_file="static/uploads/" + pdf_filename
    )


# ================= API =================
@app.route("/api/atc", methods=["POST"])
def api_analyze():

    if 'image' not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files['image']

    path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(path)

    animal = detect_animal(path)

    if animal is None or not validate_animal_shape(animal):
        return jsonify({"error": "Invalid cattle/buffalo image"}), 400

    try:
        breed = classify_breed(animal)
    except:
        breed = "Unknown"

    (
        length, height, chest, rump,
        body_depth, heart_girth, rump_width,
        aspect_ratio, compactness,
        body_area, perimeter, diagonal,
        shoulder_width, abdomen_width,
        hl_ratio, rectangularity, symmetry,
        _
    ) = extract_body_features(animal)

    score = calculate_atc_score(length, height, chest, rump)

    px_to_cm = 0.45

    return jsonify({

        "breed": breed,

        "body_length": {
            "px": length,
            "cm": round(length * px_to_cm)
        },

        "height": {
            "px": height,
            "cm": round(height * px_to_cm)
        },

        "chest_width": {
            "px": chest,
            "cm": round(chest * px_to_cm)
        },

        "rump_angle": f"{rump}°",

        "body_depth": f"{body_depth} px",
        "heart_girth": f"{heart_girth} px",
        "rump_width": f"{rump_width} px",

        "aspect_ratio": aspect_ratio,
        "compactness": compactness,
        "body_area": f"{body_area} px²",
        "perimeter": f"{perimeter} px",
        "diagonal_length": f"{diagonal} px",

        "shoulder_width": f"{shoulder_width} px",
        "abdomen_width": f"{abdomen_width} px",

        "height_length_ratio": hl_ratio,
        "rectangularity": rectangularity,
        "symmetry_score": symmetry,

        "atc_score": score
    })


# ================= RUN =================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)