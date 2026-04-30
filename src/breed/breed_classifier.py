import cv2
import numpy as np
import json
from tensorflow.keras.models import load_model

# Load model
model = load_model("breed_model.h5")

# Load class labels
with open("classes.json", "r") as f:
    class_indices = json.load(f)

classes = list(class_indices.keys())

def classify_breed(image):

    img = cv2.resize(image, (224,224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)
    return classes[np.argmax(pred)]