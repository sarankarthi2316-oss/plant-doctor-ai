
import os
import sys
import json
import io
import numpy as np

from pathlib import Path
from PIL import Image, UnidentifiedImageError
from flask import Flask, jsonify, request
from flask_cors import CORS

# Project paths
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from read_pth import load_pth
from mobilenet_keras import build_parts, load_timm_weights, normalize_layer
from preprocess import load_image, to_array

app = Flask(__name__)
CORS(app)

# Maximum upload size: 10 MB
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


# Image validation
def validate_image(image_bytes):
    """Validate uploaded image before model inference."""

    if not image_bytes:
        raise ValueError("Uploaded image is empty.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:

            if img.format not in ("JPEG", "PNG", "WEBP"):
                raise ValueError(
                    "Only JPEG, PNG and WEBP images are supported."
                )

            width, height = img.size

            if width < 64 or height < 64:
                raise ValueError("Image resolution is too small.")

            if width > 10000 or height > 10000:
                raise ValueError("Image dimensions are too large.")

            img.verify()

    except UnidentifiedImageError:
        raise ValueError("Uploaded file is not a valid image.")

    return True


# Load model once when backend starts
print("Loading Plant Doctor model...")

bottom, top = build_parts()

pth_weights = load_pth(
    str(ROOT / "weights" / "mobilenetv2_100.pth")
)

load_timm_weights(bottom, top, pth_weights)

with open(ROOT / "data" / "classes.json", encoding="utf-8") as f:
    classes = json.load(f)

import keras
from keras import layers


def freeze_bn(model):
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            freeze_bn(layer)
        elif isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


freeze_bn(top)

head = keras.Sequential([
    top,
    layers.Dropout(0.3, name="drop"),
    layers.Dense(len(classes), name="classifier")
], name="top_model")

head.load_weights(
    str(ROOT / "models" / "top_best.weights.h5")
)

norm = normalize_layer()

print("Plant Doctor model loaded successfully!")


# Home route
@app.route("/")
def home():
    return jsonify({
        "project": "Plant Doctor AI",
        "status": "Backend running successfully"
    })


# Health check
@app.route("/api/health")
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": True,
        "classes_supported": len(classes)
    })


# Prediction API
@app.route("/api/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({
            "error": "Please upload a plant image."
        }), 400

    file = request.files["image"]

    if not file.filename:
        return jsonify({
            "error": "No image selected."
        }), 400

    try:
        image_bytes = file.read()

        # Validate uploaded image
        validate_image(image_bytes)

        # Use the same preprocessing as model evaluation
        image = load_image(image_bytes)
        image_array = to_array(image)
        image_array = np.expand_dims(image_array, axis=0)

        # Run model inference
        features = bottom(norm(image_array), training=False)
        logits = head(features, training=False).numpy()

        # Softmax
        exp_logits = np.exp(
            logits - np.max(logits, axis=1, keepdims=True)
        )

        probabilities = exp_logits / exp_logits.sum(
            axis=1, keepdims=True
        )

        top_indices = np.argsort(probabilities[0])[::-1][:3]

        top_predictions = []

        for index in top_indices:
            label = classes[int(index)]
            confidence = float(probabilities[0][index])

            parts = label.split("___", 1)

            crop_name = parts[0].replace("_", " ").replace(",", "")
            disease_name = (
                parts[1].replace("_", " ").replace(",", "")
                if len(parts) > 1 else "Unknown"
            )

            top_predictions.append({
                "crop": crop_name,
                "disease": disease_name,
                "class_name": label,
                "confidence_percent": round(confidence * 100, 2)
            })

        predicted_index = int(top_indices[0])
        confidence = float(probabilities[0][predicted_index])
        predicted_label = classes[predicted_index]

        parts = predicted_label.split("___", 1)

        crop = parts[0].replace("_", " ").replace(",", "")

        disease = (
            parts[1].replace("_", " ").replace(",", "")
            if len(parts) > 1 else "Unknown"
        )

        return jsonify({
            "top_predictions": top_predictions,
            "success": True,
            "crop": crop,
            "disease": disease,
            "class_name": predicted_label,
            "confidence_percent": round(confidence * 100, 2),
            "warning": (
                "AI prediction only. This is not a confirmed diagnosis. "
                "Confidence is uncalibrated and may not reflect actual accuracy."
            )
        })

    except (ValueError, UnidentifiedImageError) as error:
        return jsonify({
            "error": str(error)
        }), 400

    except Exception:
        app.logger.exception("Prediction processing failed")

        return jsonify({
            "error": "Unable to process this image."
        }), 400


# Run Flask
if __name__ == "__main__":
    app.run(debug=True, port=5000)
