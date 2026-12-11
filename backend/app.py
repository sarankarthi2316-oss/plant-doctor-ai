
import os
import sys
import json
import numpy as np

from pathlib import Path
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

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Load model once when the backend starts
print("Loading Plant Doctor model...")

bottom, top = build_parts()

pth_weights = load_pth(
    str(ROOT / "weights" / "mobilenetv2_100.pth")
)

load_timm_weights(bottom, top, pth_weights)

classes = json.load(
    open(ROOT / "data" / "classes.json", encoding="utf-8")
)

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


@app.route("/")
def home():
    return jsonify({
        "project": "Plant Doctor AI",
        "status": "Backend running successfully"
    })


@app.route("/api/health")
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": True,
        "classes_supported": len(classes)
    })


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

        predicted_index = int(np.argmax(probabilities[0]))
        confidence = float(probabilities[0][predicted_index])

        predicted_label = classes[predicted_index]

        parts = predicted_label.split("___", 1)

        crop = parts[0].replace("_", " ").replace(",", "")

        disease = (
            parts[1].replace("_", " ").replace(",", "")
            if len(parts) > 1 else "Unknown"
        )

        return jsonify({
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

    except Exception as error:
        return jsonify({
            "error": "Unable to process this image.",
            "details": str(error)
        }), 400


if __name__ == "__main__":
    app.run(debug=True, port=5000)
