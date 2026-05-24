import io
import os
import json
import base64
import re

import cv2
import mediapipe as mp
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS

import torch
import torch.nn as nn
import numpy as np

# -----------------------------
# Flask setup
# -----------------------------
app = Flask(__name__)
CORS(app)

# -----------------------------
# Residual MLP Architecture Definition
# -----------------------------
class ResidualBlock(nn.Module):
    def __init__(self, size, dropout=0.2):
        super(ResidualBlock, self).__init__()
        self.fc1 = nn.Linear(size, size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(size, size)

    def forward(self, x):
        identity = x
        out = self.fc1(x)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return self.relu(out + identity)

class ResidualMLP(nn.Module):
    def __init__(self, input_size=167, hidden_size=256, num_classes=35):
        super(ResidualMLP, self).__init__()
        self.entry = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.block1 = ResidualBlock(hidden_size, dropout=0.3)
        self.block2 = ResidualBlock(hidden_size, dropout=0.3)
        self.block3 = ResidualBlock(hidden_size, dropout=0.3)
        self.classifier = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        x = self.entry(x)
        x = self.relu(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.classifier(x)
        return x

from preprocessing import normalize_and_extract_features

# -----------------------------
# Load Model weights
# -----------------------------
MODEL_PATH = "mlp_isl.pt"
model = None
CLASSES = []

if os.path.exists(MODEL_PATH):
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    CLASSES = state["classes"]
    
    model = ResidualMLP(
        input_size=state["input_size"],
        hidden_size=state["hidden_size"],
        num_classes=state["num_classes"]
    )
    model.load_state_dict(state["model_state"])
    model.eval()
    print(f"✅ Residual MLP Model loaded successfully with {len(CLASSES)} classes.")
else:
    print("⚠️  Warning: mlp_isl.pt not found. Waiting for training to complete.")

# -----------------------------
# Decode base64 image
# -----------------------------
def decode_data_url(data_url):
    match = re.match(
        r"^data:image/(png|jpeg|jpg);base64,(.+)$",
        data_url
    )
    if not match:
        raise ValueError("Invalid image format")
    img_bytes = base64.b64decode(match.group(2))
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return image

# -----------------------------
# Prediction endpoint
# -----------------------------
@app.route("/predict_mlp", methods=["POST"])
def predict_mlp():
    if model is None:
         return jsonify({"error": "Model training is not yet finished."}), 503

    try:
        data = request.get_json()
        
        # We expect parsed coordinates directly from the browser to save network bandwidth.
        if "landmarks" in data:
            landmarks = data["landmarks"]
            if len(landmarks) != 42:
                return jsonify({"error": "Invalid hand skeleton size"}), 400
            
            # Extract robust features here!
            features = normalize_and_extract_features(landmarks)
            x = torch.tensor([features], dtype=torch.float32)
        else:
            return jsonify({"error": "No MediaPipe landmarks provided"}), 400

        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[0].numpy()

        idx = int(np.argmax(probs))
        label = CLASSES[idx]
        confidence = float(probs[idx])

        top5 = sorted(
            [(CLASSES[i], float(p)) for i,p in enumerate(probs)],
            key=lambda x: x[1],
            reverse=True
        )[:5]

        return jsonify({
            "label": label,
            "confidence": confidence,
            "top5": top5
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

# -----------------------------
# Health endpoint
# -----------------------------
@app.route("/health")
def health():
    return jsonify({
        "status": "running Residual MLP backend",
        "classes": CLASSES
    })

# -----------------------------
# Run server
# -----------------------------
if __name__ == "__main__":
    print("🚀 Starting ISL Residual MLP server")
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )