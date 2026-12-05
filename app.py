
from flask import Flask, render_template, request, jsonify
import os
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Lokasi model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR, "models", "drybean_pipeline.joblib"
)

# Daftar fitur
FEATURES = [
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
    "AspectRation", "Eccentricity", "ConvexArea", "EquivDiameter",
    "Extent", "Solidity", "roundness", "Compactness",
    "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4"
]

# Memuat model sekali saat aplikasi dimulai
model = None

try:
    model = joblib.load(MODEL_PATH)
    print("Model berhasil dimuat.")
except Exception as exc:
    print(f"Gagal memuat model: {exc}")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():

    if model is None:
        return jsonify({
            "ok": False,
            "message": "Model belum berhasil dimuat."
        }), 503

    payload = request.get_json(silent=True) or {}

    missing = [
        name for name in FEATURES
        if name not in payload or payload[name] in ("", None)
    ]

    if missing:
        return jsonify({
            "ok": False,
            "message": "Lengkapi seluruh 16 fitur terlebih dahulu.",
            "missing": missing
        }), 400

    try:
        row = {}

        for name in FEATURES:
            value = float(payload[name])

            if not np.isfinite(value):
                raise ValueError(
                    f"Nilai {name} harus berupa angka yang valid."
                )

            row[name] = value

        X = pd.DataFrame([row], columns=FEATURES)

        prediction = str(model.predict(X)[0])

        probabilities = {}

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[0]
            classes = model.classes_

            probabilities = {
                str(c): round(float(p) * 100, 2)
                for c, p in zip(classes, probs)
            }

        return jsonify({
            "ok": True,
            "prediction": prediction,
            "probabilities": probabilities
        })

    except (ValueError, TypeError) as exc:
        return jsonify({
            "ok": False,
            "message": str(exc)
        }), 400

    except Exception as exc:
        print(f"Prediction error: {exc}")

        return jsonify({
            "ok": False,
            "message": "Terjadi kesalahan saat melakukan prediksi."
        }), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
