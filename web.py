"""Local web app for the Pokémon type classification model."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_pokemon_model.joblib"

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Trained model not found at {MODEL_PATH}. Run model.py first."
    )

artifacts = joblib.load(MODEL_PATH)
try:
    model = artifacts["model"]
    label_encoder = artifacts["label_encoder"]
    feature_columns = artifacts["feature_columns"]
    best_model_name = artifacts["best_model_name"]
except KeyError as exc:
    raise RuntimeError(
        f"Model artifact is missing the required key: {exc.args[0]}"
    ) from exc

app = Flask(__name__, template_folder=str(BASE_DIR / "template"))
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/api/predict")
def predict():
    payload = request.get_json()
    if not isinstance(payload, dict):
        return jsonify(error="Request body must be a JSON object."), 400

    missing_features = [name for name in feature_columns if name not in payload]
    if missing_features:
        return jsonify(
            error="Missing required features.",
            missing_features=missing_features,
        ), 400

    values = {}
    for name in feature_columns:
        value = payload[name]
        if isinstance(value, bool):
            return jsonify(error=f"Feature '{name}' must be a finite number."), 400
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return jsonify(error=f"Feature '{name}' must be a finite number."), 400
        if not np.isfinite(numeric_value):
            return jsonify(error=f"Feature '{name}' must be a finite number."), 400
        values[name] = numeric_value

    prediction = model.predict(pd.DataFrame([values], columns=feature_columns))[0]
    predicted_type = label_encoder.inverse_transform([int(prediction)])[0]
    return jsonify(
        predicted_type=str(predicted_type),
        model=best_model_name,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
