"""Web demo: enter the survey answers and see the risk each model predicts.

First run:  python demo/train_models.py
Then run:   python demo/app.py     and open http://127.0.0.1:5050
"""
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

HERE = Path(__file__).parent
if not (HERE / "models.joblib").exists():
    raise SystemExit("No saved models yet. Run this first:  python demo/train_models.py")

saved = joblib.load(HERE / "models.joblib")
LR, GB, FEATURES, AVERAGE = saved["lr"], saved["gb"], saved["features"], saved["average"]

app = Flask(__name__)


@app.get("/")
def page():
    return send_from_directory(HERE, "index.html")


@app.post("/predict")
def predict():
    answers = request.get_json()
    try:
        row = pd.DataFrame([[float(answers[name]) for name in FEATURES]], columns=FEATURES)
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Send one number for each survey question."), 400

    # How far each answer moves the logistic regression estimate, compared with an average person.
    push = LR["lr"].coef_[0] * LR["scale"].transform(row)[0]

    return jsonify(
        lr=float(LR.predict_proba(row)[0, 1]),
        gb=float(GB.predict_proba(row)[0, 1]),
        average=AVERAGE,
        push=dict(zip(FEATURES, push.tolist())),
    )


if __name__ == "__main__":
    app.run(port=5050)  # not 5000, because AirPlay already uses that port on Macs
