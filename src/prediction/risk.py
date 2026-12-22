import joblib
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

model = joblib.load(ROOT / "models" / "lightgbm_risk_model.pkl")
features = joblib.load(ROOT / "models" / "risk_features.pkl")
threshold = joblib.load(ROOT / "models" / "risk_threshold.pkl")


def predict_risk(data):
    df = pd.DataFrame([data], columns=features)

    probability = model.predict_proba(df)[0][1]
    prediction = int(probability >= threshold)

    return {
        "risk": "Distressed" if prediction else "Healthy",
        "distress_probability": round(float(probability) * 100, 2)
    }