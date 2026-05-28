from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.model_utils import load_model

app = FastAPI(title="ML Customer Churn Predictor", version="1.0.0")
MODEL_PATH = "models/churn_model.joblib"
model = None


class ChurnRequest(BaseModel):
    tenure_months: int = Field(..., ge=0, le=120)
    monthly_charges: float = Field(..., ge=0)
    total_charges: float = Field(..., ge=0)
    support_calls: int = Field(..., ge=0)
    contract_type: str
    internet_service: str
    payment_method: str


@app.on_event("startup")
def load_artifact():
    global model
    if not Path(MODEL_PATH).exists():
        # Import locally so the API can self-heal by training once if model is missing.
        from train import main as train_main

        train_main()
    model = load_model(MODEL_PATH)


@app.get("/")
def home():
    return {"message": "ML Customer Churn Predictor is running. Go to /docs for API testing."}


@app.post("/predict")
def predict_churn(request: ChurnRequest):
    row = pd.DataFrame([request.model_dump()])
    probability = float(model.predict_proba(row)[0][1])
    prediction = int(probability >= 0.5)

    return {
        "churn_prediction": prediction,
        "churn_probability": round(probability, 4),
        "risk_level": "high" if probability >= 0.7 else "medium" if probability >= 0.4 else "low",
    }
