"""
Cart Intent — Prediction REST API
MLOps Term Project | Michael Cui | EN.635.603.82

A FastAPI service that exposes the trained XGBoost model as a REST endpoint.
Send a shopping session as JSON to POST /predict and receive the purchase
probability plus an at-risk decision. Interactive docs are auto-generated at /docs.
"""

from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
import joblib

app = FastAPI(
    title="Cart Intent Prediction API",
    description="Predicts online purchase intent from a shopping session.",
    version="1.0.0",
)

model = joblib.load("cart_intent_model.joblib")
THRESHOLD = 0.50


class Session(BaseModel):
    """One shopping session. Defaults describe a neutral session so the /docs
    page can be executed with a single click."""
    Administrative: int = 0
    Administrative_Duration: float = 0.0
    Informational: int = 0
    Informational_Duration: float = 0.0
    ProductRelated: int = 10
    ProductRelated_Duration: float = 400.0
    BounceRates: float = 0.02
    ExitRates: float = 0.04
    PageValues: float = 5.0
    SpecialDay: float = 0.0
    Month: str = "Nov"
    OperatingSystems: int = 2
    Browser: int = 2
    Region: int = 1
    TrafficType: int = 2
    VisitorType: str = "Returning_Visitor"
    Weekend: bool = False


@app.get("/")
def health():
    """Simple health check."""
    return {"status": "ok", "service": "cart-intent-prediction-api"}


@app.post("/predict")
def predict(session: Session):
    """Score one session and return the purchase probability and decision."""
    X = pd.DataFrame([session.model_dump()])
    prob = float(model.predict_proba(X)[0, 1])
    at_risk = prob < THRESHOLD
    return {
        "purchase_probability": round(prob, 4),
        "at_risk": at_risk,
        "decision": "intervene" if at_risk else "no_action",
        "threshold": THRESHOLD,
    }