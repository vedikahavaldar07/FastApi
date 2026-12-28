# main.py
from fastapi import FastAPI
"""Day 3 API. Run train.py before starting Uvicorn."""
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok"}
log = logging.getLogger(__name__)
MODEL_PATH = Path(__file__).with_name("telco-churn.joblib")
Contract = Literal["Month-to-month", "One year", "Two year"]


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    tenure: int = Field(ge=0)
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(ge=0)
    Contract: Contract


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[Features] = Field(min_length=1, max_length=100)


class Prediction(BaseModel):
    prediction: Literal["No", "Yes"]
    churn_probability: float = Field(ge=0, le=1)


class BatchPrediction(BaseModel):
    predictions: list[Prediction]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("FRONTEND_ORIGIN", "http://localhost:8080")],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)


def infer(items: list[Features]) -> list[Prediction]:
    try:
        frame = pd.DataFrame([item.model_dump() for item in items])
        frame["TotalCharges"] = frame["TotalCharges"].astype(float)
        model = app.state.model
        yes_column = list(model.classes_).index(1)
        probabilities = model.predict_proba(frame)[:, yes_column]
        return [
            Prediction(prediction="Yes" if score > 0.5 else "No",
                       churn_probability=float(score))
            for score in probabilities
        ]
    except Exception:
        log.exception("Churn inference failed")
        raise HTTPException(500, "Prediction unavailable")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: Features) -> Prediction:
    return infer([features])[0]


@app.post("/batch_predict")
def batch_predict(batch: Batch) -> BatchPrediction:
    return BatchPrediction(predictions=infer(batch.items))