# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
import joblib
import numpy as np

# --- Input schema (Pydantic validates this automatically) ---
class HouseFeatures(BaseModel):
    med_income: float = Field(..., gt=0, description="Median income in block")
    house_age: float = Field(..., ge=0)
    avg_rooms: float = Field(..., gt=0)
    avg_bedrooms: float = Field(..., gt=0)
    population: float = Field(..., gt=0)
    avg_occupancy: float = Field(..., gt=0)
    latitude: float
    longitude: float

# --- Load model ONCE at startup (not per request!) ---
model = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    model["predictor"] = joblib.load("model.pkl")
    print("Model loaded!")
    yield
    model.clear()

app = FastAPI(title="House Price Predictor", lifespan=lifespan)

# --- Health check endpoint (employers love this) ---
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "predictor" in model}

# --- Prediction endpoint ---
@app.post("/predict")
def predict(features: HouseFeatures):
    try:
        input_array = np.array([[
            features.med_income, features.house_age, features.avg_rooms,
            features.avg_bedrooms, features.population, features.avg_occupancy,
            features.latitude, features.longitude
        ]])
        prediction = model["predictor"].predict(input_array)
        return {
            "predicted_price": round(float(prediction[0]) * 100000, 2),
            "unit": "USD"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))