from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI(title="Delhi PM10 Prediction API")

# Load model once at startup
model = joblib.load("pm10_xgb_model.pkl")

@app.get("/")
def home():
    return {"status": "PM10 AI is running"}

@app.post("/predict")
def predict(
    pm10_lag1: float,
    pm10_lag2: float,
    pm10_lag3: float,
    pm10_lag6: float,
    hour: int,
    day_of_week: int,
    pm2_5: float
):
    features = np.array([[
        pm10_lag1,
        pm10_lag2,
        pm10_lag3,
        pm10_lag6,
        hour,
        day_of_week,
        pm2_5
    ]])

    pred = model.predict(features)[0]

    return {
        "predicted_pm10": round(float(pred), 2)
    }