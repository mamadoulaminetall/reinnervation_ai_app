from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI(title="API Réinnervation Cardiaque")

model = joblib.load("model.pkl")

@app.get("/")
def home():
    return {"message": "API active"}

@app.post("/predict")
def predict(data: dict):

    df = pd.DataFrame([data])

    proba = model.predict_proba(df)[0][1]
    pred = model.predict(df)[0]

    return {
        "prediction": int(pred),
        "probability": float(proba)
    }