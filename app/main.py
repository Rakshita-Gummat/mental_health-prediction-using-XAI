from fastapi import FastAPI
from pydantic import BaseModel
from evaluate import evaluate
import joblib
import pandas as pd
import os

# Project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

model = joblib.load(os.path.join(MODEL_DIR, "xgboost.pkl"))
encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.pkl"))

app = FastAPI(title="Mental Health Risk Prediction API")


# -------- Request Schema --------

class PredictionInput(BaseModel):

    Age: int
    Gender: str
    family_history: str
    work_interfere: str
    no_employees: str
    benefits: str
    care_options: str
    leave: str
    supervisor: str
    phys_health_interview: str


# -------- Encoding Function --------

def encode_input(df):

    for col in df.columns:
        if col in encoders:
            df[col] = encoders[col].transform(df[col])

    return df


# -------- Routes --------

@app.get("/")
def home():
    return {"message": "Mental Health Risk Prediction API"}


@app.post("/predict")
def predict(data: PredictionInput):

    input_dict = data.dict()

    df = pd.DataFrame([input_dict])

    df = encode_input(df)

    prediction = model.predict(df)[0]

    probability = model.predict_proba(df)[0][1]

    return {
        "prediction": int(prediction),
        "risk_probability": float(probability)
       
    }
@app.get("/model-metrics")
def metrics():

    accuracy, roc = evaluate()

    return {
        "accuracy": float(accuracy),
        "roc_auc": float(roc)
    }