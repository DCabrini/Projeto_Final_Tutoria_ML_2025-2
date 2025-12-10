"""
serve_model.py
Serviço de inferência usando FastAPI
"""

from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import os

MODEL_PATH = "model/sentiment_pipeline.joblib"

app = FastAPI(title="Sentiment Analysis API")

class InputText(BaseModel):
    text: str

model = joblib.load(MODEL_PATH)


@app.get("/")
def root():
    return {"status": "API funcionando", "modelo": "sentiment_pipeline"}


@app.post("/predict")
def predict(input_data: InputText):
    text = input_data.text
    pred = model.predict([text])[0]
    proba = model.predict_proba([text])[0]

    label = "positivo" if pred == 2 else "negativo"

    return {
        "texto": text,
        "sentimento_predito": label,
        "probabilidade": {
            "negativo": float(proba[0]),
            "positivo": float(proba[1])
        }
    }
