"""
evaluate.py
Avaliação do modelo treinado
"""

import os
import json
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

PROCESSED_DIR = "data/processed"
MODEL_DIR = "model"


def main():
    test = pd.read_csv(os.path.join(PROCESSED_DIR, "test_reduzido.csv"))

    X_test = test["text"]
    y_test = test["polarity"]

    model = joblib.load(os.path.join(MODEL_DIR, "sentiment_pipeline.joblib"))

    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, output_dict=True)

    print("Acurácia:", acc)
    print(classification_report(y_test, preds))

    json.dump(
        {"accuracy": acc, "classification_report": report},
        open(os.path.join(MODEL_DIR, "evaluation.json"), "w"),
        indent=4
    )


if __name__ == "__main__":
    main()
