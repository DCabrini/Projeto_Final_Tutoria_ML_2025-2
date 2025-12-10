"""
train_model.py
Treinamento do modelo (TF-IDF + Logistic Regression)
"""

import os
import json
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

PROCESSED_DIR = "data/processed"
MODEL_DIR = "model"

os.makedirs(MODEL_DIR, exist_ok=True)

def load_data():
    train = pd.read_csv(os.path.join(PROCESSED_DIR, "train_reduzido.csv"))
    return train["text"], train["polarity"]


def build_model():
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=50000,
            ngram_range=(1,2),
            min_df=2
        )),
        ("clf", LogisticRegression(
            max_iter=2000,
            n_jobs=-1
        ))
    ])
    return model


def main():
    X_train, y_train = load_data()
    model = build_model()

    print("Treinando modelo...")
    model.fit(X_train, y_train)

    # salvar modelo
    model_path = os.path.join(MODEL_DIR, "sentiment_pipeline.joblib")
    joblib.dump(model, model_path)

    metadata = {
        "model": "TFIDF + LogisticRegression",
        "train_samples": len(X_train),
        "description": "Modelo treinado com amostragem estratificada reduzida"
    }

    json.dump(metadata, open(os.path.join(MODEL_DIR, "metadata.json"), "w"), indent=4)

    print("Modelo treinado e salvo em:", model_path)


if __name__ == "__main__":
    main()
