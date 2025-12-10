"""
data_prep.py
Prepara o dataset original com base na descrição oficial do dataset
e na lógica inicial que você já implementou.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_TRAIN_PATH = "data/raw/train.csv"
RAW_TEST_PATH = "data/raw/test.csv"
PROCESSED_DIR = "data/processed"

TRAIN_SAMPLES = 50000
TEST_SAMPLES = 5500

os.makedirs(PROCESSED_DIR, exist_ok=True)

def load_and_clean():
    # Carregar arquivos
    df_train = pd.read_csv(RAW_TRAIN_PATH)
    df_test = pd.read_csv(RAW_TEST_PATH)

    # Renomear colunas conforme documentação do dataset
    df_train.columns = ['polarity', 'title', 'text']
    df_test.columns = ['polarity', 'title', 'text']

    print("Dados carregados:")
    print(df_train.head())

    # Remover nulos
    df_train = df_train.dropna()
    df_test = df_test.dropna()

    # Garantir tipos
    df_train["polarity"] = df_train["polarity"].astype(int)
    df_test["polarity"] = df_test["polarity"].astype(int)

    return df_train, df_test


def reduce_dataset(df_train, df_test):
    # Reduzir treino para 50k amostras
    train_reduzido, _ = train_test_split(
        df_train,
        train_size=TRAIN_SAMPLES,
        stratify=df_train["polarity"],
        random_state=42
    )

    # Reduzir teste para 5.5k amostras
    test_reduzido, _ = train_test_split(
        df_test,
        train_size=TEST_SAMPLES,
        stratify=df_test["polarity"],
        random_state=42
    )

    return train_reduzido, test_reduzido


def save_processed(train_reduzido, test_reduzido):
    train_path = os.path.join(PROCESSED_DIR, "train_reduzido.csv")
    test_path = os.path.join(PROCESSED_DIR, "test_reduzido.csv")

    train_reduzido.to_csv(train_path, index=False)
    test_reduzido.to_csv(test_path, index=False)

    print("Arquivos processados salvos em data/processed")
    print(f"Train reduzido: {train_reduzido.shape}")
    print(f"Test reduzido: {test_reduzido.shape}")


def main():
    df_train, df_test = load_and_clean()
    train_reduzido, test_reduzido = reduce_dataset(df_train, df_test)
    save_processed(train_reduzido, test_reduzido)

if __name__ == "__main__":
    main()
