# Projeto Final — MLOps Nível 0: Análise de Sentimentos em Avaliações da Amazon

Este repositório contém a implementação de uma **pipeline completa de MLOps Nível 0** para o Projeto Final do curso de tutoria de Machine Learning Engineering.

O foco é demonstrar uma abordagem manual e reprodutível para o ciclo de vida de um modelo de Machine Learning, desde o pré-processamento de dados até o serviço de predição via API.

## Objetivo do Projeto

O objetivo principal é treinar e servir um modelo de classificação de sentimento (positivo vs negativo) utilizando o **Amazon Reviews Polarity Dataset**.

A entrega enfatiza os seguintes pontos:
*   **Pipeline Manual (Nível 0):** Execução sequencial e manual dos scripts.
*   **Reprodutibilidade:** Scripts organizados e bem definidos para cada etapa.
*   **Ciclo Completo:** Tratamento de dados, treinamento, avaliação e exportação do modelo.
*   **Serviço:** API de predição implementada com **FastAPI**.
*   **Organização:** Estrutura de repositório profissional.

---

## Sobre o Dataset (Amazon Reviews Polarity)

O conjunto de dados é extraído do Stanford SNAP e contém avaliações da Amazon rotuladas para polaridade:

| Rótulo | Sentimento | Notas Originais |
| :---: | :--- | :--- |
| **1** | Negativo | Notas 1 e 2 |
| **2** | Positivo | Notas 4 e 5 |

Cada registro contém os campos: `polarity` (rótulo), `title` (título da review) e `text` (texto completo da review).

### Amostragem

Devido ao tamanho original do dataset (3.6 milhões de amostras para treino e 400 mil para teste), foi realizada uma **amostragem estratificada** para viabilizar o processamento:
*   **Treinamento:** 50.000 amostras
*   **Teste:** 5.500 amostras

---

## Estrutura do Repositório

```
projeto_final_tutoria_ml/
│
├── data/
│   ├── raw/               # (IGNORADO) Dados originais (train.csv e test.csv)
│   └── processed/         # (IGNORADO) Dados limpos e reduzidos
│
├── model/                 # (IGNORADO) Artefatos gerados pela pipeline
│   ├── sentiment_pipeline.joblib # Modelo treinado
│   ├── metadata.json             # Metadados do treinamento
│   └── evaluation.json           # Métricas de avaliação
│
├── src/
│   ├── data_prep.py       # Preprocessamento e redução da base
│   ├── train_model.py     # Treino do modelo
│   ├── evaluate.py        # Avaliação do modelo
│   └── serve_model.py     # API FastAPI para predições
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Guia de Execução da Pipeline (MLOps Nível 0)

Siga os passos abaixo para configurar o ambiente e executar a pipeline completa.

### 1. Configuração do Ambiente

Crie e ative um ambiente virtual (`.venv`):

**Linux / Mac:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```bash
python -m venv .venv
.venv\Scripts\activate
```

### 2. Instalar Dependências

Instale todas as bibliotecas necessárias listadas no `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 3. Inserção dos Dados (Não Versionados)

Os arquivos originais do dataset (`train.csv` e `test.csv`) **não** estão versionados no Git. Você deve:


1. Baixar a base de dados via: https://www.kaggle.com/datasets/kritanjalijain/amazon-reviews/data 
2.  Criar a pasta `data/raw/`.
3.  Colocar os arquivos originais (`train.csv` e `test.csv`) dentro de `data/raw/`.

### 4. Preparação dos Dados

O script `data_prep.py` é responsável por: carregar os CSVs, remover valores nulos, manter colunas necessárias e realizar a amostragem estratificada (50k/5.5k).

Execute:
```bash
python src/data_prep.py
```
Os arquivos reduzidos serão salvos em `data/processed/`.

### 5. Treinamento do Modelo

O modelo utilizado é uma combinação de **TF-IDF** (unigrams + bigrams) e **Regressão Logística** (máx. 2000 iterações).

Execute:
```bash
python src/train_model.py
```
Isso gerará os artefatos do modelo em `model/`: `sentiment_pipeline.joblib` e `metadata.json`.

### 6. Avaliação do Modelo

O script `evaluate.py` carrega o modelo treinado, avalia seu desempenho no conjunto de teste reduzido e salva as métricas.

Execute:
```bash
python src/evaluate.py
```
As métricas serão salvas em `model/evaluation.json`.

### 7. Serviço de Predição (FastAPI)

Para servir o modelo e disponibilizar a API de predição, utilize o `uvicorn`:

```bash
uvicorn src.serve_model:app --reload
```
A API estará acessível localmente, pronta para receber requisições de inferência.

---

## 🚫 Arquivos Ignorados

O arquivo `.gitignore` deve incluir os seguintes itens para evitar o versionamento de arquivos grandes ou gerados automaticamente:

*   `.venv/` (ambiente virtual)
*   `__pycache__/` e `*.pyc` (cache do Python)
*   `data/raw/` e `data/processed/` (datasets)
*   `model/` (artefatos do modelo)
*   Arquivos de IDE/Notebooks (`.ipynb_checkpoints/`, `.vscode/`, `*.DS_Store`)
