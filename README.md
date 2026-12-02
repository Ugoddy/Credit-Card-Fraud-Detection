# 🛡️ Credit Card Fraud Detection: Notebook to Deployment

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![AWS](https://img.shields.io/badge/AWS%20EC2-FF9900?logo=amazonaws&logoColor=white)
![Databricks](https://img.shields.io/badge/Databricks-FF3621?logo=databricks&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)

An end-to-end machine-learning system that flags fraudulent card transactions in real time. It covers the whole path:
**EDA notebook → feature engineering → model selection → FastAPI scoring service → interactive Streamlit dashboard → Docker → GitHub Actions CI/CD → AWS EC2 → Databricks (PySpark, MLflow, Unity Catalog)**.

**🔴 Live demo:** [dashboard](http://13.49.158.80:8501) · [API docs](http://13.49.158.80:8000/docs) (AWS EC2)

![Dashboard overview](docs/images/overview.png)

---

## Business problem

Card fraud is rare (about 0.5% of transactions) but expensive. Every missed fraud costs the full purchase amount, and every false alarm costs an analyst review and an annoyed customer. A model that labels everything "legit" is 99.5% accurate and completely useless. This project therefore optimises **PR-AUC**, **recall/precision at a business-chosen threshold**, and **the share of fraud dollars caught**.

## Results (real Kaggle data, hold-out test period: the most recent 20% of the timeline)

Trained on the **Kaggle dataset: 1.85 million transactions** (2019–2020, 0.52% fraud) and tested on the last ~5 months, which the model never saw:

| Metric | Value |
|---|---|
| Model | Histogram Gradient Boosting (sklearn) |
| PR-AUC | **0.978** (random baseline = 0.005) |
| ROC-AUC | 0.9995 |
| Recall / Precision @ threshold 0.82 | **91.4% / 96.8%** |
| Fraud dollars caught | **95.6%** ($702k of $734k) |
| False alarms | 41 out of 369,130 legitimate transactions |
| Alerts raised | 0.34% of transactions |

| Model (validation) | PR-AUC | F1 |
|---|---|---|
| Logistic Regression | 0.361 | 0.513 |
| Random Forest | 0.962 | 0.923 |
| **Hist Gradient Boosting** | **0.980** | **0.948** |

The strongest signals were the amount, the merchant category, 24-hour spend velocity and the time of day (fraud jumps 25× after 10pm).

> The same pipeline on Databricks (PySpark features, MLflow, Unity Catalog) gives matching results. The live demo and CI use a small bundled sample, so the repo stays light.

## Architecture

```mermaid
flowchart LR
    A[Kaggle CSV / synthetic data] --> B[Notebook: EDA + modelling]
    B --> C[fraud_detection package<br/>features · train · predict]
    C --> D[(fraud_pipeline.joblib<br/>fraud_config.json)]
    D --> E[FastAPI :8000<br/>/predict · /predict/batch]
    E --> F[Streamlit dashboard :8501]
    E & F --> G[Docker Compose]
    G --> H[GitHub Actions CI<br/>tests + image smoke test]
    G --> I[AWS EC2]
    A --> J[Databricks: Bronze → Silver → Gold<br/>PySpark features]
    J --> K[MLflow runs → UC model @champion]
    K --> L[Spark batch scoring → SQL dashboard]
```

## Dataset

The schema follows the Kaggle **[Credit Card Transactions Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection)** dataset: 1.85M simulated US transactions from 2019–2020, with interpretable columns (amount, merchant category, location, date of birth, timestamp).

- **Real data (used for the results above):** put `fraudTrain.csv` and `fraudTest.csv` in `data/` (they are git-ignored, ~500 MB), then run the two commands below.
- **Out of the box:** if no data is present, `fraud_detection/data.py` generates a realistic synthetic year with the same columns (≈395k transactions, 0.61% fraud). It models fraud bursts on compromised cards, late-night online spending, "card-testing" micro-charges, and older cardholders being targeted more often. CI and the Docker image therefore need no downloads.
- **Commands:**
  ```bash
  python scripts/prepare_kaggle_data.py
  python -m fraud_detection.train
  ```

## Feature engineering

| Feature | Why |
|---|---|
| `log_amt`, `hour`, `day_of_week`, `is_night` | fraud is high-value and happens late at night |
| `age` (from dob), `distance_km` (haversine, home → merchant), `log_city_pop` | cardholder and location context |
| `secs_since_last_txn`, `txn_count_24h`, `amt_sum_24h` | **velocity**: stolen cards are used in rapid bursts |
| `amt_ratio_to_card_mean` | is this amount unusual *for this card*? |

Velocity features only use a card's **earlier** transactions, so there is no leakage. Row-level features live in a scikit-learn transformer inside the saved `Pipeline`, so training and serving run identical code. The split is **by time** (train → validation → test), never random.

## The dashboard (Streamlit)

| Page | What it shows |
|---|---|
| **Overview** | KPI cards with sparklines, daily fraud vs. what was caught, losses by category, US fraud map, highest-risk transactions; filter by date, category and state |
| **Fraud patterns** | weekday × hour heatmap, amount distributions, age bands, velocity buckets, map of fraud locations |
| **Model performance** | **threshold slider + review-cost input** that update recall, precision, the confusion matrix, the PR curve and a **business cost curve** live; model comparison; feature importance |
| **Score a transaction** | form with presets, a risk gauge, the recommended action (approve / OTP / block), and a **"why this score?"** what-if explanation |
| **Batch scoring** | upload a CSV, score it through the API, see the risk mix and flagged list, download the results |

| Model performance | Score a transaction |
|---|---|
| ![](docs/images/performance.png) | ![](docs/images/score.png) |

## Project structure

```
├── notebooks/01_fraud_detection.ipynb   # the full analysis story, with outputs
├── fraud_detection/                     # reusable package
│   ├── config.py                        #   paths, schema, constants
│   ├── data.py                          #   load / generate / time-split
│   ├── features.py                      #   velocity features + sklearn transformer
│   ├── spark_features.py                #   the same velocity features in PySpark
│   ├── train.py                         #   compare models, tune threshold, save
│   └── predict.py                       #   FraudModel scoring service
├── api/main.py                          # FastAPI: /health /model-info /predict /predict/batch
├── app/                                 # Streamlit dashboard (5 pages)
├── models/                              # fraud_pipeline.joblib + fraud_config.json
├── reports/                             # scored test set, model comparison, importance
├── tests/                               # 13 tests: features, model, API, Spark parity
├── Dockerfile · docker-compose.yml
├── .github/workflows/                   # ci.yml (tests + Docker), deploy-ec2.yml (manual)
├── aws/                                 # EC2 user-data, S3 model sync
├── databricks/notebooks/                # ingest → features → train (MLflow) → batch score
├── databricks.yml                       # Databricks Asset Bundle job
└── docs/                                # AWS + Databricks step-by-step guides
```

## Run it

**Locally**
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt && pip install -e .
python -m fraud_detection.train          # generates data if missing, trains, saves the model (~1 min)
uvicorn api.main:app --reload            # API      -> http://localhost:8000/docs
API_URL=http://localhost:8000 streamlit run app/streamlit_app.py   # dashboard -> http://localhost:8501
pytest                                   # tests
```

**With Docker**
```bash
docker compose up --build
```

**Call the API**
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "trans_date_trans_time": "2020-06-21T01:14:00", "category": "shopping_net", "amt": 950,
  "gender": "F", "dob": "1952-03-14", "lat": 40.71, "long": -74.01, "city_pop": 8336000,
  "merch_lat": 40.2, "merch_long": -74.8,
  "secs_since_last_txn": 600, "txn_count_24h": 4, "amt_sum_24h": 2100, "amt_ratio_to_card_mean": 9.5}'
# {"fraud_score":0.9239,"is_fraud_pred":1,"risk_level":"HIGH","threshold":0.8223}
```

**Deploy**
- AWS EC2: [docs/aws_deployment.md](docs/aws_deployment.md)
- Databricks: [docs/databricks.md](docs/databricks.md)

## What I'd do next in production

- Serve velocity features from a real-time feature store (Redis or Databricks Feature Serving) instead of passing them in the request
- Monitor drift and track precision/recall on chargeback labels as they arrive, then retrain monthly through the Databricks job
- Calibrate probabilities and set the threshold from actual review costs agreed with the fraud-ops team
- Add SHAP explanations for analysts and an audit log of every decision
