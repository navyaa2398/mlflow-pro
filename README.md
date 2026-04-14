# MLFlow Pro ⚙️

> **End-to-end MLOps pipeline** — Model training, versioning, drift detection, and auto-retraining on AWS SageMaker + Airflow + MLflow.

![CI](https://github.com/your-username/mlflow-pro/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11-blue)
![MLflow](https://img.shields.io/badge/mlflow-2.12-orange)
![License](https://img.shields.io/badge/license-MIT-green)

## What It Does
Full ML lifecycle automation: train → evaluate → promote → deploy → monitor → auto-retrain on drift.

## Stack
| Layer | Tech |
|---|---|
| Model Training | Scikit-learn + SageMaker |
| Experiment Tracking | MLflow 2.12 |
| Pipeline Orchestration | Apache Airflow 2.9 |
| Drift Detection | PSI + KS-test |
| Alerting | AWS SNS |
| Infra | Terraform + Docker |
| CI | GitHub Actions |

## Project Structure
```
mlflow-pro/
├── pipelines/
│   ├── train/          # train.py, preprocess.py, Dockerfile
│   ├── evaluate/       # evaluate.py, thresholds.yaml
│   └── deploy/         # deploy.py (SageMaker), rollback.py
├── monitoring/
│   ├── drift_detector.py   # PSI + KS drift detection
│   └── alerting.py         # SNS alerts
├── dags/
│   ├── training_dag.py     # Weekly training pipeline
│   └── retraining_dag.py   # Drift-triggered retraining
├── infra/terraform/
├── tests/
├── docker-compose.yml      # MLflow + Airflow local stack
└── .github/workflows/ci.yml
```

## Quickstart
```bash
git clone https://github.com/your-username/mlflow-pro && cd mlflow-pro
pip install -r requirements.txt
cp .env.example .env

# Start MLflow + Airflow
docker compose up -d

# Run training pipeline manually
python pipelines/train/preprocess.py --input data/raw.csv --output data/processed
python pipelines/train/train.py

# Run drift detection
python monitoring/drift_detector.py
```

## Tests
```bash
pytest tests/ -v
```

## Key Engineering Decisions
- **PSI thresholds**: PSI > 0.2 triggers retraining — industry standard for credit/churn models
- **MLflow model registry stages**: Staging → evaluated against holdout → Production if AUC > 0.80
- **Airflow DAG dependencies**: Training dag is reusable; retraining dag just triggers it via TriggerDagRunOperator
- **Batch drift checks**: Run on cron, not per-request, to avoid latency impact on prediction serving

## License
MIT
