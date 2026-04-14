"""Load latest MLflow model and compute eval metrics against a holdout set."""
import mlflow, pandas as pd, json, os
from sklearn.metrics import roc_auc_score, f1_score, classification_report
import yaml

def load_thresholds(path="thresholds.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)

def evaluate():
    client = mlflow.tracking.MlflowClient()
    model_name = os.environ.get("MLFLOW_MODEL_NAME", "churn-model")
    latest = client.get_latest_versions(model_name, stages=["Staging"])[0]
    model = mlflow.sklearn.load_model(f"models:/{model_name}/Staging")

    holdout = pd.read_parquet(os.environ.get("HOLDOUT_PATH", "data/holdout.parquet"))
    X = holdout.drop("target", axis=1)
    y = holdout["target"]

    preds_prob = model.predict_proba(X)[:, 1]
    preds = model.predict(X)
    metrics = {
        "holdout_auc": roc_auc_score(y, preds_prob),
        "holdout_f1": f1_score(y, preds),
    }
    print(json.dumps(metrics, indent=2))
    print(classification_report(y, preds))

    thresholds = load_thresholds()
    passed = all(metrics[k] >= thresholds[k] for k in thresholds)
    if passed:
        client.transition_model_version_stage(model_name, latest.version, "Production")
        print("✅ Model promoted to Production")
    else:
        print("❌ Model failed quality gates — not promoted")
    return passed

if __name__ == "__main__":
    evaluate()
