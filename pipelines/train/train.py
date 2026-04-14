"""SageMaker training job entry point."""
import argparse, os, json, mlflow, pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score
import joblib

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--data-dir", type=str, default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    return parser.parse_args()

def main():
    args = parse_args()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))

    df = pd.read_parquet(f"{args.data_dir}/features.parquet")
    X = df.drop("target", axis=1)
    y = df["target"]
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y)

    with mlflow.start_run():
        mlflow.log_params(vars(args))
        model = GradientBoostingClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.learning_rate,
        )
        model.fit(X_train, y_train)

        preds_prob = model.predict_proba(X_val)[:, 1]
        preds = model.predict(X_val)
        auc = roc_auc_score(y_val, preds_prob)
        f1 = f1_score(y_val, preds)

        mlflow.log_metrics({"val_auc": auc, "val_f1": f1})
        mlflow.sklearn.log_model(model, "model")

        print(f"val_auc={auc:.4f}  val_f1={f1:.4f}")
        os.makedirs(args.model_dir, exist_ok=True)
        joblib.dump(model, f"{args.model_dir}/model.joblib")

        with open(f"{args.model_dir}/metrics.json", "w") as f:
            json.dump({"val_auc": auc, "val_f1": f1}, f)

if __name__ == "__main__":
    main()
