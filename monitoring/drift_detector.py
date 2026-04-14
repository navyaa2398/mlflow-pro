"""PSI + KS-test drift detection on live vs training feature distributions."""
import pandas as pd, numpy as np
from scipy import stats
import json, boto3, os
from alerting import send_drift_alert

def compute_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Population Stability Index. PSI > 0.2 = significant drift."""
    breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    expected_pct = np.histogram(expected, bins=breakpoints)[0] / len(expected) + 1e-6
    actual_pct   = np.histogram(actual,   bins=breakpoints)[0] / len(actual)   + 1e-6
    return np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))

def detect_drift(training_path: str, live_path: str, threshold_psi: float = 0.2):
    train = pd.read_parquet(training_path)
    live  = pd.read_parquet(live_path)
    num_cols = train.select_dtypes(include=[np.number]).columns.tolist()

    results = {}
    drifted = []
    for col in num_cols:
        psi = compute_psi(train[col].dropna().values, live[col].dropna().values)
        ks_stat, ks_p = stats.ks_2samp(train[col].dropna(), live[col].dropna())
        results[col] = {"psi": round(psi, 4), "ks_stat": round(ks_stat, 4), "ks_p": round(ks_p, 4)}
        if psi > threshold_psi:
            drifted.append(col)

    print(json.dumps(results, indent=2))
    if drifted:
        print(f"⚠️  Drift detected in: {drifted}")
        send_drift_alert(drifted, results)
    return drifted

if __name__ == "__main__":
    detect_drift(
        training_path=os.environ.get("TRAINING_DATA", "data/training.parquet"),
        live_path=os.environ.get("LIVE_DATA", "data/live.parquet"),
    )
