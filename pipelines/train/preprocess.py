"""Feature engineering and train/val split."""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import argparse, os

def preprocess(input_path: str, output_path: str):
    df = pd.read_csv(input_path)
    # Drop high-cardinality ID cols
    df = df.drop(columns=[c for c in df.columns if "id" in c.lower()], errors="ignore")
    # Impute + scale numerics
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_cols = [c for c in num_cols if c != "target"]
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    df[num_cols] = imputer.fit_transform(df[num_cols])
    df[num_cols] = scaler.fit_transform(df[num_cols])
    os.makedirs(output_path, exist_ok=True)
    df.to_parquet(f"{output_path}/features.parquet", index=False)
    print(f"Preprocessed {len(df)} rows → {output_path}/features.parquet")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    preprocess(args.input, args.output)
