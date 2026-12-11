"""Phase 4: train the Random Forest on CICIDS2017 and report how well it does.

Run from the repo root:
    python -m ml_ids.train                    # all 8 CSVs
    python -m ml_ids.train --sample 0.3       # faster: use 30% of the rows

Steps:
  1. Load only the feature columns + Label from every CSV in --data.
  2. Clean: strip column-name spaces, drop inf/NaN, negative values, duplicates.
  3. Label: 0 = BENIGN, 1 = any attack. Features: MODEL_FEATURES (no flag counts).
  4. 80/20 stratified train/test split.
  5. Fit a Random Forest.
  6. Print precision/recall, confusion matrix, recall per attack type,
     and feature importances. Also saved to logs/train_report.txt.
  7. Save the model to models/model.joblib.
"""

from __future__ import annotations

import argparse
import glob
import io
import os
import time
from contextlib import redirect_stdout

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from ml_ids.features import FEATURES, MODEL_FEATURES

LABEL = "Label"


def load(data_dir: str) -> pd.DataFrame:
    """Read every CSV, keeping only FEATURES + Label (saves a lot of memory)."""
    paths = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not paths:
        raise SystemExit(f"No CSV files found in {data_dir}")
    wanted = set(FEATURES) | {LABEL}
    frames = []
    for path in paths:
        # Column names in CICIDS2017 have leading spaces (" Flow Duration").
        header = pd.read_csv(path, nrows=0, encoding_errors="replace").columns
        usecols = [c for c in header if c.strip() in wanted]
        df = pd.read_csv(path, usecols=usecols, encoding_errors="replace", low_memory=False)
        df.columns = df.columns.str.strip()
        missing = wanted - set(df.columns)
        if missing:
            raise SystemExit(f"{os.path.basename(path)} is missing columns: {sorted(missing)}")
        print(f"  {os.path.basename(path):<60} {len(df):>9,} rows")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df[(df[FEATURES] >= 0).all(axis=1)]   # negative durations/rates are known dataset bugs
    df = df.drop_duplicates()
    df[LABEL] = df[LABEL].str.strip().str.replace("�", "-")  # fix garbled "Web Attack ? XSS"
    print(f"Cleaning: {before:,} -> {len(df):,} rows "
          f"({before - len(df):,} removed: inf/NaN, negative, duplicate)")
    return df


def report(y_test, y_pred, attack_types, model, features) -> None:
    print("\n=== Test set results (20% held out) ===")
    print(classification_report(y_test, y_pred, target_names=["benign", "attack"], digits=4))

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    print("Confusion matrix:")
    print(f"{'':>16}{'pred benign':>14}{'pred attack':>14}")
    print(f"{'actual benign':>16}{tn:>14,}{fp:>14,}   <- {fp:,} false alarms")
    print(f"{'actual attack':>16}{fn:>14,}{tp:>14,}   <- {fn:,} missed attacks")
    print(f"False positive rate: {fp / (fp + tn):.4%}")

    print("\nRecall by attack type (share of each attack caught):")
    caught = pd.DataFrame({"type": attack_types, "caught": y_pred}).query("type != 'BENIGN'")
    per_type = caught.groupby("type")["caught"].agg(["mean", "size"])
    for name, row in per_type.sort_values("size", ascending=False).iterrows():
        print(f"  {name:<32} {row['mean']:>8.2%}   ({int(row['size']):,} flows)")

    print("\nFeature importances (what the model relied on):")
    for name, imp in sorted(zip(features, model.feature_importances_), key=lambda x: -x[1]):
        print(f"  {name:<30} {imp:.4f}  {'#' * int(imp * 100)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Random Forest on CICIDS2017")
    parser.add_argument("--data", default="data/MachineLearningCVE", help="folder with the CSVs")
    parser.add_argument("--sample", type=float, default=1.0, help="fraction of rows to use (0-1]")
    parser.add_argument("--trees", type=int, default=100, help="number of trees")
    parser.add_argument("--out", default="models/model.joblib")
    parser.add_argument("--balanced", action="store_true",
                        help="weight classes by rarity so rare attacks (e.g. PortScan) count more")
    parser.add_argument("--keep-flags", action="store_true",
                        help="also train on the TCP flag counts (broken in CICIDS2017; for comparison)")
    args = parser.parse_args()
    features = FEATURES if args.keep_flags else MODEL_FEATURES

    print("Loading CSVs:")
    df = clean(load(args.data))
    if args.sample < 1.0:
        df = df.sample(frac=args.sample, random_state=42)
        print(f"Sampled {args.sample:.0%}: {len(df):,} rows")

    X = df[features]
    print(f"Training on {len(features)} features{' (flags included)' if args.keep_flags else ' (flag counts excluded)'}")
    y = (df[LABEL] != "BENIGN").astype(int)
    print(f"Benign: {(y == 0).sum():,}   Attack: {(y == 1).sum():,}")

    X_train, X_test, y_train, y_test, _, types_test = train_test_split(
        X, y, df[LABEL], test_size=0.2, stratify=y, random_state=42)

    print(f"\nTraining {args.trees} trees on {len(X_train):,} flows...")
    start = time.time()
    model = RandomForestClassifier(n_estimators=args.trees, n_jobs=-1, random_state=42,
                                   class_weight="balanced_subsample" if args.balanced else None)
    if args.balanced:
        print("Class weights: balanced (attacks weighted up to match benign)")
    model.fit(X_train, y_train)
    print(f"Trained in {time.time() - start:.1f} s")

    y_pred = model.predict(X_test)
    buf = io.StringIO()
    with redirect_stdout(buf):
        report(y_test, y_pred, types_test.values, model, features)
    print(buf.getvalue())

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    joblib.dump({"model": model, "features": features}, args.out)
    os.makedirs("logs", exist_ok=True)
    with open("logs/train_report.txt", "w", encoding="utf-8") as f:
        f.write(buf.getvalue())
    print(f"Saved model to {args.out} and report to logs/train_report.txt")


if __name__ == "__main__":
    main()
