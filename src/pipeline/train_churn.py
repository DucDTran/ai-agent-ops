from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

FEATURE_COLUMNS = [
    "recency",
    "frequency",
    "monetary",
    "total_quantity",
    "unique_products",
    "customer_lifetime_days",
    "avg_order_value",
    "avg_basket_size",
]


def ensure_columns(df: pd.DataFrame) -> None:
    needed = set(FEATURE_COLUMNS + ["churned"])
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def main() -> None:
    processed_dir = Path("data/processed")
    model_path = Path("models/churn_model.pkl")
    metrics_path = Path("eval/results/ml_metrics.json")

    train_path = processed_dir / "rfm_train.csv"
    test_path = processed_dir / "rfm_test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Missing train/test split. Run `python -m src.pipeline.preprocess --input ...` first."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    ensure_columns(train_df)
    ensure_columns(test_df)

    X_train = train_df[FEATURE_COLUMNS].copy()
    y_train = train_df["churned"].astype(int)
    X_test = test_df[FEATURE_COLUMNS].copy()
    y_test = test_df["churned"].astype(int)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

    model = XGBClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="auc",
        random_state=42,
    )
    model.fit(X_train_resampled, y_train_resampled)

    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    metrics = {
        "auc_roc": float(roc_auc_score(y_test, y_proba)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump({"model": model, "scaler": scaler, "features": FEATURE_COLUMNS}, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))
    print(f"Saved model: {model_path}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
