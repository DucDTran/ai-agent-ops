from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger
from sklearn.metrics import auc, roc_curve

from eval.logging_utils import configure_logger


def compute_recall_at_k(y_true: pd.Series, scores: pd.Series, ks: List[int]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    positives = int((y_true == 1).sum())
    if positives == 0:
        return {f"recall_at_{k}": 0.0 for k in ks}

    ranked = pd.DataFrame({"y": y_true.values, "score": scores.values}).sort_values("score", ascending=False)
    n = len(ranked)
    for k in ks:
        top_n = max(1, int(n * (k / 100.0)))
        captured = int((ranked.head(top_n)["y"] == 1).sum())
        out[f"recall_at_{k}"] = float(captured / positives)
    return out


def main() -> None:
    configure_logger("run_ml_eval")
    results_dir = Path("eval/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv("data/processed/rfm_test.csv")
    artifacts = joblib.load("models/churn_model.pkl")
    model = artifacts["model"]
    scaler = artifacts["scaler"]
    features = artifacts["features"]

    y_true = test_df["churned"].astype(int)
    X = scaler.transform(test_df[features])
    scores = pd.Series(model.predict_proba(X)[:, 1])

    fpr, tpr, _ = roc_curve(y_true, scores)
    roc_auc = float(auc(fpr, tpr))

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Churn Model ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_path = results_dir / "roc_curve.png"
    plt.savefig(roc_path)
    plt.close()

    recall_at_k = compute_recall_at_k(y_true, scores, ks=[5, 10, 20])
    (results_dir / "recall_at_k.json").write_text(json.dumps(recall_at_k, indent=2), encoding="utf-8")

    ml_metrics = {}
    ml_metrics_path = results_dir / "ml_metrics.json"
    if ml_metrics_path.exists():
        ml_metrics = json.loads(ml_metrics_path.read_text(encoding="utf-8"))
    ml_metrics.update({"roc_auc_curve": roc_auc, "n_eval": int(len(test_df))})
    ml_metrics_path.write_text(json.dumps(ml_metrics, indent=2), encoding="utf-8")

    logger.info(f"Saved {ml_metrics_path}")
    logger.info(f"Saved {results_dir / 'recall_at_k.json'}")
    logger.info(f"Saved {roc_path}")


if __name__ == "__main__":
    main()
