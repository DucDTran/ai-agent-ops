from __future__ import annotations

import pickle
from pathlib import Path

import joblib
import pandas as pd

CUSTOMERS_PER_BAND = 5


def risk_band(score: float) -> str:
    if score > 0.7:
        return "high"
    if score >= 0.4:
        return "medium"
    return "low"


def sample_band(df: pd.DataFrame, band: str, n: int, random_state: int) -> pd.DataFrame:
    band_df = df[df["risk_band"] == band].copy()
    if len(band_df) < n:
        raise ValueError(f"Not enough customers in {band} band: have {len(band_df)}, need {n}")
    return band_df.sample(n=n, random_state=random_state)


def has_enough_per_band(df: pd.DataFrame, target_per_band: int = 10) -> bool:
    counts = df["risk_band"].value_counts().to_dict()
    return all(counts.get(b, 0) >= target_per_band for b in ["high", "medium", "low"])


def apply_quantile_bands(df: pd.DataFrame) -> pd.DataFrame:
    ranked = df.copy()
    # Equal-sized buckets if threshold bands are too sparse.
    ranked["risk_band"] = pd.qcut(
        ranked["predicted_score"],
        q=3,
        labels=["low", "medium", "high"],
        duplicates="drop",
    )
    ranked["risk_band"] = ranked["risk_band"].astype(str)
    return ranked


def main() -> None:
    test_path = Path("data/processed/rfm_test.csv")
    seq_path = Path("data/processed/purchase_sequences.pkl")
    model_path = Path("models/churn_model.pkl")
    out_path = Path("eval/golden_customers.csv")

    if not test_path.exists() or not seq_path.exists() or not model_path.exists():
        raise FileNotFoundError(
            "Missing prerequisites. Run preprocess and churn training before building golden set."
        )

    df = pd.read_csv(test_path)
    with seq_path.open("rb") as f:
        sequences = pickle.load(f)
    artifacts = joblib.load(model_path)
    model = artifacts["model"]
    scaler = artifacts["scaler"]
    features = artifacts["features"]

    X = scaler.transform(df[features])
    scores = model.predict_proba(X)[:, 1]

    scored = df.copy()
    scored["predicted_score"] = scores
    scored["risk_band"] = scored["predicted_score"].map(risk_band)
    scored["customer_id"] = scored["CustomerID"].astype(str)

    scored["history_len"] = scored["customer_id"].map(lambda c: len(sequences.get(c, [])))
    scored = scored[scored["history_len"] >= 5].copy()
    if scored.empty:
        raise ValueError("No eligible customers with at least 5 historical items.")

    if not has_enough_per_band(scored, target_per_band=CUSTOMERS_PER_BAND):
        scored = apply_quantile_bands(scored)
        if not has_enough_per_band(scored, target_per_band=CUSTOMERS_PER_BAND):
            counts = scored["risk_band"].value_counts().to_dict()
            raise ValueError(
                f"Not enough customers for {CUSTOMERS_PER_BAND}-per-band golden set after quantile fallback. "
                f"Counts: {counts}"
            )

    sampled = pd.concat(
        [
            sample_band(scored, "high", CUSTOMERS_PER_BAND, 7),
            sample_band(scored, "medium", CUSTOMERS_PER_BAND, 11),
            sample_band(scored, "low", CUSTOMERS_PER_BAND, 19),
        ],
        ignore_index=True,
    )

    out = sampled[["customer_id", "churned", "predicted_score", "risk_band"]].rename(
        columns={"churned": "true_churn_label"}
    )
    out = out.sort_values(["risk_band", "predicted_score"], ascending=[True, False]).reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Saved {len(out)} rows to {out_path}")


if __name__ == "__main__":
    main()
