from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict, List

import pandas as pd

TRAIN_OBS_END = pd.Timestamp("2011-06-01")
TEST_OBS_END = pd.Timestamp("2011-08-01")
LABEL_HORIZON_DAYS = 90


def load_online_retail_data(input_path: Path) -> pd.DataFrame:
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if input_path.suffix.lower() == ".csv":
        df = pd.read_csv(input_path)
    else:
        # Online Retail II has two sheets; many exports call them "Year 2009-2010"/"Year 2010-2011".
        xls = pd.ExcelFile(input_path)
        frames = [xls.parse(sheet_name) for sheet_name in xls.sheet_names]
        df = pd.concat(frames, ignore_index=True)

    expected_columns = {"Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "Customer ID"}
    missing = expected_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")

    df = df.rename(columns={"Customer ID": "CustomerID", "Price": "UnitPrice"})
    df = df.dropna(subset=["CustomerID", "InvoiceDate", "StockCode", "UnitPrice", "Quantity"])
    df["CustomerID"] = df["CustomerID"].astype(int).astype(str)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])

    # Remove returns/cancellations and non-positive prices.
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    return df


def _aggregate_customer_features(observed_df: pd.DataFrame, snapshot_date: pd.Timestamp) -> pd.DataFrame:
    grouped = observed_df.groupby("CustomerID")
    feats = grouped.agg(
        last_purchase=("InvoiceDate", "max"),
        first_purchase=("InvoiceDate", "min"),
        frequency=("Invoice", "nunique"),
        monetary=("Revenue", "sum"),
        total_quantity=("Quantity", "sum"),
        unique_products=("StockCode", "nunique"),
    ).reset_index()

    feats["recency"] = (snapshot_date - feats["last_purchase"]).dt.days
    feats["customer_lifetime_days"] = (feats["last_purchase"] - feats["first_purchase"]).dt.days.clip(lower=1)
    feats["avg_order_value"] = feats["monetary"] / feats["frequency"].clip(lower=1)
    feats["avg_basket_size"] = feats["total_quantity"] / feats["frequency"].clip(lower=1)
    return feats


def build_snapshot_dataset(df: pd.DataFrame, obs_end: pd.Timestamp, horizon_days: int) -> pd.DataFrame:
    """
    Build leakage-safe churn dataset:
    - Features come from transactions strictly before obs_end
    - Label is based on whether customer purchases within [obs_end, obs_end + horizon)
    """
    observed = df[df["InvoiceDate"] < obs_end].copy()
    future_end = obs_end + pd.Timedelta(days=horizon_days)
    future = df[(df["InvoiceDate"] >= obs_end) & (df["InvoiceDate"] < future_end)].copy()

    feats = _aggregate_customer_features(observed, snapshot_date=obs_end)
    future_activity = future.groupby("CustomerID")["Invoice"].nunique().rename("orders_next_horizon")
    feats = feats.merge(future_activity, on="CustomerID", how="left")
    feats["orders_next_horizon"] = feats["orders_next_horizon"].fillna(0).astype(int)

    # Churned means no purchase in the next horizon window.
    feats["churned"] = (feats["orders_next_horizon"] == 0).astype(int)
    feats["snapshot_date"] = obs_end.date().isoformat()
    return feats


def build_sequences(df: pd.DataFrame) -> Dict[str, List[str]]:
    ordered = df.sort_values(["CustomerID", "InvoiceDate", "Invoice"])
    sequences = ordered.groupby("CustomerID")["StockCode"].apply(list).to_dict()
    return sequences


def build_time_split(df: pd.DataFrame, out_dir: Path) -> None:
    train_rfm = build_snapshot_dataset(df, obs_end=TRAIN_OBS_END, horizon_days=LABEL_HORIZON_DAYS)
    test_rfm = build_snapshot_dataset(df, obs_end=TEST_OBS_END, horizon_days=LABEL_HORIZON_DAYS)

    train_rfm.to_csv(out_dir / "rfm_train.csv", index=False)
    test_rfm.to_csv(out_dir / "rfm_test.csv", index=False)

    print(f"Train churn rate: {train_rfm['churned'].mean():.4f}")
    print(f"Test churn rate: {test_rfm['churned'].mean():.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess Online Retail II into churn features.")
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to online_retail_II.xlsx or online_retail_II.csv",
    )
    parser.add_argument("--out-dir", default=Path("data/processed"), type=Path)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = load_online_retail_data(args.input)
    # Use latest snapshot for online scoring/agent tooling.
    latest_snapshot = build_snapshot_dataset(df, obs_end=TEST_OBS_END, horizon_days=LABEL_HORIZON_DAYS)
    sequences = build_sequences(df)

    latest_snapshot.to_csv(args.out_dir / "rfm_features.csv", index=False)
    with (args.out_dir / "purchase_sequences.pkl").open("wb") as f:
        pickle.dump(sequences, f)

    build_time_split(df, args.out_dir)

    print(f"Transactions: {len(df):,}")
    print(f"Customers: {df['CustomerID'].nunique():,}")
    print(f"Saved: {args.out_dir / 'rfm_features.csv'} (snapshot={TEST_OBS_END.date()})")
    print(f"Saved: {args.out_dir / 'purchase_sequences.pkl'}")
    print(f"Saved: {args.out_dir / 'rfm_train.csv'}")
    print(f"Saved: {args.out_dir / 'rfm_test.csv'}")


if __name__ == "__main__":
    main()
