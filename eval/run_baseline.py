from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from langchain_openai import ChatOpenAI
from loguru import logger
from tqdm import tqdm

from eval.logging_utils import configure_logger


def _extract_json(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError("Judge output did not contain JSON")
    return json.loads(m.group(0))


def _load_train_transactions() -> pd.DataFrame:
    raw_path = Path("data/raw/online_retail_II.csv")
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing raw CSV: {raw_path}")
    df = pd.read_csv(raw_path)
    df = df.rename(columns={"Customer ID": "CustomerID", "Price": "UnitPrice"})
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate", "StockCode", "Quantity", "UnitPrice"])
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    return df[df["InvoiceDate"] < pd.Timestamp("2011-09-01")].copy()


def _load_customer_context(customer_id: str) -> Dict[str, Any]:
    df = pd.read_csv("data/processed/rfm_features.csv")
    row = df[df["CustomerID"].astype(str) == str(customer_id)]
    return row.iloc[0].to_dict() if not row.empty else {}


def _judge(llm: ChatOpenAI, context: Dict[str, Any], strategy: str, recs: List[Dict]) -> Dict[str, Any]:
    prompt = f"""
You are evaluating a retention strategy produced by an automated agent.

CUSTOMER CONTEXT:
{json.dumps(context, default=str)}

RETRIEVED PLAYBOOK DOCS:
(none for baseline)

AGENT STRATEGY:
{strategy}

AGENT RECOMMENDATIONS:
{json.dumps(recs)}

Score 1-5 on each axis. Return strict JSON only.
- relevance
- grounding
- policy_compliance
- reasoning_quality

{{"relevance": int, "grounding": int, "policy_compliance": int, "reasoning_quality": int, "notes": str}}
"""
    out = llm.invoke(prompt)
    text = out.content if isinstance(out.content, str) else str(out.content)
    return _extract_json(text)


def main() -> None:
    configure_logger("run_baseline")
    results_dir = Path("eval/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    train_df = _load_train_transactions()
    top_items = (
        train_df.groupby("StockCode")["Quantity"].sum().sort_values(ascending=False).head(5).index.astype(str).tolist()
    )
    logger.info(f"Top baseline items: {top_items}")

    golden = pd.read_csv("eval/golden_customers.csv")
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_FAST_MODEL", os.getenv("OPENAI_MODEL", "gpt-5.1-all")),
        temperature=0,
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.shopaikey.com/v1"),
    )

    per_customer = []
    for _, row in tqdm(golden.iterrows(), total=len(golden), desc="Baseline judge"):
        cid = str(row["customer_id"])
        recs = [{"item_code": x, "reason": "popular"} for x in top_items]
        strategy = "Send top-selling items with 10% discount."
        context = _load_customer_context(cid)
        scores = _judge(llm, context, strategy, recs)
        per_customer.append({"customer_id": cid, **scores})
        logger.info(
            f"customer={cid} baseline_scores="
            f"({scores.get('relevance')},{scores.get('grounding')},"
            f"{scores.get('policy_compliance')},{scores.get('reasoning_quality')})"
        )

    bdf = pd.DataFrame(per_customer)
    aggregate = {
        f"mean_{c}": float(bdf[c].astype(float).mean())
        for c in ["relevance", "grounding", "policy_compliance", "reasoning_quality"]
    }
    out = {"top_items": top_items, "per_customer": per_customer, "aggregate": aggregate}
    (results_dir / "baseline_judge.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    logger.info(f"Saved {results_dir / 'baseline_judge.json'}")


if __name__ == "__main__":
    main()
