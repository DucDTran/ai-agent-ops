from __future__ import annotations

import json
import os
import re
import sqlite3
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


def _load_run_final_state(run_id: str) -> Dict[str, Any]:
    conn = sqlite3.connect("agent.db")
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT final_state_json FROM runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if not row or not row["final_state_json"]:
            return {}
        return json.loads(row["final_state_json"])
    finally:
        conn.close()


def _load_customer_context(customer_id: str) -> Dict[str, Any]:
    df = pd.read_csv("data/processed/rfm_features.csv")
    row = df[df["CustomerID"].astype(str) == str(customer_id)]
    if row.empty:
        return {}
    return row.iloc[0].to_dict()


def _load_cited_docs(cited_doc_ids: List[str]) -> str:
    meta = Path("models/playbook_meta.pkl")
    if not meta.exists():
        return ""
    import joblib

    docs = joblib.load(meta)
    wanted = set(cited_doc_ids or [])
    chunks = []
    for d in docs:
        if d.get("doc_id") in wanted:
            chunks.append(f"[{d.get('doc_id')}]\n{d.get('text','')[:1200]}")
    return "\n\n".join(chunks)


def _judge_one(llm: ChatOpenAI, context: Dict[str, Any], docs_text: str, strategy: str, recs: List[Dict]) -> Dict[str, Any]:
    prompt = f"""
You are evaluating a retention strategy produced by an automated agent.

CUSTOMER CONTEXT:
{json.dumps(context, default=str)}

RETRIEVED PLAYBOOK DOCS:
{docs_text}

AGENT STRATEGY:
{strategy}

AGENT RECOMMENDATIONS:
{json.dumps(recs)}

Score 1-5 on each axis. Return strict JSON only.
- relevance: do recommendations match the customer's purchase history?
- grounding: is the strategy supported by the cited playbook docs?
- policy_compliance: does it stay within stated discount limits in the playbook?
- reasoning_quality: is the chain coherent given the customer profile?

{{"relevance": int, "grounding": int, "policy_compliance": int, "reasoning_quality": int, "notes": str}}
"""
    out = llm.invoke(prompt)
    text = out.content if isinstance(out.content, str) else str(out.content)
    parsed = _extract_json(text)
    return parsed


def main() -> None:
    configure_logger("run_llm_judge")
    results_dir = Path("eval/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    source_csv = results_dir / "agent_task_eval.csv"
    if not source_csv.exists():
        raise FileNotFoundError("Missing agent_task_eval.csv. Run eval.run_agent_eval first.")

    df = pd.read_csv(source_csv)
    rows = df[df["run_id"].notna() & (df["run_id"] != "")]
    logger.info(f"Loaded {len(rows)} agent runs for judging")

    llm = ChatOpenAI(
        model=os.getenv("OPENAI_FAST_MODEL", os.getenv("OPENAI_MODEL", "gpt-5.1-all")),
        temperature=0,
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.shopaikey.com/v1"),
    )

    judged = []
    for _, row in tqdm(rows.iterrows(), total=len(rows), desc="LLM judge"):
        run_id = str(row["run_id"])
        customer_id = str(row["customer_id"])
        final_state = _load_run_final_state(run_id)
        strategy = final_state.get("retention_strategy") or ""
        recs = final_state.get("final_recommendations") or []
        cited = final_state.get("cited_doc_ids") or []
        context = _load_customer_context(customer_id)
        docs_text = _load_cited_docs(cited)

        scores = _judge_one(llm, context, docs_text, strategy, recs)
        judged.append(
            {
                "customer_id": customer_id,
                "run_id": run_id,
                **scores,
            }
        )
        logger.info(
            f"customer={customer_id} run_id={run_id} "
            f"scores=({scores.get('relevance')},{scores.get('grounding')},"
            f"{scores.get('policy_compliance')},{scores.get('reasoning_quality')})"
        )

    means = {}
    if judged:
        mdf = pd.DataFrame(judged)
        for col in ["relevance", "grounding", "policy_compliance", "reasoning_quality"]:
            means[f"mean_{col}"] = float(mdf[col].astype(float).mean())
    out = {"per_customer": judged, "aggregate": means}
    (results_dir / "llm_judge.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    logger.info(f"Saved {results_dir / 'llm_judge.json'}")


if __name__ == "__main__":
    main()
