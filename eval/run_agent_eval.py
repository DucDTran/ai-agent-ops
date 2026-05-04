from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd
from loguru import logger
from tqdm import tqdm

from eval.logging_utils import configure_logger
from src.agent.graph import agent_graph


def _fetch_latest_run_id(customer_id: str) -> str:
    import sqlite3

    conn = sqlite3.connect("agent.db")
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            """
            SELECT run_id
            FROM runs
            WHERE customer_id = ?
            ORDER BY started_at DESC
            LIMIT 1
            """,
            (customer_id,),
        ).fetchone()
        return row["run_id"] if row else ""
    finally:
        conn.close()


def main() -> None:
    configure_logger("run_agent_eval")
    results_dir = Path("eval/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    vocab = set(joblib.load("models/faiss_vocab.pkl"))
    golden = pd.read_csv("eval/golden_customers.csv")
    logger.info(f"Loaded {len(golden)} golden customers")
    results: List[Dict] = []

    for _, row in tqdm(golden.iterrows(), total=len(golden), desc="Agent eval"):
        cid = str(row["customer_id"])
        config = {"configurable": {"thread_id": f"eval-{cid}"}}
        checks: Dict[str, object]
        run_id = ""
        try:
            out = agent_graph.invoke({"customer_id": cid}, config=config)
            run_id = _fetch_latest_run_id(cid)
            recs = out.get("final_recommendations") or []
            checks = {
                "produced_recommendations": len(recs) >= 3,
                "produced_strategy": len(out.get("retention_strategy") or "") > 50,
                "recommendations_valid": all(
                    (r.get("item_code") in vocab) for r in recs if isinstance(r, dict)
                ),
                "tool_calls_under_cap": int(out.get("tool_call_count", 99)) <= 8,
                "no_error": out.get("error") is None,
                "strategy_cites_playbook": len(out.get("cited_doc_ids") or []) >= 1,
            }
        except Exception as e:
            checks = {
                "produced_recommendations": False,
                "produced_strategy": False,
                "recommendations_valid": False,
                "tool_calls_under_cap": False,
                "no_error": False,
                "strategy_cites_playbook": False,
                "exception": str(e),
            }

        results.append(
            {
                "customer_id": cid,
                "risk_band": row["risk_band"],
                "run_id": run_id,
                **checks,
            }
        )
        logger.info(
            f"customer={cid} run_id={run_id or 'n/a'} ok={bool(checks.get('no_error', False))} "
            f"recs={bool(checks.get('produced_recommendations', False))}"
        )

    df = pd.DataFrame(results)
    df.to_csv(results_dir / "agent_task_eval.csv", index=False)

    metric_keys = [
        "produced_recommendations",
        "produced_strategy",
        "recommendations_valid",
        "tool_calls_under_cap",
        "no_error",
        "strategy_cites_playbook",
    ]
    agg = {k: float(df[k].astype(bool).mean()) for k in metric_keys}
    (results_dir / "agent_task_eval.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")

    logger.info(f"Saved {results_dir / 'agent_task_eval.csv'}")
    logger.info(f"Saved {results_dir / 'agent_task_eval.json'}")


if __name__ == "__main__":
    main()
