from __future__ import annotations

import pandas as pd

from src.agent.tools import (
    draft_retention_email,
    find_similar_customers,
    get_churn_score,
    get_purchase_history,
    log_intervention_tool,
    retrieve_playbook,
    retrieve_similar_items,
    set_runtime_context,
)
from src.observability.db import create_run, get_run_aggregates, init_db, update_run


def main() -> None:
    golden = pd.read_csv("eval/golden_customers.csv")
    cid = str(golden.iloc[0]["customer_id"])

    init_db()
    run_id = create_run(cid)
    set_runtime_context(run_id, cid)

    print("get_churn_score")
    print(get_churn_score.invoke({"customer_id": cid}))

    print("get_purchase_history")
    history = get_purchase_history.invoke({"customer_id": cid})
    print(history)

    print("retrieve_similar_items")
    seed_items = history.get("items", [])[:3]
    print(retrieve_similar_items.invoke({"item_codes": seed_items, "top_k": 5}))

    print("retrieve_playbook")
    print(
        retrieve_playbook.invoke(
            {"query": "How to re-engage a high-value lapsed customer?", "segment": "high_value_lapsed", "top_k": 2}
        )
    )

    print("find_similar_customers")
    print(find_similar_customers.invoke({"customer_id": cid, "top_k": 3}))

    print("draft_retention_email")
    print(
        draft_retention_email.invoke(
            {
                "customer_id": cid,
                "strategy_summary": "Reactivation with curated offers and moderate discount",
                "recommended_items": seed_items,
                "discount_pct": 20,
            }
        )
    )

    print("log_intervention")
    print(
        log_intervention_tool.invoke(
            {
                "customer_id": cid,
                "strategy": "reactivation",
                "recommendations": [{"item_code": x, "reason": "similar history"} for x in seed_items],
                "cited_doc_ids": ["tactic_winback_email_001"],
            }
        )
    )

    aggregates = get_run_aggregates(run_id)
    update_run(
        run_id,
        status="completed",
        total_tool_calls=aggregates["tool_calls"],
        total_cost_usd=aggregates["total_cost_usd"],
        final_state={"smoke_test": "tools", "ok": True},
    )


if __name__ == "__main__":
    main()
