from __future__ import annotations

import pandas as pd

from src.agent.graph import agent_graph


def main() -> None:
    golden = pd.read_csv("eval/golden_customers.csv")
    chosen = []
    for band in ["high", "medium", "low"]:
        row = golden[golden["risk_band"] == band].head(1)
        if not row.empty:
            chosen.append(str(row.iloc[0]["customer_id"]))

    for cid in chosen:
        print(f"\n=== Running agent for customer {cid} ===")
        config = {"configurable": {"thread_id": f"smoke-{cid}"}}
        out = agent_graph.invoke({"customer_id": cid}, config=config)
        print("strategy:", out.get("retention_strategy"))
        print("recommendations:", out.get("final_recommendations"))
        print("cited_doc_ids:", out.get("cited_doc_ids"))
        print("tool_call_count:", out.get("tool_call_count"))
        print("error:", out.get("error"))


if __name__ == "__main__":
    main()
