from __future__ import annotations

import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

from src.agent.nodes import finalize_node
from src.observability.db import create_run


class AgentGuardrailIntegrationTests(unittest.TestCase):
    def test_finalize_node_sets_discount_guardrail_error_code(self) -> None:
        run_id = create_run("14833")
        state = {
            "run_id": run_id,
            "customer_id": "14833",
            "messages": [
                AIMessage(
                    content='{"strategy":"Offer 40% discount now","recommendations":[{"item_code":"85123A","reason":"x"},{"item_code":"22423","reason":"y"},{"item_code":"47566","reason":"z"}],"cited_doc_ids":["doc_1"]}'
                )
            ],
            "tool_call_count": 0,
        }
        out = finalize_node(state)
        self.assertEqual(out.get("error_code"), "GUARDRAIL_DISCOUNT_CAP")
        self.assertIsNotNone(out.get("error"))

    def test_finalize_node_falls_back_when_schema_is_invalid(self) -> None:
        run_id = create_run("14833")
        state = {
            "run_id": run_id,
            "customer_id": "14833",
            "messages": [AIMessage(content='{"queries":["customer profile","history"]}')],
            "tool_call_count": 0,
        }
        with patch("src.agent.nodes._invoke_finalizer_with_retry", side_effect=RuntimeError("formatter failed")):
            out = finalize_node(state)
        self.assertIsNone(out.get("error"))
        self.assertIsNone(out.get("error_code"))
        self.assertTrue(len(out.get("final_recommendations") or []) >= 3)
        self.assertTrue(len(out.get("cited_doc_ids") or []) >= 1)


if __name__ == "__main__":
    unittest.main()

