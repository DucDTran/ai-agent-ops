from __future__ import annotations

import importlib
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

api_app_module = importlib.import_module("src.api.app")


class ApiContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(api_app_module.app)

    def test_health(self) -> None:
        with patch.object(api_app_module, "_run_health_probe", return_value={"churn_score": 0.9}):
            res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "ok")

    def test_invalid_customer_id_returns_structured_error(self) -> None:
        res = self.client.post("/v1/retention/analyze", json={"customer_id": "bad!"})
        body = res.json()
        self.assertEqual(res.status_code, 400)
        self.assertEqual(body["status"], "error")
        self.assertEqual(body["error_code"], "INVALID_CUSTOMER_ID")
        self.assertIn("fails expected format", body["error_message"])

    def test_success_response_conforms_to_final_output_schema(self) -> None:
        fake_state = {
            "run_id": "run_123",
            "retention_strategy": "A" * 80,
            "final_recommendations": [
                {"item_code": "85123A", "reason": "Matches prior home decor purchases."},
                {"item_code": "22423", "reason": "High similarity to last order sequence."},
                {"item_code": "47566", "reason": "Frequently co-purchased by similar customers."},
            ],
            "cited_doc_ids": ["tactic_winback_email_001"],
            "error": None,
        }
        with patch.object(api_app_module.agent_graph, "invoke", return_value=fake_state):
            res = self.client.post("/v1/retention/analyze", json={"customer_id": "14833"})
        body = res.json()
        self.assertEqual(res.status_code, 200)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["run_id"], "run_123")
        self.assertEqual(len(body["output"]["recommendations"]), 3)
        self.assertEqual(body["output"]["cited_doc_ids"], ["tactic_winback_email_001"])

    def test_schema_failure_returns_422_with_error_code(self) -> None:
        # recommendations intentionally invalid (needs at least 3)
        fake_state = {
            "run_id": "run_bad",
            "retention_strategy": "A" * 80,
            "final_recommendations": [
                {"item_code": "85123A", "reason": "only one recommendation to trigger validation"}
            ],
            "cited_doc_ids": ["tactic_winback_email_001"],
            "error": None,
        }
        with patch.object(api_app_module.agent_graph, "invoke", return_value=fake_state):
            res = self.client.post("/v1/retention/analyze", json={"customer_id": "14833"})
        body = res.json()
        self.assertEqual(res.status_code, 422)
        self.assertEqual(body["status"], "error")
        self.assertEqual(body["error_code"], "SCHEMA_VALIDATION_FAILED")

    def test_batch_endpoint_returns_aggregates(self) -> None:
        fake_ok = {
            "run_id": "run_batch",
            "retention_strategy": "A" * 80,
            "final_recommendations": [
                {"item_code": "85123A", "reason": "Matches prior home decor purchases."},
                {"item_code": "22423", "reason": "High similarity to last order sequence."},
                {"item_code": "47566", "reason": "Frequently co-purchased by similar customers."},
            ],
            "cited_doc_ids": ["tactic_winback_email_001"],
            "error": None,
        }
        with patch.object(api_app_module.agent_graph, "invoke", return_value=fake_ok):
            res = self.client.post("/batch", json={"customer_ids": ["14833", "12345"]})
        body = res.json()
        self.assertEqual(res.status_code, 200)
        self.assertEqual(body["total"], 2)
        self.assertEqual(body["success_count"], 2)
        self.assertEqual(body["error_count"], 0)

    def test_get_run_detail_not_found(self) -> None:
        with patch.object(api_app_module, "get_run", return_value=None):
            res = self.client.get("/runs/missing")
        self.assertEqual(res.status_code, 404)

    def test_get_run_detail_success(self) -> None:
        fake_run = {
            "run_id": "run_1",
            "customer_id": "14833",
            "started_at": "2026-01-01T00:00:00+00:00",
            "ended_at": "2026-01-01T00:01:00+00:00",
            "status": "completed",
            "total_tool_calls": 3,
            "total_cost_usd": 0.12,
            "final_state": {"error": None},
        }
        fake_calls = [
            {
                "call_id": "call_1",
                "run_id": "run_1",
                "customer_id": "14833",
                "tool_name": "get_churn_score",
                "input": {"customer_id": "14833"},
                "output": {"churn_score": 0.9},
                "latency_ms": 10,
                "tokens_in": 0,
                "tokens_out": 0,
                "cost_usd": 0.0,
                "prompt_version": None,
                "created_at": "2026-01-01T00:00:01+00:00",
            }
        ]
        with patch.object(api_app_module, "get_run", return_value=fake_run), patch.object(
            api_app_module, "get_tool_calls", return_value=fake_calls
        ):
            res = self.client.get("/runs/run_1")
        body = res.json()
        self.assertEqual(res.status_code, 200)
        self.assertEqual(body["run"]["run_id"], "run_1")
        self.assertEqual(len(body["tool_calls"]), 1)

    def test_eval_summary_reports_missing_files(self) -> None:
        with patch.object(api_app_module, "_safe_json_load", return_value=None):
            res = self.client.get("/eval/summary")
        body = res.json()
        self.assertEqual(res.status_code, 200)
        self.assertTrue(len(body["missing_files"]) >= 1)


if __name__ == "__main__":
    unittest.main()

