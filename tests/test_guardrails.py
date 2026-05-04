from __future__ import annotations

import unittest

from src.guardrails.exceptions import DiscountPolicyViolationError, InvalidCustomerIdError
from src.guardrails.nemo import apply_input_guardrails, apply_output_guardrails
from src.guardrails.validation import validate_customer_id, validate_final_output


class GuardrailTests(unittest.TestCase):
    def test_validate_customer_id_rejects_bad_format(self) -> None:
        with self.assertRaises(InvalidCustomerIdError):
            validate_customer_id("bad!")

    def test_apply_input_guardrails_allows_valid_id(self) -> None:
        out = apply_input_guardrails("14833")
        self.assertEqual(out, "14833")

    def test_apply_input_guardrails_rejects_invalid_id(self) -> None:
        with self.assertRaises(InvalidCustomerIdError):
            apply_input_guardrails("$$$")

    def test_apply_output_guardrails_rejects_extreme_discount(self) -> None:
        with self.assertRaises(DiscountPolicyViolationError):
            apply_output_guardrails('{"strategy":"Offer 35% discount","recommendations":[],"cited_doc_ids":[]}')

    def test_apply_output_guardrails_allows_safe_discount(self) -> None:
        txt = '{"strategy":"Offer 20% discount","recommendations":[],"cited_doc_ids":[]}'
        out = apply_output_guardrails(txt)
        self.assertEqual(out, txt)

    def test_validate_final_output_rejects_runtime_error_text(self) -> None:
        payload = {
            "strategy": (
                "It appears I am unable to retrieve the churn score. "
                "name 'get_churn_score' is not defined. Try again later."
            )
            + " x" * 30,
            "recommendations": [
                {"item_code": "85123A", "reason": "fallback reason one"},
                {"item_code": "22423", "reason": "fallback reason two"},
                {"item_code": "47566", "reason": "fallback reason three"},
            ],
            "cited_doc_ids": ["policy_max_discount_001"],
        }
        with self.assertRaises(DiscountPolicyViolationError):
            validate_final_output(payload)


if __name__ == "__main__":
    unittest.main()

