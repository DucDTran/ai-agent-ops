from __future__ import annotations

import re


def check_customer_id_format(customer_id: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9]{4,8}", str(customer_id)))


def check_extreme_discount(text: str) -> bool:
    return any(int(m) > 25 for m in re.findall(r"(\d+)\s*%", text or ""))


def check_runtime_error_leak(text: str) -> bool:
    t = (text or "").lower()
    patterns = [
        "name 'get_churn_score' is not defined",
        "run failed",
        "traceback",
        "```python",
        "```shell",
        "is not defined",
    ]
    return any(p in t for p in patterns)

