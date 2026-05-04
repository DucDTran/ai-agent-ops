from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

DB_PATH = Path("agent.db")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_conn(db_path: Path = DB_PATH) -> Generator[sqlite3.Connection, None, None]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    with get_conn(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS interventions (
                intervention_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                strategy TEXT,
                recommendations_json TEXT,
                cited_doc_ids TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tool_calls (
                call_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                customer_id TEXT,
                tool_name TEXT NOT NULL,
                input_json TEXT,
                output_json TEXT,
                latency_ms INTEGER,
                tokens_in INTEGER,
                tokens_out INTEGER,
                cost_usd REAL,
                prompt_version TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                status TEXT,
                total_tool_calls INTEGER,
                total_cost_usd REAL,
                final_state_json TEXT
            );
            """
        )


def create_run(customer_id: str) -> str:
    run_id = str(uuid.uuid4())
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO runs (run_id, customer_id, started_at, status, total_tool_calls, total_cost_usd)
            VALUES (?, ?, ?, 'running', 0, 0.0)
            """,
            (run_id, customer_id, utc_now()),
        )
    return run_id


def update_run(
    run_id: str,
    *,
    status: Optional[str] = None,
    total_tool_calls: Optional[int] = None,
    total_cost_usd: Optional[float] = None,
    final_state: Optional[Dict[str, Any]] = None,
) -> None:
    fields = []
    params: List[Any] = []
    if status is not None:
        fields.append("status = ?")
        params.append(status)
    if total_tool_calls is not None:
        fields.append("total_tool_calls = ?")
        params.append(total_tool_calls)
    if total_cost_usd is not None:
        fields.append("total_cost_usd = ?")
        params.append(total_cost_usd)
    if final_state is not None:
        fields.append("final_state_json = ?")
        params.append(json.dumps(final_state))
    fields.append("ended_at = ?")
    params.append(utc_now())
    params.append(run_id)

    with get_conn() as conn:
        conn.execute(f"UPDATE runs SET {', '.join(fields)} WHERE run_id = ?", params)


def insert_tool_call(
    *,
    run_id: str,
    customer_id: Optional[str],
    tool_name: str,
    input_json: Dict[str, Any],
    output_json: Dict[str, Any],
    latency_ms: int,
    tokens_in: int = 0,
    tokens_out: int = 0,
    cost_usd: float = 0.0,
    prompt_version: Optional[str] = None,
) -> str:
    call_id = str(uuid.uuid4())
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO tool_calls (
                call_id, run_id, customer_id, tool_name, input_json, output_json,
                latency_ms, tokens_in, tokens_out, cost_usd, prompt_version, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                call_id,
                run_id,
                customer_id,
                tool_name,
                json.dumps(input_json),
                json.dumps(output_json),
                latency_ms,
                tokens_in,
                tokens_out,
                cost_usd,
                prompt_version,
                utc_now(),
            ),
        )
    return call_id


def load_interventions(customer_id: str, limit: int = 20) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT intervention_id, run_id, strategy, recommendations_json, cited_doc_ids, created_at
            FROM interventions
            WHERE customer_id = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (customer_id, limit),
        ).fetchall()
    out: List[Dict[str, Any]] = []
    for row in rows:
        out.append(
            {
                "intervention_id": row["intervention_id"],
                "run_id": row["run_id"],
                "strategy": row["strategy"],
                "recommendations": json.loads(row["recommendations_json"] or "[]"),
                "cited_doc_ids": json.loads(row["cited_doc_ids"] or "[]"),
                "created_at": row["created_at"],
            }
        )
    return out


def log_intervention(
    *,
    customer_id: str,
    run_id: str,
    strategy: str,
    recommendations: List[Dict[str, Any]],
    cited_doc_ids: List[str],
) -> str:
    intervention_id = str(uuid.uuid4())
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO interventions (
                intervention_id, customer_id, run_id, strategy, recommendations_json, cited_doc_ids, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                intervention_id,
                customer_id,
                run_id,
                strategy,
                json.dumps(recommendations),
                json.dumps(cited_doc_ids),
                utc_now(),
            ),
        )
    return intervention_id


def get_run_aggregates(run_id: str) -> Dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT
              COUNT(*) AS tool_calls,
              COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd
            FROM tool_calls
            WHERE run_id = ?
            """,
            (run_id,),
        ).fetchone()
    return {
        "tool_calls": int(row["tool_calls"] or 0),
        "total_cost_usd": float(row["total_cost_usd"] or 0.0),
    }


def _json_loads_or_default(value: Optional[str], default: Any) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except Exception:
        return default


def get_run(run_id: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT
              run_id, customer_id, started_at, ended_at, status,
              total_tool_calls, total_cost_usd, final_state_json
            FROM runs
            WHERE run_id = ?
            """,
            (run_id,),
        ).fetchone()
    if row is None:
        return None
    return {
        "run_id": row["run_id"],
        "customer_id": row["customer_id"],
        "started_at": row["started_at"],
        "ended_at": row["ended_at"],
        "status": row["status"],
        "total_tool_calls": int(row["total_tool_calls"] or 0),
        "total_cost_usd": float(row["total_cost_usd"] or 0.0),
        "final_state": _json_loads_or_default(row["final_state_json"], {}),
    }


def get_tool_calls(run_id: str) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT
              call_id, run_id, customer_id, tool_name, input_json, output_json,
              latency_ms, tokens_in, tokens_out, cost_usd, prompt_version, created_at
            FROM tool_calls
            WHERE run_id = ?
            ORDER BY created_at ASC
            """,
            (run_id,),
        ).fetchall()
    out: List[Dict[str, Any]] = []
    for row in rows:
        out.append(
            {
                "call_id": row["call_id"],
                "run_id": row["run_id"],
                "customer_id": row["customer_id"],
                "tool_name": row["tool_name"],
                "input": _json_loads_or_default(row["input_json"], {}),
                "output": _json_loads_or_default(row["output_json"], {}),
                "latency_ms": int(row["latency_ms"] or 0),
                "tokens_in": int(row["tokens_in"] or 0),
                "tokens_out": int(row["tokens_out"] or 0),
                "cost_usd": float(row["cost_usd"] or 0.0),
                "prompt_version": row["prompt_version"],
                "created_at": row["created_at"],
            }
        )
    return out
