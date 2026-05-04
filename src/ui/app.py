from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

import gradio as gr
import pandas as pd
from fastapi import HTTPException
from fastapi.responses import JSONResponse

from src.api.app import batch_predict, eval_summary, get_run_detail, predict_customer
from src.api.schemas import AnalyzeCustomerRequest, BatchPredictRequest

CARD_CSS = """
.card-grid {display:grid; grid-template-columns: repeat(4, minmax(140px, 1fr)); gap:10px; margin: 8px 0 14px 0;}
.card {background:#111827; border:1px solid #374151; border-radius:10px; padding:10px 12px;}
.card .label {font-size:12px; color:#9ca3af;}
.card .value {font-size:18px; font-weight:700; color:#f9fafb; margin-top:4px;}
.section-title {font-size:15px; font-weight:700; margin: 8px 0;}
.soft {color:#9ca3af; font-size:12px;}
table.pretty {border-collapse: collapse; width: 100%; margin-top: 6px; font-size: 13px;}
table.pretty th, table.pretty td {border: 1px solid #374151; padding: 6px; text-align: left;}
table.pretty th {background: #1f2937;}
"""


def _load_golden_choices() -> List[str]:
    path = Path("eval/golden_customers.csv")
    if not path.exists():
        return []
    df = pd.read_csv(path)
    if "customer_id" not in df.columns:
        return []
    return [str(v) for v in df["customer_id"].dropna().astype(str).tolist()]


def _to_body(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, JSONResponse):
        return json.loads(obj.body.decode("utf-8")) if obj.body else {}
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return dict(obj)


def _escape_html(text: Any) -> str:
    t = str(text if text is not None else "")
    return (
        t.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _render_table(rows: List[Dict[str, Any]], columns: List[str]) -> str:
    if not rows:
        return "<p class='soft'>No rows.</p>"
    head = "".join(f"<th>{_escape_html(c)}</th>" for c in columns)
    body_rows = []
    for row in rows:
        cells = "".join(f"<td>{_escape_html(row.get(c, ''))}</td>" for c in columns)
        body_rows.append(f"<tr>{cells}</tr>")
    return f"<table class='pretty'><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def _extract_kpis(trace_payload: Dict[str, Any]) -> Dict[str, str]:
    run = trace_payload.get("run", {}) if isinstance(trace_payload, dict) else {}
    calls = trace_payload.get("tool_calls", []) if isinstance(trace_payload, dict) else []
    churn = {}
    purchase = {}
    for c in calls:
        if c.get("tool_name") == "get_churn_score":
            churn = c.get("output", {}) or {}
        if c.get("tool_name") == "get_purchase_history":
            purchase = c.get("output", {}) or {}

    status = str(run.get("status", "unknown"))
    risk = str(churn.get("risk_band", "unknown"))
    score = churn.get("churn_score")
    score_text = f"{float(score):.3f}" if isinstance(score, (int, float)) else "n/a"
    total_items = purchase.get("total_items", "n/a")
    return {
        "status": status,
        "risk_band": risk,
        "churn_score": score_text,
        "history_items": str(total_items),
    }


def _kpi_cards_html(kpis: Dict[str, str]) -> str:
    return (
        "<div class='card-grid'>"
        f"<div class='card'><div class='label'>Run Status</div><div class='value'>{_escape_html(kpis['status'])}</div></div>"
        f"<div class='card'><div class='label'>Risk Band</div><div class='value'>{_escape_html(kpis['risk_band'])}</div></div>"
        f"<div class='card'><div class='label'>Churn Score</div><div class='value'>{_escape_html(kpis['churn_score'])}</div></div>"
        f"<div class='card'><div class='label'>Purchase Items</div><div class='value'>{_escape_html(kpis['history_items'])}</div></div>"
        "</div>"
    )


def run_single_customer(customer_id):
    if not customer_id:
        empty_cards = _kpi_cards_html(
            {"status": "n/a", "risk_band": "n/a", "churn_score": "n/a", "history_items": "n/a"}
        )
        return (
            "",
            empty_cards,
            "No customer selected.",
            "<p class='soft'>No recommendations.</p>",
            "",
            "<p class='soft'>No email draft.</p>",
            "",
            "{}",
        )

    resp = predict_customer(AnalyzeCustomerRequest(customer_id=str(customer_id)))
    body = _to_body(resp)
    if body.get("status") != "ok":
        msg = f"[{body.get('error_code', 'UNKNOWN')}] {body.get('error_message', 'Request failed')}"
        cards = _kpi_cards_html({"status": "error", "risk_band": "n/a", "churn_score": "n/a", "history_items": "n/a"})
        return (
            body.get("run_id") or "",
            cards,
            msg,
            "<p class='soft'>No recommendations.</p>",
            "",
            "<p class='soft'>No email draft.</p>",
            "",
            "{}",
        )

    output = body.get("output", {}) or {}
    draft_email = body.get("draft_email") or {}
    run_id = body.get("run_id") or ""
    strategy = output.get("strategy", "")
    cited_doc_ids = output.get("cited_doc_ids", [])
    rec_rows = output.get("recommendations", [])

    trace_payload: Dict[str, Any] = {}
    if run_id:
        try:
            detail = get_run_detail(run_id)
            trace_payload = _to_body(detail)
        except HTTPException as e:
            trace_payload = {"error": str(e.detail)}
    kpis = _extract_kpis(trace_payload)
    cards = _kpi_cards_html(kpis)
    cited_html = "".join(f"<li>{_escape_html(doc_id)}</li>" for doc_id in cited_doc_ids) or "<li>None</li>"
    recs_html = _render_table(rec_rows, ["item_code", "reason"])

    tool_calls = trace_payload.get("tool_calls", []) if isinstance(trace_payload, dict) else []
    trace_rows = [
        {
            "tool_name": c.get("tool_name"),
            "latency_ms": c.get("latency_ms"),
            "tokens_in": c.get("tokens_in"),
            "tokens_out": c.get("tokens_out"),
            "cost_usd": c.get("cost_usd"),
        }
        for c in tool_calls
    ]
    trace_html = _render_table(trace_rows, ["tool_name", "latency_ms", "tokens_in", "tokens_out", "cost_usd"])
    email_html = (
        f"<div><b>Subject:</b> {_escape_html(draft_email.get('subject', 'n/a'))}</div>"
        f"<div style='margin-top:8px; white-space:pre-wrap;'>{_escape_html(draft_email.get('body', 'No email draft generated.'))}</div>"
    )

    return (
        run_id,
        cards,
        strategy,
        recs_html,
        f"<ul>{cited_html}</ul>",
        email_html,
        trace_html,
        json.dumps(trace_payload, indent=2),
    )


def run_batch_from_ids(customer_ids_text):
    raw = str(customer_ids_text or "").strip()
    if not raw:
        return "Provide comma-separated customer IDs.", "<p class='soft'>No rows.</p>", "[]"
    customer_ids = [c.strip() for c in raw.split(",") if c.strip()][:50]
    if not customer_ids:
        return "No valid customer IDs found.", "<p class='soft'>No rows.</p>", "[]"

    payload = BatchPredictRequest(customer_ids=customer_ids, thread_prefix="ui-batch")
    resp = asyncio.run(batch_predict(payload))
    body = _to_body(resp)
    return _batch_outputs(body)


def _batch_outputs(body: Dict[str, Any]):
    rows: List[Dict[str, Any]] = []
    for r in body.get("results", []):
        output = r.get("output") or {}
        rows.append(
            {
                "run_id": r.get("run_id"),
                "status": r.get("status"),
                "error_code": r.get("error_code"),
                "recommendation_count": len(output.get("recommendations", [])),
                "cited_doc_count": len(output.get("cited_doc_ids", [])),
            }
        )

    summary = (
        f"Processed {body.get('total', 0)} customers | "
        f"Success: {body.get('success_count', 0)} | Errors: {body.get('error_count', 0)}"
    )
    table_html = _render_table(rows, ["run_id", "status", "error_code", "recommendation_count", "cited_doc_count"])
    return summary, table_html, json.dumps(body, indent=2)


def refresh_eval_dashboard():
    summary = eval_summary()
    body = _to_body(summary)
    metrics = body.get("metrics", {})
    missing_files = body.get("missing_files", [])
    images = metrics.get("images", {}) if isinstance(metrics, dict) else {}
    roc_path = images.get("roc_curve_png")
    comp_path = images.get("agent_vs_baseline_png")
    roc_img = roc_path if roc_path and Path(roc_path).exists() else None
    comp_img = comp_path if comp_path and Path(comp_path).exists() else None
    ml = metrics.get("ml_metrics", {}) if isinstance(metrics, dict) else {}
    task = metrics.get("agent_task_eval", {}) if isinstance(metrics, dict) else {}
    judge = metrics.get("llm_judge", {}).get("aggregate", {}) if isinstance(metrics, dict) else {}
    baseline = metrics.get("baseline_judge", {}).get("aggregate", {}) if isinstance(metrics, dict) else {}

    cards = _kpi_cards_html(
        {
            "status": f"AUC {ml.get('auc_roc', 'n/a')}",
            "risk_band": f"F1 {ml.get('f1', 'n/a')}",
            "churn_score": f"No-error {task.get('no_error', 'n/a')}",
            "history_items": f"Cited {task.get('strategy_cites_playbook', 'n/a')}",
        }
    )
    judge_rows = [
        {
            "metric": "relevance",
            "agent": judge.get("mean_relevance", "n/a"),
            "baseline": baseline.get("mean_relevance", "n/a"),
        },
        {
            "metric": "grounding",
            "agent": judge.get("mean_grounding", "n/a"),
            "baseline": baseline.get("mean_grounding", "n/a"),
        },
        {
            "metric": "policy_compliance",
            "agent": judge.get("mean_policy_compliance", "n/a"),
            "baseline": baseline.get("mean_policy_compliance", "n/a"),
        },
        {
            "metric": "reasoning_quality",
            "agent": judge.get("mean_reasoning_quality", "n/a"),
            "baseline": baseline.get("mean_reasoning_quality", "n/a"),
        },
    ]
    judge_table = _render_table(judge_rows, ["metric", "agent", "baseline"])
    image_paths = {
        "roc_curve_png": roc_path,
        "agent_vs_baseline_png": comp_path,
    }
    missing_text = ", ".join(missing_files) if missing_files else "None"
    return cards, judge_table, missing_text, json.dumps(image_paths, indent=2), json.dumps(metrics, indent=2)


def build_ui() -> gr.Blocks:
    customer_choices = _load_golden_choices()
    with gr.Blocks(title="Churn Prevention Agent UI", css=CARD_CSS, theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Churn Prevention Agent")
        gr.Markdown("<p class='soft'>Interactive dashboard for retention recommendations, traces, and eval metrics.</p>")

        with gr.Tab("Meet the Customer"):
            with gr.Row():
                customer_id = gr.Dropdown(
                    choices=customer_choices,
                    label="Customer ID",
                    value=customer_choices[0] if customer_choices else None,
                    allow_custom_value=True,
                    scale=3,
                )
                run_btn = gr.Button("Run Prediction", variant="primary", scale=1)
            run_id = gr.Textbox(label="Run ID", interactive=False)
            kpi_cards = gr.HTML(label="Run Snapshot")
            strategy = gr.Textbox(label="Retention Strategy", lines=8)
            recs_html = gr.HTML(label="Recommendations")
            cited_html = gr.HTML(label="Cited Documents")
            email_html = gr.HTML(label="Retention Email Draft")
            trace_table = gr.HTML(label="Tool Call Trace")
            trace_raw = gr.Textbox(label="Raw Trace JSON", lines=10)
            run_btn.click(
                run_single_customer,
                inputs=[customer_id],
                outputs=[run_id, kpi_cards, strategy, recs_html, cited_html, email_html, trace_table, trace_raw],
            )

        with gr.Tab("Batch"):
            gr.Markdown("Run up to 50 customers in one shot.")
            with gr.Row():
                batch_ids = gr.Textbox(label="Customer IDs (comma-separated)", scale=3)
                batch_btn = gr.Button("Run Batch", variant="primary", scale=1)
            batch_summary = gr.Textbox(label="Batch Summary", interactive=False)
            batch_table = gr.HTML(label="Batch Rows")
            batch_raw = gr.Textbox(label="Raw Batch JSON", lines=10)
            batch_btn.click(run_batch_from_ids, inputs=[batch_ids], outputs=[batch_summary, batch_table, batch_raw])

        with gr.Tab("Eval Dashboard"):
            refresh_btn = gr.Button("Refresh Eval Summary", variant="primary")
            eval_cards = gr.HTML(label="Eval Snapshot")
            judge_table = gr.HTML(label="Agent vs Baseline (LLM-Judge)")
            missing = gr.Textbox(label="Missing Files")
            image_paths = gr.Textbox(label="Image Paths JSON", lines=4)
            metrics_json = gr.Textbox(label="Raw Eval Metrics JSON", lines=10)
            refresh_btn.click(
                refresh_eval_dashboard,
                inputs=[],
                outputs=[eval_cards, judge_table, missing, image_paths, metrics_json],
            )

    return demo


if __name__ == "__main__":
    build_ui().launch(show_api=False)

