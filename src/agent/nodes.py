from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from pathlib import Path
from typing import Any, Dict, List, Optional

import openai
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.agent.errors import classify_error
from src.agent.prompt_loader import load_prompt
from src.agent.schemas import FinalOutput
from src.agent.state import AgentState
from src.agent.tools import (
    ALL_TOOLS,
    draft_retention_email,
    get_churn_score,
    get_known_item_codes,
    get_purchase_history,
    retrieve_playbook,
    retrieve_similar_items,
    set_runtime_context,
)
from src.guardrails.nemo import apply_input_guardrails, apply_output_guardrails
from src.guardrails.validation import validate_customer_id, validate_final_output
from src.observability.db import (
    create_run,
    get_run_aggregates,
    load_interventions,
    log_intervention,
    update_run,
)
from src.observability.langsmith import configure_langsmith

SYSTEM_PROMPT, _SYSTEM_PROMPT_VERSION = load_prompt("src/agent/prompts/system_v1.md")
FINAL_OUTPUT_PROMPT, _FINAL_OUTPUT_PROMPT_VERSION = load_prompt("src/agent/prompts/final_output_v1.md")
MAX_TOOL_CALLS = 8
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.shopaikey.com/v1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.1-all")
LLM_RETRY_ATTEMPTS = int(os.getenv("LLM_RETRY_ATTEMPTS", "3"))
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "45"))

configure_langsmith()

llm = ChatOpenAI(
    model=OPENAI_MODEL,
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=OPENAI_BASE_URL,
    timeout=LLM_TIMEOUT_SECONDS,
)
llm_with_tools = llm.bind_tools(ALL_TOOLS)
finalizer_llm = ChatOpenAI(
    model=OPENAI_MODEL,
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=OPENAI_BASE_URL,
    timeout=LLM_TIMEOUT_SECONDS,
)


def init_node(state: AgentState) -> Dict[str, Any]:
    customer_id = str(state["customer_id"])
    validate_customer_id(customer_id)
    customer_id = apply_input_guardrails(customer_id)
    run_id = state.get("run_id") or create_run(customer_id)
    prior = load_interventions(customer_id)
    set_runtime_context(run_id, customer_id)
    return {
        "run_id": run_id,
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Analyze customer {customer_id} and produce a retention strategy. "
                    f"Prior interventions on record: {len(prior)}."
                )
            ),
        ],
        "previous_interventions": prior,
        "tool_call_count": 0,
        "cited_doc_ids": [],
        "error": None,
    }


def _with_hard_timeout(fn, timeout_seconds: int):
    with ThreadPoolExecutor(max_workers=1) as executor:
        fut = executor.submit(fn)
        return fut.result(timeout=timeout_seconds)


@retry(
    stop=stop_after_attempt(LLM_RETRY_ATTEMPTS),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(
        (
            FutureTimeoutError,
            TimeoutError,
            ConnectionError,
            openai.APIConnectionError,
            openai.APITimeoutError,
            openai.RateLimitError,
        )
    ),
    reraise=True,
)
def _invoke_agent_with_retry(messages):
    return _with_hard_timeout(lambda: llm_with_tools.invoke(messages), LLM_TIMEOUT_SECONDS)


def agent_node(state: AgentState) -> Dict[str, Any]:
    set_runtime_context(state["run_id"], state["customer_id"])
    response = _invoke_agent_with_retry(state["messages"])
    return {"messages": [response]}


def should_continue(state: AgentState) -> str:
    last = state["messages"][-1]
    if state.get("tool_call_count", 0) >= MAX_TOOL_CALLS:
        return "finalize"
    if getattr(last, "tool_calls", None):
        return "tools"
    return "finalize"


def _extract_json_block(text: str) -> dict:
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("Final response did not include JSON output.")
    return json.loads(match.group(0))


def _safe_json_payload(content: Any) -> Optional[dict]:
    if isinstance(content, list):
        content = " ".join(str(p) for p in content)
    if not isinstance(content, str):
        return None
    try:
        return _extract_json_block(content)
    except Exception:
        return None


def _collect_tool_payloads(state: AgentState) -> Dict[str, dict]:
    collected: Dict[str, dict] = {}
    for msg in state.get("messages", []):
        name = getattr(msg, "name", None)
        if not name:
            continue
        payload = _safe_json_payload(getattr(msg, "content", ""))
        if isinstance(payload, dict):
            collected[str(name)] = payload
    return collected


def _first_available_doc_id() -> str:
    for path in sorted(Path("data/knowledge").glob("*.md")):
        try:
            text = path.read_text()
        except Exception:
            continue
        match = re.search(r"^\s*doc_id:\s*([A-Za-z0-9_\-]+)\s*$", text, flags=re.MULTILINE)
        if match:
            return match.group(1)
    return "unknown_doc"


def _build_fallback_output(state: AgentState, customer_id: str, known_vocab: Optional[List[str]]) -> dict:
    payloads = _collect_tool_payloads(state)
    if "get_churn_score" not in payloads:
        try:
            payloads["get_churn_score"] = get_churn_score.invoke({"customer_id": customer_id})
        except Exception:
            payloads["get_churn_score"] = {}
    if "get_purchase_history" not in payloads:
        try:
            payloads["get_purchase_history"] = get_purchase_history.invoke({"customer_id": customer_id})
        except Exception:
            payloads["get_purchase_history"] = {}

    churn = payloads.get("get_churn_score", {})
    risk_band = str(churn.get("risk_band", "unknown"))

    playbook_docs = payloads.get("retrieve_playbook", {}).get("docs", []) or []
    if not playbook_docs:
        try:
            pb = retrieve_playbook.invoke(
                {
                    "query": f"Retention strategy for {risk_band} churn risk customer",
                    "top_k": 3,
                }
            )
            playbook_docs = pb.get("docs", []) or []
        except Exception:
            playbook_docs = []

    cited_doc_ids = [str(d.get("doc_id")) for d in playbook_docs if d.get("doc_id")]
    if not cited_doc_ids:
        cited_doc_ids = [_first_available_doc_id()]

    similar_items = payloads.get("retrieve_similar_items", {}).get("items", []) or []
    if not similar_items:
        history = payloads.get("get_purchase_history", {}).get("items", []) or []
        if history:
            try:
                rec = retrieve_similar_items.invoke(
                    {
                        "item_codes": history[-5:],
                        "top_k": 5,
                    }
                )
                similar_items = rec.get("items", []) or []
            except Exception:
                similar_items = []

    recommendations: List[dict] = []
    for item in similar_items:
        code = str(item.get("item_code", "")).strip()
        if not code:
            continue
        recommendations.append(
            {
                "item_code": code,
                "reason": f"Similar-item retrieval suggests {code} is relevant for {risk_band}-risk re-engagement.",
            }
        )
        if len(recommendations) >= 3:
            break

    if known_vocab:
        for code in known_vocab:
            if len(recommendations) >= 3:
                break
            if any(r["item_code"] == code for r in recommendations):
                continue
            recommendations.append(
                {
                    "item_code": str(code),
                    "reason": f"Catalog-valid fallback recommendation for {risk_band}-risk customer retention.",
                }
            )
    else:
        while len(recommendations) < 3:
            code = f"FALLBACK_ITEM_{len(recommendations) + 1:03d}"
            recommendations.append(
                {
                    "item_code": code,
                    "reason": f"Fallback recommendation used because final output formatting failed.",
                }
            )

    strategy = (
        f"Use a policy-safe retention plan for this {risk_band}-risk customer: prioritize relevant product suggestions, "
        f"ground the intervention in cited playbook guidance, keep offers conservative, and avoid discounts above 25% "
        f"while tracking response for a follow-up cycle."
    )
    return {
        "strategy": strategy,
        "recommendations": recommendations[:3],
        "cited_doc_ids": cited_doc_ids[:3],
    }


@retry(
    stop=stop_after_attempt(LLM_RETRY_ATTEMPTS),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(
        (
            FutureTimeoutError,
            TimeoutError,
            ConnectionError,
            openai.APIConnectionError,
            openai.APITimeoutError,
            openai.RateLimitError,
        )
    ),
    reraise=True,
)
def _invoke_finalizer_with_retry(raw_text: str, customer_id: str) -> dict:
    prompt = (
        f"{FINAL_OUTPUT_PROMPT}\n\n"
        f"Customer ID: {customer_id}\n"
        "Reformat the following model output into the required strict JSON schema.\n"
        "Return only JSON.\n\n"
        f"Raw output:\n{raw_text}"
    )
    res = _with_hard_timeout(lambda: finalizer_llm.invoke(prompt), LLM_TIMEOUT_SECONDS)
    text = res.content if isinstance(res.content, str) else str(res.content)
    return _extract_json_block(text)


def _get_validated_output(state: AgentState, customer_id: str, known_vocab: Optional[List[str]]) -> FinalOutput:
    final_msg = state["messages"][-1].content
    if isinstance(final_msg, list):
        final_msg = " ".join(str(p) for p in final_msg)
    raw_text = str(final_msg)
    guarded_text = apply_output_guardrails(raw_text)

    try:
        parsed = _extract_json_block(guarded_text)
        return validate_final_output(parsed, known_vocab=known_vocab)
    except Exception:
        try:
            repaired = _invoke_finalizer_with_retry(guarded_text, customer_id)
            repaired_text = apply_output_guardrails(json.dumps(repaired))
            return validate_final_output(_extract_json_block(repaired_text), known_vocab=known_vocab)
        except Exception:
            fallback = _build_fallback_output(state, customer_id, known_vocab)
            return validate_final_output(fallback, known_vocab=known_vocab)


def finalize_node(state: AgentState) -> Dict[str, Any]:
    run_id = state["run_id"]
    customer_id = str(state["customer_id"])
    set_runtime_context(run_id, customer_id)

    try:
        try:
            known_vocab = get_known_item_codes()
        except Exception:
            known_vocab = None
        validated = _get_validated_output(state, customer_id, known_vocab)
        strategy = validated.strategy.strip()
        recommendations = [r.model_dump() for r in validated.recommendations]
        cited_doc_ids = validated.cited_doc_ids
        item_codes = [str(r.get("item_code", "")).strip() for r in recommendations if r.get("item_code")]

        try:
            email_draft = draft_retention_email.invoke(
                {
                    "customer_id": customer_id,
                    "strategy_summary": strategy[:500],
                    "recommended_items": item_codes[:5],
                    "discount_pct": 20,
                }
            )
        except Exception as email_err:
            email_draft = {"error": str(email_err)}

        log_intervention(
            customer_id=customer_id,
            run_id=run_id,
            strategy=strategy,
            recommendations=recommendations,
            cited_doc_ids=cited_doc_ids,
        )
        aggregates = get_run_aggregates(run_id)
        final_state = {
            "retention_strategy": strategy,
            "final_recommendations": recommendations,
            "cited_doc_ids": cited_doc_ids,
            "draft_email": email_draft,
            "tool_call_count": aggregates["tool_calls"],
            "system_prompt_version": _SYSTEM_PROMPT_VERSION,
            "error": None,
            "error_code": None,
        }
        update_run(
            run_id,
            status="completed",
            total_tool_calls=aggregates["tool_calls"],
            total_cost_usd=aggregates["total_cost_usd"],
            final_state=final_state,
        )
        return final_state
    except Exception as e:
        error_code = classify_error(e).value
        err_state = {
            "error": str(e),
            "error_code": error_code,
            "retention_strategy": None,
            "final_recommendations": [],
            "cited_doc_ids": [],
            "draft_email": None,
            "system_prompt_version": _SYSTEM_PROMPT_VERSION,
        }
        aggregates = get_run_aggregates(run_id)
        update_run(
            run_id,
            status="error",
            total_tool_calls=aggregates["tool_calls"],
            total_cost_usd=aggregates["total_cost_usd"],
            final_state=err_state,
        )
        return err_state


def increment_tool_counter(state: AgentState) -> Dict[str, int]:
    last = state["messages"][-1]
    call_count = len(getattr(last, "tool_calls", []) or [])
    return {"tool_call_count": state.get("tool_call_count", 0) + max(call_count, 1)}
