from __future__ import annotations

import json
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from functools import wraps
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import openai
from gensim.models import Word2Vec
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.agent.prompt_loader import load_prompt
from src.observability.tracing import estimate_cost_usd, extract_openai_usage
from src.observability.db import init_db, insert_tool_call, load_interventions, log_intervention

_rfm_df: Optional[pd.DataFrame] = None
_churn_artifacts: Optional[Dict[str, Any]] = None
_sequences: Optional[Dict[str, List[str]]] = None
_item2vec: Optional[Word2Vec] = None
_item_index: Optional[Any] = None
_item_vocab: Optional[List[str]] = None
_playbook_index: Optional[Any] = None
_playbook_meta: Optional[List[Dict[str, Any]]] = None
_st_model: Optional[Any] = None
_knn: Optional[NearestNeighbors] = None
_rfm_scaler: Optional[StandardScaler] = None
_rfm_matrix: Optional[np.ndarray] = None
_rfm_customers: Optional[List[str]] = None

_CURRENT_RUN_ID: Optional[str] = None
_CURRENT_CUSTOMER_ID: Optional[str] = None
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.shopaikey.com/v1")
OPENAI_FAST_MODEL = os.getenv("OPENAI_FAST_MODEL", os.getenv("OPENAI_MODEL", "gpt-5.1-all"))
LLM_RETRY_ATTEMPTS = int(os.getenv("LLM_RETRY_ATTEMPTS", "3"))
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "45"))
EMAIL_PROMPT, EMAIL_PROMPT_VERSION = load_prompt("src/agent/prompts/email_drafter_v1.md")


def set_runtime_context(run_id: str, customer_id: str) -> None:
    global _CURRENT_RUN_ID, _CURRENT_CUSTOMER_ID
    _CURRENT_RUN_ID = run_id
    _CURRENT_CUSTOMER_ID = customer_id


def _record(
    tool_name: str,
    input_payload: Dict[str, Any],
    output_payload: Dict[str, Any],
    latency_ms: int,
    *,
    tokens_in: int = 0,
    tokens_out: int = 0,
    cost_usd: float = 0.0,
    prompt_version: Optional[str] = None,
) -> None:
    if _CURRENT_RUN_ID is None:
        return
    insert_tool_call(
        run_id=_CURRENT_RUN_ID,
        customer_id=_CURRENT_CUSTOMER_ID,
        tool_name=tool_name,
        input_json=input_payload,
        output_json=output_payload,
        latency_ms=latency_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=cost_usd,
        prompt_version=prompt_version,
    )


def traced_tool(tool_name: str, prompt_version: Optional[str] = None):
    def deco(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            t0 = time.time()
            try:
                out = fn(*args, **kwargs)
                latency_ms = int((time.time() - t0) * 1000)
                payload = out if isinstance(out, dict) else {"result": out}
                trace_meta = payload.pop("__trace", None) if isinstance(payload, dict) else None
                _record(
                    tool_name,
                    kwargs,
                    payload,
                    latency_ms,
                    tokens_in=int((trace_meta or {}).get("tokens_in", 0)),
                    tokens_out=int((trace_meta or {}).get("tokens_out", 0)),
                    cost_usd=float((trace_meta or {}).get("cost_usd", 0.0)),
                    prompt_version=(trace_meta or {}).get("prompt_version", prompt_version),
                )
                return payload
            except Exception as e:
                latency_ms = int((time.time() - t0) * 1000)
                _record(tool_name, kwargs, {"error": str(e)}, latency_ms, prompt_version=prompt_version)
                raise

        return wrapper

    return deco


def _ensure_base_artifacts() -> None:
    global _rfm_df, _churn_artifacts, _sequences
    if _rfm_df is None:
        rfm_path = Path("data/processed/rfm_features.csv")
        if not rfm_path.exists():
            raise FileNotFoundError(f"Missing RFM features file: {rfm_path}")
        _rfm_df = pd.read_csv(rfm_path)
        _rfm_df["CustomerID"] = _rfm_df["CustomerID"].astype(str)
    if _churn_artifacts is None:
        churn_path = Path("models/churn_model.pkl")
        if not churn_path.exists():
            raise FileNotFoundError(f"Missing churn model file: {churn_path}")
        _churn_artifacts = joblib.load(churn_path)
    if _sequences is None:
        seq_path = Path("data/processed/purchase_sequences.pkl")
        if not seq_path.exists():
            raise FileNotFoundError(f"Missing sequence file: {seq_path}")
        with seq_path.open("rb") as f:
            _sequences = pickle.load(f)


def _ensure_item_retrieval() -> None:
    global _item2vec, _item_index, _item_vocab
    if _item2vec is None:
        p = Path("models/item2vec.model")
        if not p.exists():
            raise FileNotFoundError(f"Missing Item2Vec model: {p}")
        _item2vec = Word2Vec.load(str(p))
    if _item_index is None:
        import faiss

        p = Path("models/faiss_index.bin")
        if not p.exists():
            raise FileNotFoundError(f"Missing FAISS item index: {p}")
        _item_index = faiss.read_index(str(p))
    if _item_vocab is None:
        p = Path("models/faiss_vocab.pkl")
        if not p.exists():
            raise FileNotFoundError(f"Missing FAISS vocab: {p}")
        _item_vocab = joblib.load(p)


def _ensure_playbook_retrieval() -> None:
    global _playbook_index, _playbook_meta, _st_model
    if _playbook_index is None:
        import faiss

        p = Path("models/playbook_index.bin")
        if not p.exists():
            raise FileNotFoundError(f"Missing playbook index: {p}")
        _playbook_index = faiss.read_index(str(p))
    if _playbook_meta is None:
        p = Path("models/playbook_meta.pkl")
        if not p.exists():
            raise FileNotFoundError(f"Missing playbook metadata: {p}")
        _playbook_meta = joblib.load(p)
    if _st_model is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer

        _st_model = SentenceTransformer("all-MiniLM-L6-v2")


def _ensure_knn() -> None:
    global _knn, _rfm_scaler, _rfm_matrix, _rfm_customers
    _ensure_base_artifacts()
    if _knn is not None:
        return

    feature_cols = _churn_artifacts["features"]
    matrix = _rfm_df[feature_cols].values
    _rfm_scaler = StandardScaler()
    _rfm_matrix = _rfm_scaler.fit_transform(matrix)
    _rfm_customers = _rfm_df["CustomerID"].astype(str).tolist()
    _knn = NearestNeighbors(n_neighbors=20, metric="euclidean")
    _knn.fit(_rfm_matrix)


def _risk_band(score: float) -> str:
    if score > 0.7:
        return "high"
    if score >= 0.4:
        return "medium"
    return "low"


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
def _invoke_llm_with_retry(llm: ChatOpenAI, prompt: str):
    return _with_hard_timeout(lambda: llm.invoke(prompt), LLM_TIMEOUT_SECONDS)


@tool
@traced_tool("get_churn_score")
def get_churn_score(customer_id: str) -> dict:
    """Return churn score, risk band, and RFM stats for a customer."""
    _ensure_base_artifacts()
    row = _rfm_df[_rfm_df["CustomerID"] == str(customer_id)]
    if row.empty:
        return {"error": "customer_not_found", "customer_id": str(customer_id)}

    feature_cols = _churn_artifacts["features"]
    X = row[feature_cols].values
    Xs = _churn_artifacts["scaler"].transform(X)
    score = float(_churn_artifacts["model"].predict_proba(Xs)[:, 1][0])

    r = row.iloc[0].to_dict()
    rfm = {
        "recency": float(r.get("recency", 0)),
        "frequency": float(r.get("frequency", 0)),
        "monetary": float(r.get("monetary", 0)),
        "avg_order_value": float(r.get("avg_order_value", 0)),
        "unique_products": float(r.get("unique_products", 0)),
    }
    return {"customer_id": str(customer_id), "churn_score": score, "risk_band": _risk_band(score), "rfm": rfm}


@tool
@traced_tool("get_purchase_history")
def get_purchase_history(customer_id: str) -> dict:
    """Return recent purchase history from real sequence artifacts."""
    _ensure_base_artifacts()
    history = list(_sequences.get(str(customer_id), []))
    if not history:
        return {"customer_id": str(customer_id), "items": [], "sparse": True}
    return {
        "customer_id": str(customer_id),
        "items": history[-20:],
        "total_items": len(history),
        "sparse": len(history) < 5,
    }


@tool
@traced_tool("retrieve_similar_items")
def retrieve_similar_items(item_codes: List[str], top_k: int = 20) -> dict:
    """Retrieve semantically similar catalog items using Item2Vec + FAISS."""
    _ensure_item_retrieval()
    valid = [code for code in item_codes if code in _item2vec.wv]
    if not valid:
        return {"items": []}

    all_results: Dict[str, float] = {}
    for item in valid:
        import faiss

        q = np.array([_item2vec.wv[item]], dtype="float32")
        faiss.normalize_L2(q)
        scores, idxs = _item_index.search(q, top_k + 5)
        for score, idx in zip(scores[0], idxs[0]):
            code = _item_vocab[idx]
            if code in set(item_codes):
                continue
            all_results[code] = max(all_results.get(code, -1.0), float(score))

    ranked = sorted(all_results.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return {"items": [{"item_code": code, "score": score} for code, score in ranked]}


@tool
@traced_tool("retrieve_playbook")
def retrieve_playbook(
    query: str, segment: Optional[str] = None, doc_type: Optional[str] = None, top_k: int = 3
) -> dict:
    """Retrieve retention playbook docs with optional metadata filtering."""
    _ensure_playbook_retrieval()
    q_vec = _st_model.encode([query], normalize_embeddings=True).astype("float32")
    scores, idxs = _playbook_index.search(q_vec, min(top_k * 4, len(_playbook_meta)))
    docs = []
    for score, idx in zip(scores[0], idxs[0]):
        doc = _playbook_meta[idx]
        if segment and doc.get("segment") != segment:
            continue
        if doc_type and doc.get("type") != doc_type:
            continue
        docs.append(
            {
                "doc_id": doc["doc_id"],
                "type": doc["type"],
                "segment": doc.get("segment"),
                "score": float(score),
                "text": doc["text"][:1500],
                "path": doc.get("path"),
            }
        )
        if len(docs) >= top_k:
            break
    return {"docs": docs}


@tool
@traced_tool("find_similar_customers")
def find_similar_customers(customer_id: str, top_k: int = 5) -> dict:
    """Find nearest customers in RFM space and return past interventions when available."""
    _ensure_knn()
    target = _rfm_df[_rfm_df["CustomerID"] == str(customer_id)]
    if target.empty:
        return {"error": "customer_not_found", "customer_id": str(customer_id)}

    target_vec = _rfm_scaler.transform(target[_churn_artifacts["features"]].values)
    distances, indices = _knn.kneighbors(target_vec, n_neighbors=min(top_k + 1, len(_rfm_customers)))
    neighbors = []
    for dist, idx in zip(distances[0], indices[0]):
        neighbor_id = _rfm_customers[idx]
        if neighbor_id == str(customer_id):
            continue
        prior = load_interventions(neighbor_id, limit=3)
        neighbors.append(
            {
                "customer_id": neighbor_id,
                "distance": float(dist),
                "prior_interventions": prior,
            }
        )
        if len(neighbors) >= top_k:
            break
    return {"neighbors": neighbors}


@tool
@traced_tool("draft_retention_email", prompt_version=EMAIL_PROMPT_VERSION)
def draft_retention_email(
    customer_id: str, strategy_summary: str, recommended_items: List[str], discount_pct: int
) -> dict:
    """Draft retention email body with OpenAI-compatible chat model."""
    llm = ChatOpenAI(
        model=OPENAI_FAST_MODEL,
        temperature=0.2,
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=OPENAI_BASE_URL,
        timeout=LLM_TIMEOUT_SECONDS,
    )
    prompt = (
        f"{EMAIL_PROMPT}\n\n"
        f"Customer ID: {customer_id}\n"
        f"Strategy: {strategy_summary}\n"
        f"Recommended items: {', '.join(recommended_items[:5])}\n"
        f"Discount cap: {discount_pct}%\n"
    )
    res = _invoke_llm_with_retry(llm, prompt)
    usage = extract_openai_usage(res)
    trace = {
        **usage,
        "cost_usd": estimate_cost_usd(usage["tokens_in"], usage["tokens_out"]),
        "prompt_version": EMAIL_PROMPT_VERSION,
    }
    text = res.content if isinstance(res.content, str) else str(res.content)
    try:
        payload = json.loads(text)
        if "subject" in payload and "body" in payload:
            payload["__trace"] = trace
            return payload
    except Exception:
        pass
    safe_subject = f"Recommended picks for customer {customer_id}"
    return {"subject": safe_subject, "body": text, "__trace": trace}


@tool("log_intervention")
@traced_tool("log_intervention")
def log_intervention_tool(
    customer_id: str, strategy: str, recommendations: List[Dict], cited_doc_ids: List[str]
) -> dict:
    """Persist a completed intervention into SQLite."""
    if _CURRENT_RUN_ID is None:
        return {"error": "missing_run_context"}
    intervention_id = log_intervention(
        customer_id=str(customer_id),
        run_id=_CURRENT_RUN_ID,
        strategy=strategy,
        recommendations=recommendations,
        cited_doc_ids=cited_doc_ids,
    )
    return {"intervention_id": intervention_id}


def init_tooling() -> None:
    init_db()


def get_known_item_codes() -> List[str]:
    _ensure_item_retrieval()
    return list(_item_vocab or [])


ALL_TOOLS = [
    get_churn_score,
    get_purchase_history,
    retrieve_similar_items,
    retrieve_playbook,
    find_similar_customers,
    draft_retention_email,
    log_intervention_tool,
]
