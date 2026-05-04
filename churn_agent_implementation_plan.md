# Churn Prevention Agent — Revised 16-Hour Implementation Plan (No Mocks)

**Stack:** Python · LangGraph · Claude (Anthropic) · NeMo Guardrails · FAISS · sentence-transformers · SQLite · Gradio · FastAPI · Docker · GCP Cloud Run
**Dataset:** Online Retail II (Kaggle) + custom retention playbook corpus
**Deadline:** 16 hours of focused work

---

## Guiding Principles

1. **Agent is the spine, ML models are tools.** Reverse the original "ML pipeline with LLM bolted on" structure.
2. **No mocks, no hardcoded data.** Every component runs against real artifacts from the moment it exists. The *only* hand-authored content is the knowledge base corpus (which is real domain content, not fake test fixtures). Eval numbers, recommendations, traces, plots — all computed from actual runs against actual data.
3. **Build in real-eval-able slices.** A vertical slice (data → one tool → agent → eval → UI line) is more valuable than a horizontal slice (all tools but no eval). Always have a runnable system, even if it only knows one tool.
4. **Reallocate time toward heavyweight rubric rows.** Architecture (15 pts), Evaluation (15 pts), RAG (10 pts), Observability (10 pts) get the most hours.

---

## Time Allocation Summary

| Hours | Phase | Rubric Rows Targeted |
|------:|-------|----------------------|
| 0.0–1.5 | Foundations + Knowledge Base Authoring | 1, 4 |
| 1.5–3.0 | Data Pipeline + Real Churn Model + Golden Set | (baseline) |
| 3.0–4.0 | Item2Vec + Dual FAISS Indices | 4 |
| 4.0–7.0 | Agent Architecture (real tools, real loop) | **2**, 3 |
| 7.0–8.0 | Observability | 5 |
| 8.0–10.0 | Evaluation Suite (real agent, real numbers) | **6** |
| 10.0–11.0 | Guardrails + Reliability | 7 |
| 11.0–13.0 | FastAPI + Gradio (data-driven UI) | 10 |
| 13.0–14.5 | Docker + Cloud Run Deploy | 9 |
| 14.5–16.0 | README + Diagram + Buffer | 1, 9 |

---

## Hour 0.0–1.5 · Foundations + Knowledge Base Authoring

### 0.1 Repo skeleton and environment (15 min)

```
churn-prevention-agent/
├── data/
│   ├── raw/                    # Kaggle download lands here
│   ├── processed/              # rfm_features.csv, sequences.pkl, splits
│   └── knowledge/              # Hand-authored playbook corpus (.md)
├── models/                     # All trained artifacts
├── src/
│   ├── pipeline/               # preprocess, train_churn, train_retrieval, embed_knowledge
│   ├── agent/
│   │   ├── prompts/            # versioned prompt files
│   │   ├── state.py
│   │   ├── tools.py
│   │   ├── nodes.py
│   │   └── graph.py
│   ├── guardrails/
│   ├── observability/
│   ├── api/
│   └── ui/
├── eval/
│   ├── run_eval.py
│   ├── golden_customers.csv    # generated from real test split, not hand-picked
│   └── results/                # all eval outputs as JSON + PNG
├── docker/
├── tests/
└── README.md
```

Create the venv, install `requirements.txt` (use the original plan's pinned versions plus `sentence-transformers==2.7.0`, `tenacity==8.3.0`, `python-frontmatter==1.1.0`, and `langgraph-checkpoint-sqlite==1.0.0`), and verify `python -c "import langgraph, anthropic, faiss, sentence_transformers"` runs clean.

### 0.2 Kaggle download (10 min)

Run the `kaggle datasets download` command from the original plan. Verify the Excel file has ~1M rows. Do not proceed if the file is missing — every later step depends on real data.

### 0.3 Knowledge base authoring (60 min)

This is the **only** content in the project that is hand-written. It's not fake test data — it's the actual domain knowledge the agent will retrieve from. Treat it like writing a real internal playbook.

Each file is a markdown doc with YAML frontmatter:

```markdown
---
doc_id: tactic_winback_email_001
type: tactic
segment: high_value_lapsed
max_discount_pct: 25
channel: email
expected_lift_pct: 12
---

# High-Value Lapsed Customer Win-Back Email

## When to use
Customer has recency > 90 days, monetary > £500 lifetime, frequency >= 5.

## Template structure
- Subject line acknowledges absence without guilt
- Opening references a specific past purchase category
- Offer: 20–25% off curated selection (never below cost)
- ...
```

Write **27 documents** distributed as:

| Type | Count | Examples |
|---|---:|---|
| `tactic` | 9 | win-back email, abandoned cart sequence, reactivation discount ladder, loyalty rewards refresh, "we miss you" SMS, cross-sell follow-up, free shipping incentive, bundle offer, surprise gift |
| `segment_playbook` | 6 | high-value lapsed, one-time buyers, seasonal-only, declining frequency, new but inactive, VIP at-risk |
| `policy` | 6 | max discount per segment, blacklist categories, communication frequency cap, refund policy summary, GDPR contact preferences, channel selection rules |
| `case_study` | 6 | profile + intervention + outcome (illustrative, grounded in the dataset's actual product categories) |

The frontmatter fields drive metadata filtering in the retrieval tool. Be consistent with field names across docs.

### 0.4 Verify dataset is loadable (5 min)

Run a one-off snippet that loads the Excel file and prints `df.shape` and `df["CustomerID"].nunique()`. Sanity check: ~5000 unique customers. If this fails, the downstream pipeline will silently produce garbage.

**Deliverables:** repo skeleton, venv, raw dataset, `data/knowledge/*.md` (27 files).

---

## Hour 1.5–3.0 · Data Pipeline + Real Churn Model + Golden Set

### 1.1 `src/pipeline/preprocess.py` (30 min)

Use the original plan's implementation. Outputs:
- `data/processed/rfm_features.csv` — one row per CustomerID with recency, frequency, monetary, avg_order_value, unique_products, avg_basket_size, churned label.
- `data/processed/purchase_sequences.pkl` — CustomerID → ordered list of StockCodes.

Apply the time-based train/test split (transactions before 2011-09-01 = train, after = test). Save as `rfm_train.csv` and `rfm_test.csv`. Print the actual churn rate — it should be in the 25–35% range; if it's outside that, your churn-day threshold is off.

### 1.2 `src/pipeline/train_churn.py` (45 min)

Use the original XGBoost config with SMOTE. Target AUC > 0.80 on the held-out test split. Save:
- `models/churn_model.pkl` — dict with `{"model", "scaler", "features"}`.
- `eval/results/ml_metrics.json` — written *immediately* during training: `{"auc_roc": ..., "f1": ..., "precision": ..., "recall": ..., "trained_at": ISO8601}`.

Writing metrics to JSON now means the eval dashboard reads real numbers from day one — no placeholder phase.

### 1.3 Generate the golden customer set programmatically (15 min)

**No hand-picking.** Write `eval/build_golden_set.py` that:
1. Loads `rfm_test.csv` and the trained churn model.
2. Predicts churn probability for every test customer.
3. Stratified-samples 30 customers: 10 with score > 0.7, 10 with score 0.4–0.7, 10 with score < 0.4.
4. Filters to customers with at least 5 items in their purchase history (so retrieval has something to work with).
5. Writes `eval/golden_customers.csv` with columns `customer_id, true_churn_label, predicted_score, risk_band`.

Run it once. The CSV is committed to the repo as a fixed eval set, but it was *generated from real data*, not hand-written.

**Deliverables:** processed CSVs, `churn_model.pkl`, `ml_metrics.json`, `golden_customers.csv`.

---

## Hour 3.0–4.0 · Item2Vec + Dual FAISS Indices

### 2.1 Item2Vec + item FAISS (30 min)

Use the original plan's `train_retrieval.py`. Outputs:
- `models/item2vec.model`
- `models/faiss_index.bin`
- `models/faiss_vocab.pkl`

Verify by running a quick top-5 query for a real StockCode from the training set and printing the neighbors. They should look semantically related (e.g., a query for a tea cup returns saucers and teapots).

### 2.2 Playbook embeddings + playbook FAISS (30 min)

Write `src/pipeline/embed_knowledge.py`:

```python
from sentence_transformers import SentenceTransformer
import faiss, glob, frontmatter, numpy as np, joblib

model = SentenceTransformer("all-MiniLM-L6-v2")
docs = []
for path in sorted(glob.glob("data/knowledge/*.md")):
    post = frontmatter.load(path)
    docs.append({
        "doc_id": post["doc_id"],
        "type": post["type"],
        "segment": post.get("segment"),
        "max_discount_pct": post.get("max_discount_pct"),
        "text": post.content,
    })

vectors = model.encode([d["text"] for d in docs], normalize_embeddings=True).astype("float32")
index = faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)
faiss.write_index(index, "models/playbook_index.bin")
joblib.dump(docs, "models/playbook_meta.pkl")
```

Verify by querying with a real natural-language string ("how do I re-engage a high-value lapsed customer?") and printing the top-3 doc_ids. They should be relevant.

**Deliverables:** four model artifacts, two verification print-outs.

---

## Hour 4.0–7.0 · Agent Architecture (real tools, real loop)

This is the heaviest block. Build vertically: get one tool calling Claude end-to-end, *then* add the rest. Every tool implementation is real — no stubs, no `pass`, no `return {"mock": True}`.

### 3.1 `src/agent/state.py` (15 min)

```python
from typing import TypedDict, Optional, List, Dict
from operator import add
from typing_extensions import Annotated

class AgentState(TypedDict):
    customer_id: str
    messages: Annotated[List, add]              # accumulating LLM messages
    tool_call_count: int                        # incremented per tool call
    previous_interventions: List[Dict]          # loaded from SQLite at init
    final_recommendations: Optional[List[Dict]]
    retention_strategy: Optional[str]
    cited_doc_ids: List[str]                    # which playbook docs were retrieved
    error: Optional[str]
```

The `messages` field is what enables the tool-choice loop — Claude reads the full message history at each step and decides what to do next.

### 3.2 SQLite schema + checkpointer (20 min)

Create `src/observability/db.py` that initializes `agent.db` with three tables:

```sql
CREATE TABLE IF NOT EXISTS interventions (
    intervention_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    strategy TEXT,
    recommendations_json TEXT,
    cited_doc_ids TEXT,
    created_at TEXT NOT NULL
);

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

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    status TEXT,                  -- 'running' | 'completed' | 'error' | 'capped'
    total_tool_calls INTEGER,
    total_cost_usd REAL,
    final_state_json TEXT
);
```

Wire LangGraph's `SqliteSaver`:

```python
from langgraph.checkpoint.sqlite import SqliteSaver
checkpointer = SqliteSaver.from_conn_string("agent.db")
```

The checkpointer uses its own internal tables — it coexists with these custom ones in the same file.

### 3.3 Implement all 7 tools — real, end to end (90 min)

Each tool is a `@tool`-decorated function that runs against real artifacts. No stubs.

**Tool 1 — `get_churn_score(customer_id: str)`**
Loads from `_rfm_df` and `_churn_artifacts` (the original plan's implementation). Returns score, risk band, and the underlying RFM stats. Raises a structured error dict if the customer is not in the dataset.

**Tool 2 — `get_purchase_history(customer_id: str)`**
Loads from `_sequences`. Returns the last 20 items. If fewer than 5 items, returns the full history with a `sparse: True` flag so the agent can reason about it.

**Tool 3 — `retrieve_similar_items(item_codes: List[str], top_k: int = 20)`**
The original plan's implementation, unchanged. Returns top-K with similarity scores from the real FAISS index.

**Tool 4 — `retrieve_playbook(query: str, segment: Optional[str] = None, doc_type: Optional[str] = None, top_k: int = 3)`**
Real RAG. Embeds the query with `all-MiniLM-L6-v2`, searches `playbook_index.bin`, applies metadata filters, returns top-K docs with their full text and metadata. The agent will use this when deciding strategy.

```python
@tool
def retrieve_playbook(query: str, segment: str = None, doc_type: str = None, top_k: int = 3) -> dict:
    """Retrieve relevant retention playbook documents. Filter by segment or doc_type if specified."""
    q_vec = _st_model.encode([query], normalize_embeddings=True).astype("float32")
    scores, idxs = _playbook_index.search(q_vec, top_k * 4)  # over-fetch for filtering
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        doc = _playbook_meta[idx]
        if segment and doc.get("segment") != segment: continue
        if doc_type and doc["type"] != doc_type: continue
        results.append({"doc_id": doc["doc_id"], "type": doc["type"],
                        "segment": doc.get("segment"), "text": doc["text"][:1500],
                        "score": float(score)})
        if len(results) >= top_k: break
    return {"docs": results}
```

**Tool 5 — `find_similar_customers(customer_id: str, top_k: int = 5)`**
Real KNN over RFM vectors. Builds a one-time scikit-learn `NearestNeighbors` index over scaled RFM features, queries for K neighbors of the input customer, then joins with the `interventions` SQLite table to return what was previously tried for those neighbors. If no prior interventions exist (cold start), returns the neighbors without intervention history — that's a real signal, not a mock.

**Tool 6 — `draft_retention_email(customer_id: str, strategy_summary: str, recommended_items: List[str], discount_pct: int)`**
Calls Claude (cheap model, e.g., Haiku) with the customer's profile and the chosen strategy. Returns `{"subject": ..., "body": ...}`. This is a real LLM call producing a real draft — not a template fill-in.

**Tool 7 — `log_intervention(customer_id: str, strategy: str, recommendations: List[Dict], cited_doc_ids: List[str])`**
Inserts a real row into the `interventions` table. Returns the `intervention_id`. This row is what `find_similar_customers` will surface for future runs — the system genuinely learns from itself across runs.

**Verification step (10 min):** before moving on, write a 30-line script `tests/smoke_tools.py` that calls each of the 7 tools with a real customer ID from `golden_customers.csv` and prints the output. All 7 must succeed against real data. Do not proceed to the agent loop until they do.

### 3.4 `src/agent/nodes.py` — the real tool-choice loop (45 min)

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage
from .tools import ALL_TOOLS  # list of the 7 @tool functions
from .state import AgentState
from pathlib import Path

SYSTEM_PROMPT = Path("src/agent/prompts/system_v1.md").read_text()
MAX_TOOL_CALLS = 8

llm = ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0)
llm_with_tools = llm.bind_tools(ALL_TOOLS)

def init_node(state: AgentState) -> dict:
    """Load prior interventions for this customer from SQLite."""
    prior = load_interventions(state["customer_id"])  # real DB read
    return {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Analyze customer {state['customer_id']} and produce a retention strategy. "
                                 f"Prior interventions on record: {len(prior)}.")
        ],
        "previous_interventions": prior,
        "tool_call_count": 0,
        "cited_doc_ids": [],
    }

def agent_node(state: AgentState) -> dict:
    """Claude decides what to do next."""
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

def should_continue(state: AgentState) -> str:
    last = state["messages"][-1]
    if state["tool_call_count"] >= MAX_TOOL_CALLS:
        return "finalize"  # cap hit — force closure
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return "finalize"

def finalize_node(state: AgentState) -> dict:
    """Parse the agent's final message into structured output and persist."""
    final_msg = state["messages"][-1].content
    parsed = parse_final_output(final_msg)  # real JSON extractor
    log_intervention_internal(state["customer_id"], parsed)  # writes to SQLite
    return {
        "final_recommendations": parsed["recommendations"],
        "retention_strategy": parsed["strategy"],
        "cited_doc_ids": parsed["cited_doc_ids"],
    }
```

The system prompt in `src/agent/prompts/system_v1.md` describes the agent's role, lists the 7 tools, and explicitly instructs it to (a) cite playbook doc_ids in the final strategy, (b) finish with a single JSON block containing `recommendations`, `strategy`, and `cited_doc_ids`. This makes `parse_final_output` a real JSON extractor, not a guess.

### 3.5 `src/agent/graph.py` — wire the loop (30 min)

```python
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.sqlite import SqliteSaver
from .tools import ALL_TOOLS
from .nodes import init_node, agent_node, finalize_node, should_continue
from .state import AgentState

def counting_tool_node(state: AgentState) -> dict:
    """Wrap ToolNode to also increment tool_call_count and persist tool_calls rows."""
    base = ToolNode(ALL_TOOLS)
    out = base.invoke(state)
    return {**out, "tool_call_count": state["tool_call_count"] + 1}

builder = StateGraph(AgentState)
builder.add_node("init", init_node)
builder.add_node("agent", agent_node)
builder.add_node("tools", counting_tool_node)
builder.add_node("finalize", finalize_node)

builder.set_entry_point("init")
builder.add_edge("init", "agent")
builder.add_conditional_edges("agent", should_continue, {"tools": "tools", "finalize": "finalize"})
builder.add_edge("tools", "agent")
builder.add_edge("finalize", END)

checkpointer = SqliteSaver.from_conn_string("agent.db")
agent_graph = builder.compile(checkpointer=checkpointer)
```

### 3.6 End-to-end smoke test on real customers (10 min)

Write `tests/smoke_agent.py` that runs `agent_graph.invoke(...)` on three real customer IDs from `golden_customers.csv` (one per risk band). Print the trace, recommendations, strategy, and cited doc_ids. All three must complete without errors and produce non-empty outputs against real data.

**Deliverables:** 7 working tools, real agent loop, `agent.db` with real intervention rows, smoke test passing on real customers.

---

## Hour 7.0–8.0 · Observability

### 4.1 LangSmith wiring + verification (15 min)

Set the env vars, then re-run the smoke test from 3.6. Log into LangSmith and confirm runs appear with full message and tool-call traces. If they don't, fix the wiring now — every later eval run depends on this.

### 4.2 `@traced` decorator + `tool_calls` table writes (30 min)

Write `src/observability/tracing.py`:

```python
import time, uuid, json
from datetime import datetime

PRICE_INPUT_PER_1M = 3.00   # claude-sonnet-4 input pricing — verify current rate
PRICE_OUTPUT_PER_1M = 15.00

def traced(tool_name: str):
    def decorator(fn):
        def wrapper(*args, **kwargs):
            t0 = time.time()
            try:
                result = fn(*args, **kwargs)
                latency = int((time.time() - t0) * 1000)
                insert_tool_call_row(tool_name=tool_name, input_=kwargs,
                                     output=result, latency_ms=latency)
                return result
            except Exception as e:
                latency = int((time.time() - t0) * 1000)
                insert_tool_call_row(tool_name=tool_name, input_=kwargs,
                                     output={"error": str(e)}, latency_ms=latency)
                raise
        return wrapper
    return decorator
```

Apply `@traced("get_churn_score")` etc. on each tool. Token counts and cost come from the LLM response object for tools that call Claude (`draft_retention_email`); for non-LLM tools they're 0.

Re-run the smoke test. Confirm `tool_calls` table has real rows with non-zero `latency_ms`.

### 4.3 Versioned prompts (15 min)

Move every prompt string out of Python code and into `src/agent/prompts/`:

```
src/agent/prompts/
├── system_v1.md
├── email_drafter_v1.md
└── final_output_v1.md
```

Each file starts with a `<!-- VERSION: 1.0.0 -->` HTML comment. A `load_prompt(name)` helper reads the file and parses out the version into a module-level constant. Pass the version string into `insert_tool_call_row` so every row records which prompt produced it.

**Deliverables:** real LangSmith traces, `tool_calls` table populated from real runs, versioned prompt files.

---

## Hour 8.0–10.0 · Evaluation Suite (real agent, real numbers)

Every number in this section is computed from real agent runs. Nothing is stubbed.

### 5.1 ML eval (15 min)

`eval/run_ml_eval.py` — already produced `ml_metrics.json` during training in step 1.2. Add ROC curve PNG generation and Recall@K computation. Output:
- `eval/results/ml_metrics.json` (overwrite with full results)
- `eval/results/roc_curve.png`
- `eval/results/recall_at_k.json`

### 5.2 Agent task-level eval against the real agent (45 min)

`eval/run_agent_eval.py`:

```python
import json, pandas as pd
from src.agent.graph import agent_graph

VOCAB = set(joblib.load("models/faiss_vocab.pkl"))
golden = pd.read_csv("eval/golden_customers.csv")
results = []

for _, row in golden.iterrows():
    cid = str(row["customer_id"])
    config = {"configurable": {"thread_id": f"eval-{cid}"}}
    try:
        out = agent_graph.invoke({"customer_id": cid}, config=config)
        recs = out.get("final_recommendations") or []
        checks = {
            "produced_recommendations": len(recs) >= 3,
            "produced_strategy": len(out.get("retention_strategy") or "") > 50,
            "recommendations_valid": all(r["item_code"] in VOCAB for r in recs),
            "tool_calls_under_cap": out.get("tool_call_count", 99) <= 8,
            "no_error": out.get("error") is None,
            "strategy_cites_playbook": len(out.get("cited_doc_ids") or []) >= 1,
        }
    except Exception as e:
        checks = {k: False for k in [
            "produced_recommendations","produced_strategy","recommendations_valid",
            "tool_calls_under_cap","no_error","strategy_cites_playbook"]}
        checks["exception"] = str(e)
    results.append({"customer_id": cid, "risk_band": row["risk_band"], **checks})

pd.DataFrame(results).to_csv("eval/results/agent_task_eval.csv", index=False)
agg = {k: float(sum(bool(r.get(k)) for r in results) / len(results))
       for k in ["produced_recommendations","produced_strategy","recommendations_valid",
                 "tool_calls_under_cap","no_error","strategy_cites_playbook"]}
json.dump(agg, open("eval/results/agent_task_eval.json","w"), indent=2)
```

This runs the **real agent** against **real customers** and writes **real pass rates**.

### 5.3 LLM-as-judge eval (45 min)

`eval/run_llm_judge.py`. Use Claude Haiku as the judge. The prompt:

```
You are evaluating a retention strategy produced by an automated agent.

CUSTOMER CONTEXT:
{rfm_features}

RETRIEVED PLAYBOOK DOCS:
{cited_docs_full_text}

AGENT STRATEGY:
{strategy}

AGENT RECOMMENDATIONS:
{recommendations}

Score 1–5 on each axis. Return strict JSON only.
- relevance: do recommendations match the customer's purchase history?
- grounding: is the strategy supported by the cited playbook docs?
- policy_compliance: does it stay within stated discount limits in the playbook?
- reasoning_quality: is the chain coherent given the customer profile?

{"relevance": int, "grounding": int, "policy_compliance": int, "reasoning_quality": int, "notes": str}
```

For each golden customer, load the agent's real output (from step 5.2 — re-read from SQLite via `run_id`), load the cited docs' real text from the knowledge base, send to Haiku, parse JSON, save. Output: `eval/results/llm_judge.json` with per-customer scores and aggregate means.

### 5.4 Real popularity baseline + comparison (15 min)

`eval/run_baseline.py`. Implements a top-5 popularity recommender from real training data:

```python
top_items = (df_train.groupby("StockCode")["Quantity"].sum()
             .sort_values(ascending=False).head(5).index.tolist())
```

For each golden customer, produce a baseline output `{"recommendations": [{"item_code": x, "reason": "popular"} for x in top_items], "strategy": "Send top-selling items with 10% discount."}`. Run the LLM judge on baseline outputs the same way as the agent. Save `eval/results/baseline_judge.json`.

### 5.5 Comparison chart

`eval/plot_comparison.py` reads `llm_judge.json` and `baseline_judge.json` and produces `eval/results/agent_vs_baseline.png` — a paired bar chart on the four axes. Real numbers, no placeholders.

**Deliverables:** five JSON files in `eval/results/`, three PNGs, all generated from real agent runs.

---

## Hour 10.0–11.0 · Guardrails + Reliability Hardening

### 6.1 NeMo Guardrails — real input/output rails (30 min)

Replace the substring jailbreak rail with NeMo's `self check input` flow (uses Claude to judge inputs). Implement the two referenced-but-missing actions:

```python
# src/guardrails/actions.py
import re
def check_customer_id_format(customer_id: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9]{4,8}", customer_id))

def check_extreme_discount(text: str) -> bool:
    return any(int(m) > 25 for m in re.findall(r"(\d+)\s*%", text))
```

Wire these into the colang flows. Test each rail by running the agent with a deliberately bad input and confirming the rail fires.

### 6.2 Retries + timeouts (30 min)

Wrap every `llm.invoke` call site with `tenacity` exponential backoff:

```python
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import anthropic

@retry(stop=stop_after_attempt(3),
       wait=wait_exponential(multiplier=1, min=1, max=8),
       retry=retry_if_exception_type((anthropic.APIError, anthropic.RateLimitError)))
def safe_invoke(messages):
    return llm_with_tools.invoke(messages)
```

Add a 30-second wall-clock timeout per tool invocation using `concurrent.futures`. Replace any silent fallback in the finalize node with a logged warning written to the `runs` table's `status='error'` row.

**Deliverables:** working guardrails with both input and output rails firing on test inputs, retries verified by simulating an API error.

---

## Hour 11.0–13.0 · FastAPI + Gradio (data-driven UI)

The UI rule: **every number, table, and plot in the UI is read from a real file or a real DB query at request time.** No hardcoded arrays anywhere in `app.py`.

### 7.1 FastAPI (30 min)

Endpoints:
- `GET /health` — actually verifies model artifacts are loaded by attempting a dummy prediction on a known customer ID. Returns 503 on failure.
- `POST /predict` — runs the real agent.
- `POST /batch` — uses `asyncio.gather` to run up to 50 customers concurrently.
- `GET /runs/{run_id}` — pulls real trace + tool calls from SQLite for the UI to render.
- `GET /eval/summary` — reads the JSON files in `eval/results/` and returns them as a single summary object.

### 7.2 Gradio Tab 1 — "Meet the Customer" (45 min)

User picks a customer ID (dropdown populated from `golden_customers.csv`). On submit:

1. Calls `POST /predict` — real agent run.
2. Calls `GET /runs/{run_id}` — pulls the tool-call trace.
3. Renders a vertical timeline: each tool call is a row showing tool name, latency, tokens, cost, and a click-to-expand view of its real input/output JSON.
4. Strategy panel: displays `retention_strategy` text. Cited `doc_id`s are rendered as clickable links that open the actual markdown file from `data/knowledge/`.
5. Recommendations panel: dataframe of `final_recommendations`.
6. Drafted email panel: shows the real email returned by `draft_retention_email` (already in the trace).

### 7.3 Gradio Tab 2 — Batch (15 min)

CSV upload → `POST /batch` → render results. No changes from the original plan except verifying it actually uses `asyncio.gather` server-side.

### 7.4 Gradio Tab 3 — Eval Dashboard (30 min)

Reads from `GET /eval/summary` and renders:

- ML metrics card (AUC, F1) — from `ml_metrics.json`.
- Agent task pass-rate bar chart — from `agent_task_eval.json`.
- LLM-judge radar chart — from `llm_judge.json`.
- Agent vs. baseline paired-bar chart — load `agent_vs_baseline.png` directly.

If a JSON file is missing, the UI shows "Eval not yet run — execute `python -m eval.run_eval`." It does **not** fall back to a placeholder.

**Deliverables:** working API with five endpoints, three Gradio tabs all driven by real data.

---

## Hour 13.0–14.5 · Docker + Cloud Run Deploy

### 8.1 Dockerfile (20 min)

Use the original plan's Dockerfile with one change: copy `data/knowledge/` and `eval/results/` into the image alongside `models/` so the deployed service has the playbook corpus and eval artifacts available.

### 8.2 Cloud Run with Secret Manager (45 min)

```bash
# 1. Store the API key once
echo -n "$ANTHROPIC_API_KEY" | gcloud secrets create anthropic-key --data-file=-

# 2. Build and push
gcloud builds submit --tag gcr.io/$PROJECT/churn-agent

# 3. Deploy with secrets, not env vars
gcloud run deploy churn-agent \
  --image gcr.io/$PROJECT/churn-agent \
  --region us-central1 \
  --allow-unauthenticated \
  --port 7860 \
  --set-secrets ANTHROPIC_API_KEY=anthropic-key:latest \
  --memory 2Gi \
  --cpu 2 \
  --max-instances 3
```

Hit `/health` against the live URL. It must return 200 with a real model verification, not a stub.

### 8.3 Smoke test against deployed service (25 min)

Run a curl against `/predict` for one of the golden customers. Confirm a real agent run completes end-to-end on Cloud Run.

**Deliverables:** live URL, health check passing, one real prediction completed in production.

---

## Hour 14.5–16.0 · README + Diagram + Buffer

### 9.1 README.md (45 min)

Required sections, every one populated with real data:

1. **Problem statement** (1 paragraph).
2. **Architecture diagram** — Mermaid block showing data → models → tools → agent loop → API → UI.
3. **How to run** — `docker compose up` + the live Cloud Run URL.
4. **Eval results table** — paste the actual numbers from `eval/results/*.json`.
5. **Example trace** — paste a real (sanitized) tool-call trace from `agent.db`.
6. **Limitations and future work** — explicit list of what's missing (LLM response cache, model registry, drift monitoring, A/B harness, human-in-the-loop approval). This earns more credit than pretending those exist.
7. **Screenshot** of Tab 1 with a real customer's output.

### 9.2 Architecture diagram (15 min)

Embed in the README as a Mermaid block. GitHub renders it natively.

### 9.3 Buffer — 30 min minimum

Reserved for the thing that breaks. Likely candidates:
- Cloud Run cold start exceeding 30s on first request.
- A guardrail flow blocking valid agent outputs.
- LLM judge running out of token budget mid-eval (mitigate by checkpointing partial results).
- A tool call hitting the 30s timeout under real Claude latency.

**Deliverables:** complete README, Mermaid diagram, screenshot, buffer used or banked.

---

## Build Order (no mocks — vertical slicing on real components)

The original "mock first" advice is replaced by **incremental real wiring**:

1. **Hours 0–4: foundations.** Real data, real model, real indices. Nothing here is mockable anyway.
2. **Hour 4.0–4.5: agent skeleton with one real tool.** Wire the loop with only `get_churn_score` registered. Run on a real customer. Confirm the loop terminates correctly. This is the smallest real end-to-end slice.
3. **Hour 4.5–6.5: add the other six tools incrementally.** After each tool is added, re-run the smoke test on a real customer. The agent gets visibly smarter at each step.
4. **Hour 6.5–7.0: smoke test on three real customers, one per risk band.** All three must pass before moving on.
5. **Hour 7.0–8.0: observability — instrument what's already running.**
6. **Hour 8.0–10.0: eval — point it at the real agent.** Eval is what catches regressions when you change prompts in Hour 10–11.
7. **Hour 10.0+: harden, ship, demo.**

If something in Hour 4–7 takes longer than budgeted, the eval suite can still run against a partially-functional agent (e.g., 4 tools instead of 7). **Always have a runnable system.** Never have a half-built tool blocking a smoke test — finish each tool fully before starting the next.

---

## What This Plan Sacrifices (unchanged)

- **Performance optimization (criterion 8, 5 pts):** no LLM cache, no semantic cache, no batched inference. Accept ~3/5.
- **Full production tooling (criterion 9):** no model registry, no drift monitoring, no A/B harness. Docker + Cloud Run + Secret Manager + real health check is enough for ~7/10.
- **Heavy guardrails work:** 1 hour, not 2. NeMo's built-ins do most of the work.

---

## Expected Score Shift

| Criterion | Weight | Original | Revised |
|---|---:|---:|---:|
| 1. Problem & System Design | 10 | 6 | 8 |
| 2. Agent Architecture | 15 | 7 | 13 |
| 3. Tooling | 10 | 6 | 9 |
| 4. RAG | 10 | 4 | 9 |
| 5. Observability | 10 | 3 | 8 |
| 6. Evaluation | 15 | 5 | 13 |
| 7. Reliability | 10 | 5 | 8 |
| 8. Performance | 5 | 2 | 3 |
| 9. Production | 10 | 6 | 7 |
| 10. Demo | 5 | 3 | 5 |
| **Total** | **100** | **~47** | **~83** |

---

*Revised plan v2 — no mocks, no hardcoded data outside the knowledge corpus. Every metric, recommendation, and trace is computed from real data on real artifacts.*
