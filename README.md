# Churn Prevention Agent

Retention copilot for e-commerce churn prevention. The system combines a churn model, retrieval over a retention playbook, and a LangGraph agent that generates grounded interventions and recommendations for real customers from the Online Retail II dataset.

## Current Status

- Completed phases: 0 to 5 (foundations, data/model, retrieval, agent loop, local observability, evaluation).
- Mostly done phases: 6 to 7 (guardrails/reliability, FastAPI backend, Gradio scaffold).
- In progress phases: 8 to 9 (deployment execution and final packaging polish).

## Architecture

```mermaid
flowchart LR
  subgraph Data[Data + Feature Layer]
    A[Online Retail II Raw Data] --> B[preprocess.py]
    B --> C[rfm_features.csv]
    B --> D[purchase_sequences.pkl]
  end

  subgraph Models[Model + Retrieval Artifacts]
    C --> E[churn_model.pkl XGBoost]
    D --> F[item2vec.model]
    F --> G[item FAISS index]
    H[data/knowledge/*.md] --> I[playbook embeddings]
    I --> J[playbook FAISS index]
  end

  subgraph Agent[LangGraph Agent Runtime]
    K[system prompt + tool loop] --> L[get_churn_score]
    K --> M[get_purchase_history]
    K --> N[retrieve_playbook]
    K --> O[retrieve_similar_items]
    K --> P[draft_retention_email]
    K --> Q[final schema + guardrails]
  end

  E --> L
  C --> M
  G --> O
  J --> N

  subgraph Obs[Observability]
    R[(agent.db runs/tool_calls/interventions)]
    S[LangSmith traces]
  end

  K <--> R
  K -. tracing .-> S

  subgraph Serving[Serving + UX]
    T[FastAPI /predict /batch /runs /eval/summary]
    U[Gradio UI dashboard]
    V[Eval suite + charts]
  end

  Q --> T
  T --> U
  T --> V
```

## Runtime Sequence

```mermaid
sequenceDiagram
  participant UI as Gradio UI
  participant API as FastAPI
  participant G as LangGraph Agent
  participant DB as SQLite
  participant LLM as OpenAI-compatible LLM

  UI->>API: POST /predict(customer_id)
  API->>G: agent_graph.invoke()
  G->>DB: create run(status=running)
  G->>G: call tools (churn/history/playbook/items)
  G->>LLM: draft_retention_email
  G->>G: finalize + schema validation + guardrails
  G->>DB: persist tool_calls + final_state
  API-->>UI: strategy + recommendations + draft_email + run_id
  UI->>API: GET /runs/{run_id}
  API-->>UI: trace rows (tool name, latency, tokens, cost)
```

## Key Components

- `src/pipeline`: preprocessing, churn training, retrieval/index training.
- `src/agent`: state, tools, nodes, graph, prompts, schema and error taxonomy.
- `src/guardrails`: input/output policy checks with NeMo-compatible scaffolding.
- `src/observability`: sqlite persistence, tracing helpers, LangSmith verifier.
- `src/api`: prediction, batch, run details, eval summary endpoints.
- `src/ui`: Gradio 3-tab scaffold (single customer, batch, eval dashboard).

## API Endpoints

- `GET /health`: artifact-backed health probe (`get_churn_score` on a known ID).
- `POST /predict`: run one customer end-to-end.
- `POST /batch`: run up to 50 customers concurrently.
- `GET /runs/{run_id}`: run metadata + tool trace from SQLite.
- `GET /eval/summary`: aggregate of `eval/results/*.json` and image paths.
- `POST /v1/retention/analyze`: compatibility alias to `/predict`.

## Evaluation Snapshot (Real Results)

### ML Metrics (`eval/results/ml_metrics.json`)

- AUC-ROC: `0.8210`
- F1: `0.8257`
- Precision: `0.7782`
- Recall: `0.8795`
- Recall@5/10/20: `0.0766 / 0.1510 / 0.2940`

### Agent Task Pass Rates (`eval/results/agent_task_eval.json`)

- produced_recommendations: `0.2667`
- produced_strategy: `0.2667`
- recommendations_valid: `0.7333`
- tool_calls_under_cap: `1.0000`
- no_error: `0.2667`
- strategy_cites_playbook: `0.2000`

### LLM-Judge Means (Agent vs Baseline)

- Agent: relevance `1.47`, grounding `1.87`, policy `3.33`, reasoning `1.67`
- Baseline: relevance `2.80`, grounding `1.53`, policy `4.73`, reasoning `2.20`

## Example Trace (SQLite)

Sample completed run from `agent.db`:

- `run_id`: `1f247bfb-d8b2-4a07-8163-f81d3391c762`
- `customer_id`: `17817`
- `status`: `completed`
- `total_tool_calls`: `7`

First-pass tool trace summary:

- `get_churn_score` latency `59ms`
- `retrieve_playbook` latency `4430ms`
- `draft_retention_email` latency `7422ms`, tokens `121 in / 128 out`

## Local Runbook

### 1) Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Run API

```bash
PYTHONPYCACHEPREFIX=.pycache .venv/bin/python -m uvicorn src.api.app:app --host 127.0.0.1 --port 7861
```

Quick checks:

```bash
curl http://127.0.0.1:7861/health
curl http://127.0.0.1:7861/eval/summary
curl -X POST http://127.0.0.1:7861/predict -H "Content-Type: application/json" -d '{"customer_id":"14833"}'
```

### 3) Run UI

```bash
PYTHONPYCACHEPREFIX=.pycache .venv/bin/python -m src.ui.app
```

### 4) Tests

```bash
PYTHONPYCACHEPREFIX=.pycache .venv/bin/python -m unittest tests/test_api.py -v
PYTHONPYCACHEPREFIX=.pycache .venv/bin/python -m unittest tests/test_guardrails.py -v
PYTHONPYCACHEPREFIX=.pycache .venv/bin/python -m unittest tests/test_agent_guardrails_integration.py -v
```

## Deployment Scaffolding

- Docker runtime: `Dockerfile`
- Cloud Run helper: `docker/cloud_run_deploy.sh`
- Deployment notes: `docker/README.md`

## 5-Minute Demo Script

1. Start API:

```bash
PYTHONPYCACHEPREFIX=.pycache .venv/bin/python -m uvicorn src.api.app:app --host 127.0.0.1 --port 7861
```

2. Start UI (new terminal):

```bash
GRADIO_SERVER_NAME=127.0.0.1 GRADIO_SERVER_PORT=7862 PYTHONPYCACHEPREFIX=.pycache .venv/bin/python -m src.ui.app
```

3. In **Meet the Customer** tab:
   - pick customer `14833`
   - click **Run Prediction**
   - show run cards, strategy, recommendations table, email draft, and tool trace table

4. In **Batch** tab:
   - enter comma-separated customer IDs (e.g. `14833,15019,15244`)
   - click **Run Batch**
   - show success/error counts and row-level outputs table

5. In **Eval Dashboard** tab:
   - click **Refresh Eval Summary**
   - show KPI cards + agent-vs-baseline table + raw metrics JSON

## Remaining Work

- LangSmith verification in real environment:
  - `python -m src.observability.verify_langsmith --customer-id 14833`
- Full NeMo runtime verification with external rails enabled.
- Execute live Cloud Run deploy and run remote smoke test.
- Add screenshot and final demo notes.

## Limitations / Future Work

- No semantic or response cache yet.
- No model registry, drift monitor, or automated retraining loop.
- No A/B harness for intervention strategy variants.
- No human-in-the-loop approval gate before customer-facing actions.
