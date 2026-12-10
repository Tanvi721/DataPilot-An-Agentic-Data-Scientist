# 🧭 DataPilot — Agentic Data Scientist

Upload tables (CSV / Excel / SQLite) and talk to them in plain English. DataPilot writes **safe, self-repairing SQL**,
draws the chart, and, when you ask for a prediction, **trains and compares ML models**, then explains the winner in
business language.

> "Which plan churns the most?" → SQL + bar chart + insight  
> "Predict which customers will churn" → leakage-aware AutoML, leaderboard vs. baseline, top drivers

## Architecture

```mermaid
flowchart LR
  Q[Question] --> R{Route<br/>LLM}
  R -- analytics --> K1[Retrieve context<br/>hybrid RAG]
  K1 --> S[Write SQL] --> X[Validate + run<br/>read-only sandbox]
  X -- error / 0 rows --> P[Repair SQL] --> X
  X -- ok --> M[Summarise + auto-chart]
  R -- predictive --> K2[Retrieve context] --> PL[Plan: table, target] --> ML[AutoML:<br/>CV, holdout, permutation importance] --> EX[Explain]
  R -- dataset_info --> K3[Retrieve context] --> D[Describe]
  R -- out_of_scope --> N[Decline]
```

| Layer | What it does |
|---|---|
| **LangGraph agent** (`app/agent.py`) | Router, retrieval, SQL generation, execute → repair loop, empty-result second look, ML branch, graceful fallbacks |
| **RAG** (`app/knowledge.py`, `app/vectorstore.py`) | Hybrid dense + BM25 retrieval (reciprocal rank fusion) over **schema cards**, **uploaded business glossaries**, and **verified question→SQL examples** that grow when users click 👍 |
| **Safe SQL** (`app/sql_guard.py`, `app/datastore.py`) | Static SELECT-only guard **plus** read-only SQLite connection, authorizer, and query timeout (defence in depth) |
| **ML / DL** (`app/automl.py`, `app/torch_mlp.py`) | Logistic/Ridge, Random Forest, Gradient Boosting, sklearn MLP and a **PyTorch MLP**; CV, naive baseline, holdout metrics, permutation importance, leakage + ID detection, saved pipeline |
| **Privacy** (`app/privacy.py`) | PII (emails, phones, sensitive column names) masked before results reach the UI **or the LLM** |
| **Serving** | FastAPI (`app/api.py`) + Streamlit (`ui/streamlit_app.py`), Docker, GitHub Actions CI |
| **Evaluation** | Execution-accuracy benchmark for text-to-SQL (`scripts/evaluate_sql.py`), MLflow tracking, 70 unit/integration tests |

## Quick start (VS Code)

Requires **Python 3.10 – 3.12**.

```powershell
# 1. create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate

# 2. install (first install is large: PyTorch + sentence-transformers)
pip install -r requirements.txt

# 3. configure the LLM
copy .env.example .env            # macOS/Linux: cp .env.example .env
# open .env and set LLM_API_KEY (OpenRouter by default; OpenAI/Gemini work too)

# 4. run the tests (no API key or internet needed)
python -m pytest

# 5. start the API (terminal 1)
uvicorn app.api:app --reload

# 6. start the UI (terminal 2) and open http://localhost:8501
streamlit run ui/streamlit_app.py
```

In the UI click **Use sample data**, then try:

- `How many customers are in each region?`
- `What is the churn rate for each plan?`
- `Show monthly order revenue`
- `Predict which customers will churn and what drives it`

The first run downloads the embedding model (~90 MB).

### No UI? Use the terminal

```powershell
python -m scripts.ask "What is the churn rate for each plan?"
python -m scripts.ask "Predict which customers will churn"
python -m scripts.train --csv data/sample/customers.csv --target churned   # AutoML only, no LLM needed
python -m scripts.make_sample_data                                         # writes data/sample/*.csv
```

### Docker

```bash
cp .env.example .env   # set LLM_API_KEY
docker compose up --build   # API :8000, UI :8501
```

### Deploy to Render

1. Push this project to its own GitHub repository (do not upload `.env` or `data/workspaces/`).
2. In Render, choose **New → Blueprint**, connect the repository, and deploy its `render.yaml`.
   The Blueprint creates separate API and Streamlit web services and wires the UI to the API.
3. Before adding an `LLM_API_KEY` to the public API service, note that this app does not yet have
   user authentication or request rate limits: anyone who can reach it could consume your
   provider quota. Rotate the key currently in any local `.env`, and set strict usage limits with
   your provider. Add the replacement only in Render's environment settings, never in this repo.
4. Open the `datapilot-ui` service URL. The API health check is available at `/health`.

The Blueprint uses Render's free web-service plan. Free services can sleep when idle, and their
local filesystem is temporary: uploaded workspaces and trained models can be lost when a service
restarts or redeploys. Use an appropriately sized paid service with a persistent disk before
relying on it to retain user data. The embedding model is downloaded on first use.

## Evaluation (put real numbers on your resume)

```powershell
python -m scripts.evaluate_sql
```

Runs 12 questions (counts, group-bys, joins, date logic, rankings) against the sample data, compares the agent's
result with a gold query (execution accuracy), and writes `reports/sql_eval.md` with accuracy, first-attempt
accuracy (no repair needed) and latency. MLflow logs every AutoML run and evaluation: `mlflow ui` then open
http://localhost:5000.

## API

| Method & path | Purpose |
|---|---|
| `POST /workspaces` | Upload CSV/XLSX/SQLite files → creates a workspace, profiles the data, builds the knowledge base |
| `POST /workspaces/sample` | Create the demo workspace |
| `GET /workspaces/{id}` · `GET /workspaces/{id}/preview/{table}` | Schema/profile and row preview |
| `POST /workspaces/{id}/docs` | Add a data dictionary / KPI definitions (TXT, MD, PDF) to the RAG index |
| `POST /workspaces/{id}/ask` | `{question, history}` → answer, SQL, rows, chart spec, ML report, agent trace |
| `POST /workspaces/{id}/feedback` | 👍 stores the verified SQL as a few-shot example; 👎 is only logged |

Interactive docs: http://localhost:8000/docs

## Design decisions worth explaining in interviews

- **Why RAG for text-to-SQL?** Real schemas are big. The agent includes the full schema when it fits, otherwise
  retrieves only relevant column cards, business definitions and previously verified queries.
- **Why a read-only sandbox *and* a SQL validator?** LLM output is untrusted input. Either layer alone can fail.
- **Why a leakage check in AutoML?** The most common data-science failure is a feature that secretly contains the
  answer. Near-perfect-correlation and ID-like columns are dropped and reported.
- **Why a naive baseline?** A model is only meaningful relative to "always predict the majority / the mean".
- **Why mask PII before the LLM call?** Data governance: row values leave your machine for the LLM provider.
- **Why deterministic charts?** Chart choice from result types cannot hallucinate columns.

## Known limitations

- SQLite dialect only (CSV/Excel are loaded into SQLite); connecting live Postgres/MySQL would need a new datastore.
- Ambiguous day-first dates (`01/02/2024`) are parsed month-first.
- Permutation importance shows association, not causation.
- LLM quality drives SQL accuracy; measure your model with `scripts.evaluate_sql`.
- Tested with Python 3.12, pandas 3, scikit-learn 1.9, LangGraph 1.2. Tests use a fake LLM and embedder, so a real LLM
  and the embedding model are exercised only when you run the app.

## Project layout

```
app/        agent, RAG, datastore, SQL guard, AutoML, API
scripts/    ask / train / evaluate_sql / make_sample_data
ui/         Streamlit app
evals/      text-to-SQL benchmark cases
tests/      70 tests (fake LLM + fake embedder, real SQLite, real scikit-learn, real LangGraph, real FastAPI)
```

## Resume bullets (replace X/Y with your `evaluate_sql` and MLflow numbers)

- Built **DataPilot**, an agentic data scientist using **LangGraph**: hybrid-RAG (dense + BM25) over schema, business
  glossary and verified examples, text-to-SQL with execute-and-repair loop reaching **X%** execution accuracy on a
  12-question benchmark (**Y%** on first attempt).
- Hardened LLM-generated SQL with a validator, read-only SQLite connection with authorizer and timeouts; masked PII
  before LLM calls.
- Implemented a leakage-aware **AutoML** engine (CV, baseline comparison, permutation importance; scikit-learn and
  **PyTorch** MLP) tracked in **MLflow**; best model beat baseline ROC-AUC by **Z** on the churn dataset.
- Shipped with **FastAPI**, **Streamlit**, **Docker** and **GitHub Actions** CI (70 automated tests).
