# AI Data Analyst Copilot (working prototype)

Upload a CSV, then chat with it. Numbers always come from code (profiler, model recommender,
sandboxed pandas); the LLM (or the offline rules) only decides which tool to run and explains the result.

## Run it (3 commands)
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
# open http://127.0.0.1:8000  -> click "Use sample dataset" and try the suggested questions
```
API docs: http://127.0.0.1:8000/docs

## Two modes
- **Offline mode (default):** no API key needed. A rule-based router picks the tool and templates write the answer.
- **LLM mode:** `export ANTHROPIC_API_KEY=...` (optionally `COPILOT_MODEL=<model name>`). A real tool-calling loop
  decides tools and writes explanations. Same tools, same response format. If the LLM call fails it falls back to offline mode.

## Try these questions
- Summarize this dataset
- Which model should I use to predict Churn?
- average MonthlyCharges by Contract
- show correlations
- what is recall? / explain overfitting

## Endpoints
`POST /upload` | `POST /sample` | `GET /profile/{id}` | `POST /recommend-model` | `POST /chat` | `GET /health`

## Test and evaluate
```bash
pytest -q tests          # 6 tests incl. sandbox attack attempts
python eval/run_eval.py  # 12-question smoke evaluation (tool choice + answer content)
```

## Project map
- `app/tools/profiler.py` dataset summary and data-quality issues
- `app/tools/recommender.py` your model-comparison engine (5-fold CV, imbalance-aware metric choice)
- `app/tools/pandas_runner.py` sandbox: AST check, restricted builtins, subprocess + timeout, output cap
- `app/tools/rag.py` TF-IDF retrieval over `knowledge/*.md` with a "don't know" threshold
- `app/orchestrator.py` tool-calling loop (LLM mode) + rule router (offline mode)
- `static/index.html` chat UI served at `/`

## Known limitations (be upfront in interviews)
- Sandbox lowers risk but is not a perfect security boundary; use containers for real deployments.
- Sessions are in memory (lost on restart, single server only).
- Recommender uses default hyperparameters: a starting point, not a tuned model.
- Offline router understands a limited set of phrasings; LLM mode handles free-form questions.
- RAG uses TF-IDF over ~20 short notes; upgrade to embeddings + ChromaDB.
- The 12-question eval is small and written by the author: a smoke test, not proof of accuracy.

## Next upgrades
Embeddings + ChromaDB, streaming responses, SHAP explanations, chart generation,
your AI Log Analyzer as a 5th tool, auth + Redis sessions, deploy on Render.
