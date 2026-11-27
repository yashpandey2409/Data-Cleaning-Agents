# AI-Powered Multi-Agent Data Cleaning System

Five specialized agents clean tabular data. The LLM only plans; deterministic Python does all the work.

| # | Agent | Type | Job |
|---|-------|------|-----|
| 1 | Profiler | deterministic | dtypes, missing values, stats, duplicates |
| 2 | Schema Validator | deterministic | checks min/max/allowed/not-null rules from a JSON schema |
| 3 | Anomaly Detector | deterministic | IQR outlier detection on numeric columns |
| 4 | LLM Strategist | probabilistic | proposes one action per column as JSON (Ollama + Llama 3) |
| 5 | Executor | deterministic | applies the validated plan with plain pandas |

## Safety design
- The LLM never sees or edits rows. It only receives a compact profile.
- Every proposed action is validated (allowed list, dtype fit, drop-column guard, no-op checks). Rejected actions are logged.
- If Ollama is down or returns junk, a rule-based fallback is used and the report says so. Nothing fails silently.
- Executor never mutates the input DataFrame and writes a full audit log.

## Run
```bash
pip install -r requirements.txt
ollama pull llama3                      # optional
python main.py --dataset titanic        # uses Ollama if running, else fallback
python main.py --dataset titanic --no-llm
python main.py --input my.csv --schema my_schema.json --model llama3
pytest -q
```
Outputs go to `output/cleaned_data.csv` and `output/cleaning_report.json`.

## Extend
Add actions in `agents/strategist.py` (ALLOWED_ACTIONS) and `agents/executor.py`.
