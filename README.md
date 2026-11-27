# AI-Powered Multi-Agent Data Cleaning System

An intelligent, LLM-assisted data cleaning pipeline that orchestrates **five specialized agents** to analyze, validate, detect anomalies, plan transformations, and clean tabular datasets. The LLM handles decision-making, while all data transformations are executed through deterministic Python logic for reliability, reproducibility, and control.

## Architecture

| Agent | Type | Responsibility |
|---|---|---|
| **Profiler** | Deterministic | Analyzes data types, missing values, statistical distributions, and duplicate records. |
| **Schema Validator** | Deterministic | Enforces configurable data quality constraints, including required fields, value ranges, and allowed categories. |
| **Anomaly Detector** | Deterministic | Identifies numerical outliers using the Interquartile Range (IQR) method. |
| **LLM Strategist** | Probabilistic | Generates structured, column-level cleaning recommendations using Ollama and Llama 3. |
| **Executor** | Deterministic | Validates and executes approved cleaning operations using Pandas. |

## Safety & Reliability

- **LLM–Execution Separation:** The LLM only receives summarized dataset profiles and proposes cleaning strategies; it never directly accesses or modifies raw records.
- **Validated Execution:** Every proposed action is checked against predefined rules, supported operations, data types, safety constraints, and no-op conditions before execution.
- **Fault-Tolerant Fallback:** Automatically switches to rule-based cleaning if the LLM is unavailable or generates invalid output, with fallback usage recorded in the report.
- **Non-Destructive Processing:** Preserves the original DataFrame and performs transformations on a separate copy.
- **Auditable Operations:** Maintains a structured audit log of cleaning actions, rejected recommendations, and execution outcomes.

## Tech Stack

`Python` · `Pandas` · `Ollama` · `Llama 3` · `JSON Schema` · `Pytest`

## Getting Started

### Installation

```bash
pip install -r requirements.txt
```

### Local LLM Setup (Optional)

```bash
ollama pull llama3
```

### Run the Pipeline

```bash
# Clean a sample dataset
python main.py --dataset titanic

# Run without LLM using deterministic fallback
python main.py --dataset titanic --no-llm

# Clean a custom dataset with schema validation
python main.py --input my.csv --schema my_schema.json --model llama3
```

### Testing

```bash
pytest -q
```

## Output

The pipeline generates cleaned data and a comprehensive cleaning report containing execution details, cleaning decisions, validation results, and audit information.

| File | Description |
|---|---|
| `output/cleaned_data.csv` | Cleaned dataset |
| `output/cleaning_report.json` | Cleaning decisions, validation results, execution status, and audit trail |

## Extensibility

The system is designed to support new cleaning strategies without changing the core pipeline. Extend the `ALLOWED_ACTIONS` registry in `agents/strategist.py` and implement the corresponding transformation logic in `agents/executor.py`.

report.json`.

## Extend
Add actions in `agents/strategist.py` (ALLOWED_ACTIONS) and `agents/executor.py`.
