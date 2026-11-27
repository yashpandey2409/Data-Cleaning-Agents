
"""CLI: python main.py --dataset titanic | python main.py --input data.csv"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from pipeline import run_pipeline


def main():
    p = argparse.ArgumentParser(
        description="AI-Powered Multi-Agent Data Cleaning System"
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="Path to a CSV file")
    src.add_argument("--dataset", choices=["titanic"], help="Built-in demo dataset")
    p.add_argument("--schema", help="Path to a JSON schema file")
    p.add_argument("--output-dir", default="output")
    p.add_argument("--model", default="llama3")
    p.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip Ollama and use rule-based strategy"
    )
    a = p.parse_args()

    start_time = time.perf_counter()

    # Load dataset
    if a.dataset == "titanic":
        import seaborn as sns
        df = sns.load_dataset("titanic")
        schema_path = a.schema or "examples/titanic_schema.json"
    else:
        df = pd.read_csv(a.input)
        schema_path = a.schema

    schema = json.loads(Path(schema_path).read_text()) if schema_path else None

    # Capture initial dataset metrics
    initial_rows, initial_cols = df.shape
    initial_missing = int(df.isnull().sum().sum())
    initial_duplicates = int(df.duplicated().sum())

    # Execute multi-agent pipeline
    cleaned, report = run_pipeline(
        df, schema, model=a.model, use_llm=not a.no_llm
    )

    # Calculate execution metrics
    execution_time = time.perf_counter() - start_time

    final_rows, final_cols = cleaned.shape
    final_missing = int(cleaned.isnull().sum().sum())
    final_duplicates = int(cleaned.duplicated().sum())

    # Save outputs
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cleaned.to_csv(out / "cleaned_data.csv", index=False)

    # Extend report without removing existing fields
    report["execution_metrics"] = {
        "execution_time_seconds": round(execution_time, 3),
        "rows_removed": initial_rows - final_rows,
        "columns_removed": initial_cols - final_cols,
        "missing_values_resolved": initial_missing - final_missing,
        "duplicates_before": initial_duplicates,
        "duplicates_after": final_duplicates,
        "input_shape": list(df.shape),
        "output_shape": list(cleaned.shape)
    }

    (out / "cleaning_report.json").write_text(
        json.dumps(report, indent=2, default=str)
    )

    # Display execution summary
    print("\n" + "=" * 50)
    print("       DATA CLEANING EXECUTION SUMMARY")
    print("=" * 50)

    print(f"\nDataset Shape       : {report['input_shape']} -> {report['output_shape']}")
    print(f"Missing Values      : {report['missing_values_before']} -> {report['missing_values_after']}")
    print(f"Duplicates          : {initial_duplicates} -> {final_duplicates}")
    print(f"Rows Removed        : {initial_rows - final_rows}")
    print(f"Columns Removed     : {initial_cols - final_cols}")

    print(f"\nStrategy Source     : {report['strategy_source']}")
    print(f"Strategy Note       : {report['strategy_note']}")
    print(f"Strategy            : {report['strategy']}")

    if report["rejected_llm_actions"]:
        print(f"Rejected LLM Actions: {report['rejected_llm_actions']}")

    print(f"\nExecution Time      : {execution_time:.3f} seconds")
    print(f"Output Directory    : {out.resolve()}")

    print("\n" + "=" * 50)
    print("       PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
