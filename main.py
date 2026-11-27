"""CLI: python main.py --dataset titanic   |   python main.py --input data.csv"""
import argparse
import json
from pathlib import Path
import pandas as pd
from pipeline import run_pipeline


def main():
    p = argparse.ArgumentParser(description="Multi-agent data cleaning system")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="path to a CSV file")
    src.add_argument("--dataset", choices=["titanic"], help="built-in demo dataset")
    p.add_argument("--schema", help="path to a JSON schema file")
    p.add_argument("--output-dir", default="output")
    p.add_argument("--model", default="llama3")
    p.add_argument("--no-llm", action="store_true", help="skip Ollama, use rule-based strategy")
    a = p.parse_args()

    if a.dataset == "titanic":
        import seaborn as sns
        df = sns.load_dataset("titanic")
        schema_path = a.schema or "examples/titanic_schema.json"
    else:
        df = pd.read_csv(a.input)
        schema_path = a.schema
    schema = json.loads(Path(schema_path).read_text()) if schema_path else None

    cleaned, report = run_pipeline(df, schema, model=a.model, use_llm=not a.no_llm)

    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(out / "cleaned_data.csv", index=False)
    (out / "cleaning_report.json").write_text(json.dumps(report, indent=2))

    print(f"Shape: {report['input_shape']} -> {report['output_shape']}")
    print(f"Missing values: {report['missing_values_before']} -> {report['missing_values_after']}")
    print(f"Strategy source: {report['strategy_source']}  {report['strategy_note']}")
    print(f"Strategy: {report['strategy']}")
    if report["rejected_llm_actions"]:
        print(f"Rejected LLM actions: {report['rejected_llm_actions']}")
    print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
