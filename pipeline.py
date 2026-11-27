"""Orchestrates the five agents and builds an audit report."""
import pandas as pd
from agents import (profiler_agent, schema_validator_agent, anomaly_detector_agent,
                    llm_strategist_agent, executor_agent)


def run_pipeline(df: pd.DataFrame, schema: dict | None = None, model: str = "llama3",
                 use_llm: bool = True, ollama_url: str = "http://localhost:11434/api/generate"):
    profile = profiler_agent(df)
    violations = schema_validator_agent(df, schema)
    anomalies = anomaly_detector_agent(df)
    plan = llm_strategist_agent(profile, violations, anomalies, model=model,
                                url=ollama_url, use_llm=use_llm)
    cleaned, log = executor_agent(df, plan["strategy"])
    after = profiler_agent(cleaned)

    missing_before = sum(c["missing"] for c in profile["columns"].values())
    missing_after = sum(c["missing"] for c in after["columns"].values())
    report = {
        "input_shape": [profile["rows"], profile["cols"]],
        "output_shape": [after["rows"], after["cols"]],
        "duplicate_rows": profile["duplicate_rows"],
        "schema_violations": violations,
        "outliers_detected": anomalies,
        "strategy_source": plan["source"],
        "model": plan["model"],
        "strategy_note": plan["note"],
        "rejected_llm_actions": plan["rejected"],
        "strategy": plan["strategy"],
        "execution_log": log,
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
    }
    return cleaned, report
