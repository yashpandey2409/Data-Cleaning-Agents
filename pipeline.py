
"""Orchestrates the five agents and builds an audit report."""

import time
import pandas as pd

from agents import (
    profiler_agent,
    schema_validator_agent,
    anomaly_detector_agent,
    llm_strategist_agent,
    executor_agent
)


def run_pipeline(
    df: pd.DataFrame,
    schema: dict | None = None,
    model: str = "llama3",
    use_llm: bool = True,
    ollama_url: str = "http://localhost:11434/api/generate"
):
    pipeline_start = time.perf_counter()

    # Step 1: Profile input dataset
    profile = profiler_agent(df)

    # Step 2: Validate schema
    violations = schema_validator_agent(df, schema)

    # Step 3: Detect anomalies
    anomalies = anomaly_detector_agent(df)

    # Step 4: Generate cleaning strategy
    plan = llm_strategist_agent(
        profile,
        violations,
        anomalies,
        model=model,
        url=ollama_url,
        use_llm=use_llm
    )

    # Step 5: Execute validated cleaning strategy
    cleaned, log = executor_agent(df, plan["strategy"])

    # Step 6: Profile cleaned dataset
    after = profiler_agent(cleaned)

    pipeline_time = time.perf_counter() - pipeline_start

    # Existing missing-value calculations
    missing_before = sum(
        c["missing"] for c in profile["columns"].values()
    )
    missing_after = sum(
        c["missing"] for c in after["columns"].values()
    )

    # Additional dataset quality metrics
    rows_before = profile["rows"]
    rows_after = after["rows"]

    cols_before = profile["cols"]
    cols_after = after["cols"]

    duplicates_before = profile["duplicate_rows"]
    duplicates_after = after["duplicate_rows"]

    missing_values_resolved = missing_before - missing_after

    # Calculate cleaning effectiveness
    missing_reduction = (
        round((missing_values_resolved / missing_before) * 100, 2)
        if missing_before > 0 else 0.0
    )

    duplicate_reduction = (
        round(
            ((duplicates_before - duplicates_after) / duplicates_before) * 100,
            2
        )
        if duplicates_before > 0 else 0.0
    )

    # Count execution outcomes
    successful_actions = sum(
        1 for item in log
        if item.get("status") == "success"
    ) if isinstance(log, list) else 0

    failed_actions = sum(
        1 for item in log
        if item.get("status") == "failed"
    ) if isinstance(log, list) else 0

    # Existing audit report + additional metrics
    report = {
        "input_shape": [rows_before, cols_before],
        "output_shape": [rows_after, cols_after],
        "duplicate_rows": duplicates_before,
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

        # Additional data quality metrics
        "data_quality_metrics": {
            "missing_values_resolved": missing_values_resolved,
            "missing_value_reduction_percent": missing_reduction,
            "duplicate_rows_before": duplicates_before,
            "duplicate_rows_after": duplicates_after,
            "duplicate_reduction_percent": duplicate_reduction,
            "rows_removed": rows_before - rows_after,
            "columns_removed": cols_before - cols_after
        },

        # Additional execution metrics
        "execution_metrics": {
            "pipeline_execution_time_seconds": round(pipeline_time, 4),
            "successful_actions": successful_actions,
            "failed_actions": failed_actions,
            "total_actions": len(log) if isinstance(log, list) else 0
        }
    }

    return cleaned, report
