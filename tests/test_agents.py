
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

from agents import (
    profiler_agent,
    schema_validator_agent,
    anomaly_detector_agent,
    executor_agent
)

from agents.strategist import (
    validate_strategy,
    parse_llm_json,
    heuristic_strategy,
    llm_strategist_agent
)

from pipeline import run_pipeline


@pytest.fixture
def df():
    return pd.DataFrame({
        "age": [22, 35, None, 41, 200, 29, None, 33],
        "fare": [7.0, 8.0, 7.5, 9.0, 8.5, 500.0, 7.7, 8.1],
        "sex": ["male", "female", "female", None, "male", "robot", "male", "female"],
        "deck": [None, None, None, None, None, None, "C", None],
    })


# --------------------------------------------------
# AGENT 1: PROFILER TESTS
# --------------------------------------------------

def test_profiler_counts_missing(df):
    p = profiler_agent(df)
    assert p["columns"]["age"]["missing"] == 2
    assert p["columns"]["deck"]["missing_pct"] > 80
    assert p["columns"]["sex"]["kind"] == "categorical"


def test_profiler_handles_empty_dataframe():
    d = pd.DataFrame()
    p = profiler_agent(d)
    assert p["rows"] == 0
    assert p["cols"] == 0


def test_profiler_handles_duplicate_rows():
    d = pd.DataFrame({"age": [20, 20, 30]})
    p = profiler_agent(d)
    assert p["duplicate_rows"] == 1


# --------------------------------------------------
# AGENT 2: SCHEMA VALIDATOR TESTS
# --------------------------------------------------

def test_schema_validator(df):
    v = schema_validator_agent(
        df,
        {"age": {"max": 110}, "sex": {"allowed": ["male", "female"]}}
    )
    rules = {x["column"]: x["count"] for x in v}
    assert rules["age"] == 1 and rules["sex"] == 1


def test_schema_validator_with_no_schema(df):
    v = schema_validator_agent(df, None)
    assert isinstance(v, list)
    assert len(v) == 0


# --------------------------------------------------
# AGENT 3: ANOMALY DETECTOR TESTS
# --------------------------------------------------

def test_anomaly_detector(df):
    assert anomaly_detector_agent(df)["fare"]["outliers"] == 1


def test_anomaly_detector_handles_constant_column():
    d = pd.DataFrame({"value": [10, 10, 10, 10]})
    assert anomaly_detector_agent(d) == {}


def test_anomaly_detector_handles_missing_values():
    d = pd.DataFrame({"value": [10, 12, None, 11, 13, 100]})
    result = anomaly_detector_agent(d)
    assert result["value"]["outliers"] == 1


# --------------------------------------------------
# LLM STRATEGIST TESTS
# --------------------------------------------------

def test_validate_rejects_bad_llm_actions(df):
    p, a = profiler_agent(df), anomaly_detector_agent(df)

    ok, bad = validate_strategy(
        {
            "sex": "median",
            "age": "drop_column",
            "ghost": "mode",
            "fare": "cap_outliers",
            "deck": "drop_column",
            "age2": "x"
        },
        p,
        a
    )

    assert ok == {"fare": "cap_outliers", "deck": "drop_column"}
    assert {r["column"] for r in bad} == {"sex", "age", "ghost", "age2"}


def test_parse_llm_json_handles_chatter():
    assert parse_llm_json(
        'Sure! {"age": "median"} hope that helps'
    ) == {"age": "median"}

    with pytest.raises(ValueError):
        parse_llm_json("no json here")


def test_fallback_when_ollama_down(df):
    p, a = profiler_agent(df), anomaly_detector_agent(df)

    r = llm_strategist_agent(
        p, [], a,
        url="http://localhost:1/none",
        retries=0
    )

    assert r["source"] == "heuristic"
    assert "fallback" in r["note"]
    assert r["strategy"] == heuristic_strategy(p)


# --------------------------------------------------
# AGENT 5: EXECUTOR TESTS
# --------------------------------------------------

def test_executor_fills_and_does_not_mutate_input(df):
    before = df.copy()

    out, log = executor_agent(
        df,
        {"age": "median", "sex": "mode", "deck": "drop_column"}
    )

    pd.testing.assert_frame_equal(df, before)

    assert out["age"].isna().sum() == 0
    assert out["sex"].isna().sum() == 0
    assert "deck" not in out.columns
    assert len(log) == 3


def test_executor_caps_outliers(df):
    out, _ = executor_agent(df, {"fare": "cap_outliers"})
    assert out["fare"].max() < 500


def test_executor_handles_categorical_dtype():
    d = pd.DataFrame({
        "deck": pd.Categorical(["A", None, "B", None])
    })

    out, _ = executor_agent(d, {"deck": "fill_unknown"})
    assert out["deck"].isna().sum() == 0


def test_executor_handles_all_missing_column():
    d = pd.DataFrame({"age": [None, None, None]})

    out, log = executor_agent(d, {"age": "median"})

    assert out["age"].isna().sum() == 3
    assert log[0]["status"] == "skipped"


def test_executor_logs_action_status(df):
    _, log = executor_agent(
        df,
        {"age": "median", "fare": "cap_outliers"}
    )

    assert all("status" in item for item in log)
    assert all("execution_time_seconds" in item for item in log)


def test_executor_preserves_row_count(df):
    out, _ = executor_agent(
        df,
        {"age": "median", "fare": "cap_outliers"}
    )

    assert len(out) == len(df)


# --------------------------------------------------
# PIPELINE INTEGRATION TESTS
# --------------------------------------------------

def test_pipeline_end_to_end(df):
    cleaned, report = run_pipeline(
        df,
        {"age": {"max": 110}},
        use_llm=False
    )

    assert report["missing_values_after"] == 0
    assert report["schema_violations"][0]["column"] == "age"


def test_pipeline_generates_execution_metrics(df):
    _, report = run_pipeline(df, use_llm=False)

    assert "execution_metrics" in report
    assert "data_quality_metrics" in report

    assert report["execution_metrics"]["pipeline_execution_time_seconds"] >= 0


def test_pipeline_preserves_input(df):
    before = df.copy()

    run_pipeline(df, use_llm=False)

    pd.testing.assert_frame_equal(df, before)


def test_pipeline_reports_strategy_source(df):
    _, report = run_pipeline(df, use_llm=False)

    assert report["strategy_source"] in ["heuristic", "llm"]


