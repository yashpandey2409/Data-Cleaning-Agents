"""Agent 2 (deterministic): validate columns against declared constraints.

Schema format (JSON-friendly):
{
  "age":  {"min": 0, "max": 110},
  "sex":  {"allowed": ["male", "female"]},
  "fare": {"min": 0},
  "survived": {"not_null": true}
}
"""
import pandas as pd


def schema_validator_agent(df: pd.DataFrame, schema: dict | None) -> list[dict]:
    violations = []
    for col, rules in (schema or {}).items():
        if col not in df.columns:
            violations.append({"column": col, "rule": "exists", "count": None,
                               "detail": "column missing from dataset"})
            continue
        s = df[col]
        non_null = s.dropna()
        if "min" in rules:
            c = int((non_null < rules["min"]).sum())
            if c:
                violations.append({"column": col, "rule": f"min>={rules['min']}", "count": c})
        if "max" in rules:
            c = int((non_null > rules["max"]).sum())
            if c:
                violations.append({"column": col, "rule": f"max<={rules['max']}", "count": c})
        if "allowed" in rules:
            c = int((~non_null.astype(str).isin([str(v) for v in rules["allowed"]])).sum())
            if c:
                violations.append({"column": col, "rule": "allowed_values", "count": c})
        if rules.get("not_null") and s.isna().any():
            violations.append({"column": col, "rule": "not_null", "count": int(s.isna().sum())})
    return violations
