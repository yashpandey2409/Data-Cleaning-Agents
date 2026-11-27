"""Agent 4 (probabilistic): an LLM proposes a cleaning strategy.

The LLM never touches data. Its JSON output is parsed, then every proposed
action is validated against hard rules. Anything invalid is rejected and
reported. If the LLM is unreachable or returns nothing usable, a transparent
rule-based fallback is used and the report says so.
"""
import json
import requests

ALLOWED_ACTIONS = {"median", "mean", "mode", "fill_unknown", "cap_outliers", "drop_column", "keep"}
NUMERIC_ONLY = {"median", "mean", "cap_outliers"}
FILL_ACTIONS = {"median", "mean", "mode", "fill_unknown"}
DROP_MIN_MISSING_PCT = 50.0  # never drop a column that is mostly present


def _context(profile, violations, anomalies):
    cols = {
        c: {"kind": i["kind"], "missing_pct": i["missing_pct"], "unique": i["unique"]}
        for c, i in profile["columns"].items()
        if i["missing"] > 0 or c in anomalies
    }
    return {"rows": profile["rows"], "columns_needing_attention": cols,
            "schema_violations": violations, "outliers": anomalies}


def build_prompt(profile, violations, anomalies) -> str:
    return (
        "You are a careful data engineer. Review this dataset profile:\n"
        f"{json.dumps(_context(profile, violations, anomalies), indent=2)}\n\n"
        "Return ONLY a JSON object mapping column name -> one action.\n"
        f"Allowed actions: {sorted(ALLOWED_ACTIONS)}.\n"
        "Rules: median/mean/cap_outliers are for numeric columns only; "
        "mode/fill_unknown suit categorical columns; drop_column only if most values are missing; "
        "use 'keep' to leave a column untouched. No explanations."
    )


def parse_llm_json(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in LLM response")
    obj = json.loads(text[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError("LLM JSON is not an object")
    return obj


def validate_strategy(strategy: dict, profile: dict, anomalies: dict):
    """Return (accepted, rejected) where rejected is a list of {column, action, reason}."""
    accepted, rejected = {}, []
    cols = profile["columns"]
    for col, action in strategy.items():
        def reject(reason):
            rejected.append({"column": col, "action": str(action), "reason": reason})

        if col not in cols:
            reject("unknown column"); continue
        if not isinstance(action, str) or action not in ALLOWED_ACTIONS:
            reject("action not allowed"); continue
        info = cols[col]
        if action == "keep":
            continue
        if action in NUMERIC_ONLY and info["kind"] != "numeric":
            reject("numeric-only action on non-numeric column"); continue
        if action in FILL_ACTIONS and info["missing"] == 0:
            reject("column has no missing values"); continue
        if action == "mode" and info["kind"] == "numeric" and info["unique"] > 20:
            reject("mode on high-cardinality numeric column"); continue
        if action == "cap_outliers" and col not in anomalies:
            reject("no outliers detected"); continue
        if action == "drop_column" and info["missing_pct"] < DROP_MIN_MISSING_PCT:
            reject(f"drop requires >= {DROP_MIN_MISSING_PCT}% missing"); continue
        accepted[col] = action
    return accepted, rejected


def heuristic_strategy(profile: dict) -> dict:
    strategy = {}
    for col, info in profile["columns"].items():
        if info["missing"] == 0:
            continue
        if info["missing_pct"] >= DROP_MIN_MISSING_PCT:
            strategy[col] = "drop_column"
        elif info["kind"] == "numeric":
            strategy[col] = "median"
        else:
            strategy[col] = "mode"
    return strategy


def llm_strategist_agent(profile, violations, anomalies, model="llama3",
                         url="http://localhost:11434/api/generate",
                         retries=2, use_llm=True) -> dict:
    result = {"source": "heuristic", "model": None, "strategy": {}, "rejected": [], "note": ""}
    if use_llm:
        prompt = build_prompt(profile, violations, anomalies)
        last_err = None
        for _ in range(retries + 1):
            try:
                r = requests.post(url, json={"model": model, "prompt": prompt, "stream": False,
                                             "format": "json", "options": {"temperature": 0}},
                                  timeout=120)
                r.raise_for_status()
                proposed = parse_llm_json(r.json()["response"])
                accepted, rejected = validate_strategy(proposed, profile, anomalies)
                # Fill gaps the LLM missed so no missing value is silently left behind
                for col, act in heuristic_strategy(profile).items():
                    accepted.setdefault(col, act)
                result.update(source="llm", model=model, strategy=accepted, rejected=rejected)
                return result
            except Exception as e:  # network, JSON, schema: all handled the same way
                last_err = e
        result["note"] = f"LLM unavailable or invalid output ({type(last_err).__name__}: {last_err}); used rule-based fallback."
    else:
        result["note"] = "LLM disabled (--no-llm); used rule-based strategy."
    result["strategy"] = heuristic_strategy(profile)
    return result
