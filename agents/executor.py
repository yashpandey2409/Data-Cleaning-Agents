"""Agent 5 (deterministic): apply a validated strategy with plain pandas."""
import pandas as pd
from .anomaly_detector import iqr_bounds


def executor_agent(df: pd.DataFrame, strategy: dict) -> tuple[pd.DataFrame, list[dict]]:
    out = df.copy()
    log = []
    for col, action in strategy.items():
        if col not in out.columns or action == "keep":
            continue
        before = int(out[col].isna().sum())
        detail = None

        if action == "drop_column":
            out = out.drop(columns=[col])
            log.append({"column": col, "action": action, "missing_before": before,
                        "missing_after": None, "detail": "column removed"})
            continue

        if action == "median":
            out[col] = out[col].fillna(out[col].median())
        elif action == "mean":
            out[col] = out[col].fillna(out[col].mean())
        elif action == "mode":
            modes = out[col].mode(dropna=True)
            if modes.empty:
                detail = "skipped: no mode (all values missing)"
            else:
                out[col] = out[col].fillna(modes.iloc[0])
        elif action == "fill_unknown":
            out[col] = out[col].astype(object).fillna("unknown")
        elif action == "cap_outliers":
            lo, hi, _ = iqr_bounds(out[col].dropna())
            out[col] = out[col].clip(lower=lo, upper=hi)
            detail = f"clipped to [{lo:.3f}, {hi:.3f}]"

        log.append({"column": col, "action": action, "missing_before": before,
                    "missing_after": int(out[col].isna().sum()), "detail": detail})
    return out, log
