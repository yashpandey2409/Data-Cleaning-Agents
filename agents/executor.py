
"""Agent 5 (deterministic): Apply validated strategies using Pandas."""

import time
import pandas as pd
from .anomaly_detector import iqr_bounds


def executor_agent(
    df: pd.DataFrame,
    strategy: dict
) -> tuple[pd.DataFrame, list[dict]]:

    out = df.copy()
    log = []

    for col, action in strategy.items():

        if col not in out.columns or action == "keep":
            continue

        start_time = time.perf_counter()

        before = int(out[col].isna().sum())
        rows_before = len(out)
        detail = None
        status = "success"
        affected_rows = 0

        try:
            if action == "drop_column":
                affected_rows = int(out[col].notna().sum())
                out = out.drop(columns=[col])

                log.append({
                    "column": col,
                    "action": action,
                    "missing_before": before,
                    "missing_after": None,
                    "affected_rows": affected_rows,
                    "status": status,
                    "execution_time_seconds": round(
                        time.perf_counter() - start_time, 4
                    ),
                    "detail": "column removed"
                })
                continue

            if action == "median":
                fill_value = out[col].median()
                affected_rows = before

                if pd.notna(fill_value):
                    out[col] = out[col].fillna(fill_value)
                else:
                    detail = "skipped: no valid median value"
                    status = "skipped"

            elif action == "mean":
                fill_value = out[col].mean()
                affected_rows = before

                if pd.notna(fill_value):
                    out[col] = out[col].fillna(fill_value)
                else:
                    detail = "skipped: no valid mean value"
                    status = "skipped"

            elif action == "mode":
                modes = out[col].mode(dropna=True)

                if modes.empty:
                    detail = "skipped: no mode (all values missing)"
                    status = "skipped"
                else:
                    affected_rows = before
                    out[col] = out[col].fillna(modes.iloc[0])

            elif action == "fill_unknown":
                affected_rows = before
                out[col] = out[col].astype(object).fillna("unknown")

            elif action == "cap_outliers":
                valid_values = out[col].dropna()

                if valid_values.empty:
                    detail = "skipped: no valid values for IQR calculation"
                    status = "skipped"
                else:
                    lo, hi, iqr = iqr_bounds(valid_values)

                    if iqr == 0:
                        detail = "skipped: zero IQR"
                        status = "skipped"
                    else:
                        affected_rows = int(
                            ((out[col] < lo) | (out[col] > hi)).sum()
                        )
                        out[col] = out[col].clip(lower=lo, upper=hi)
                        detail = f"clipped to [{lo:.3f}, {hi:.3f}]"

            else:
                detail = f"unsupported action: {action}"
                status = "failed"

            after = (
                int(out[col].isna().sum())
                if col in out.columns else None
            )

            log.append({
                "column": col,
                "action": action,
                "missing_before": before,
                "missing_after": after,
                "affected_rows": affected_rows,
                "rows_before": rows_before,
                "rows_after": len(out),
                "status": status,
                "execution_time_seconds": round(
                    time.perf_counter() - start_time, 4
                ),
                "detail": detail
            })

        except Exception as exc:
            log.append({
                "column": col,
                "action": action,
                "missing_before": before,
                "missing_after": (
                    int(out[col].isna().sum())
                    if col in out.columns else None
                ),
                "affected_rows": 0,
                "status": "failed",
                "execution_time_seconds": round(
                    time.perf_counter() - start_time, 4
                ),
                "detail": f"{type(exc).__name__}: {exc}"
            })

    return out, log
