"""Agent 3 (deterministic): flag outliers with the IQR method."""
import pandas as pd
from .profiler import is_numeric


def iqr_bounds(s: pd.Series, k: float = 1.5):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr), float(iqr)


def anomaly_detector_agent(df: pd.DataFrame, k: float = 1.5) -> dict:
    report = {}
    for col in df.columns:
        s = df[col]
        if not is_numeric(s):
            continue
        s = s.dropna()
        if s.empty:
            continue
        lo, hi, iqr = iqr_bounds(s, k)
        if iqr == 0:  # constant-ish column: IQR rule is meaningless
            continue
        count = int(((s < lo) | (s > hi)).sum())
        if count:
            report[col] = {"outliers": count, "lower": round(lo, 4), "upper": round(hi, 4)}
    return report
