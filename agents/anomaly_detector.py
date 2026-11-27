
"""Agent 3 (deterministic): Detect and classify numerical outliers using IQR."""

import pandas as pd
from .profiler import is_numeric


def iqr_bounds(s: pd.Series, k: float = 1.5):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1

    return (
        float(q1 - k * iqr),
        float(q3 + k * iqr),
        float(iqr)
    )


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

        # Skip constant or zero-IQR columns
        if iqr == 0:
            continue

        # Identify outliers
        outlier_mask = (s < lo) | (s > hi)
        count = int(outlier_mask.sum())

        if count:
            # Additional anomaly statistics
            total_values = len(s)
            outlier_percentage = round(
                (count / total_values) * 100, 2
            )

            lower_outliers = int((s < lo).sum())
            upper_outliers = int((s > hi).sum())

            # Classify anomaly severity based on percentage
            if outlier_percentage >= 20:
                severity = "high"
            elif outlier_percentage >= 5:
                severity = "medium"
            else:
                severity = "low"

            report[col] = {
                "outliers": count,
                "lower": round(lo, 4),
                "upper": round(hi, 4),

                # Additional metrics
                "outlier_percentage": outlier_percentage,
                "lower_outliers": lower_outliers,
                "upper_outliers": upper_outliers,
                "severity": severity,
                "total_values": total_values,
                "iqr": round(iqr, 4),
                "min_value": round(float(s.min()), 4),
                "max_value": round(float(s.max()), 4)
            }

    return report
