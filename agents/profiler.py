"""Agent 1 (deterministic): profile the dataset."""
import pandas as pd


def _num(x):
    """Convert numpy scalars / NaN to plain JSON-safe values."""
    if x is None or pd.isna(x):
        return None
    return float(x)


def is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def profiler_agent(df: pd.DataFrame) -> dict:
    n = len(df)
    columns = {}
    for col in df.columns:
        s = df[col]
        info = {
            "dtype": str(s.dtype),
            "kind": "numeric" if is_numeric(s) else "categorical",
            "missing": int(s.isna().sum()),
            "missing_pct": round(float(s.isna().mean() * 100), 2) if n else 0.0,
            "unique": int(s.nunique(dropna=True)),
        }
        if info["kind"] == "numeric":
            info.update(
                min=_num(s.min()), max=_num(s.max()),
                mean=_num(s.mean()), median=_num(s.median()),
            )
        columns[col] = info
    return {
        "rows": int(n),
        "cols": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": columns,
    }
