"""Profiler tool: all numbers about the dataset are computed here, never by the LLM."""
import pandas as pd
import numpy as np


def profile(df: pd.DataFrame, target: str | None = None) -> dict:
    n_rows, n_cols = df.shape
    columns = []
    issues = []
    for c in df.columns:
        s = df[c]
        info = {
            "name": str(c),
            "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "missing_pct": round(float(s.isna().mean() * 100), 1),
            "unique": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            clean = s.dropna()
            if len(clean):
                info.update(
                    mean=round(float(clean.mean()), 3),
                    std=round(float(clean.std()), 3) if len(clean) > 1 else 0.0,
                    min=round(float(clean.min()), 3),
                    max=round(float(clean.max()), 3),
                    skew=round(float(clean.skew()), 2) if len(clean) > 2 else 0.0,
                )
                if abs(info["skew"]) > 1:
                    issues.append(f"'{c}' is skewed (skew={info['skew']}); consider a log transform.")
        else:
            top = s.value_counts(dropna=True).head(3)
            info["top_values"] = {str(k): int(v) for k, v in top.items()}
        if info["missing_pct"] > 5:
            issues.append(f"'{c}' has {info['missing_pct']}% missing values.")
        if info["unique"] <= 1:
            issues.append(f"'{c}' is constant and carries no information.")
        if n_rows > 20 and info["unique"] >= 0.95 * n_rows and not pd.api.types.is_float_dtype(s):
            issues.append(f"'{c}' looks like an ID column (almost all values unique); exclude it from modelling.")
        columns.append(info)

    dup = int(df.duplicated().sum())
    if dup:
        issues.append(f"{dup} duplicate rows found.")

    # Columns that could plausibly be a prediction target (few distinct values)
    candidates = [
        c["name"] for c in columns
        if 2 <= c["unique"] <= 10 and c["missing_pct"] < 5
    ]

    result = {
        "rows": int(n_rows),
        "columns_count": int(n_cols),
        "duplicate_rows": dup,
        "total_missing_cells": int(df.isna().sum().sum()),
        "numeric_columns": [c["name"] for c in columns if "mean" in c],
        "categorical_columns": [c["name"] for c in columns if "mean" not in c],
        "columns": columns,
        "issues": issues,
        "possible_targets": candidates,
    }

    if target and target in df.columns:
        vc = df[target].value_counts(normalize=True, dropna=True)
        result["target_balance"] = {str(k): round(float(v) * 100, 1) for k, v in vc.items()}
    return result
