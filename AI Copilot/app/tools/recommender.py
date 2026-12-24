"""Model Recommender tool: trains candidate models with cross-validation and picks the best
using a documented rule. The LLM only *explains* this output; it never computes it."""
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except Exception:  # xgboost is optional
    HAS_XGB = False

MAX_ROWS = 20000


def _detect_task(y: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
        return "classification"
    if y.nunique() <= 10 and (y.dropna() % 1 == 0).all():
        return "classification"
    return "regression"


def _preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01))]), cat),
    ])


def recommend(df: pd.DataFrame, target_column: str, task_type: str | None = None) -> dict:
    if target_column not in df.columns:
        # try a case-insensitive match
        match = [c for c in df.columns if c.lower() == target_column.lower()]
        if not match:
            return {"error": f"Column '{target_column}' not found.", "columns": list(map(str, df.columns))}
        target_column = match[0]

    data = df.dropna(subset=[target_column]).copy()
    sampled = False
    if len(data) > MAX_ROWS:
        data = data.sample(MAX_ROWS, random_state=42)
        sampled = True
    if len(data) < 30:
        return {"error": "Dataset too small (<30 usable rows) for reliable cross-validation."}

    y = data[target_column]
    X = data.drop(columns=[target_column])

    # drop ID-like / constant columns automatically and report it
    dropped = []
    for c in list(X.columns):
        nun = X[c].nunique(dropna=True)
        if nun <= 1 or (not pd.api.types.is_numeric_dtype(X[c]) and nun > 0.9 * len(X)) or \
           (pd.api.types.is_integer_dtype(X[c]) and nun >= 0.95 * len(X)):
            dropped.append(str(c))
            X = X.drop(columns=[c])
    if X.shape[1] == 0:
        return {"error": "No usable feature columns left after removing IDs/constants."}

    task = task_type or _detect_task(y)
    info = {"target": str(target_column), "task_type": task, "rows_used": int(len(data)),
            "sampled_to_max_rows": sampled, "features_used": int(X.shape[1]),
            "dropped_columns": dropped}
    pre = _preprocessor(X)

    if task == "classification":
        freq = y.value_counts()
        minority = freq.index[-1]
        if len(freq) == 2:
            y_enc = (y == minority).astype(int)          # minority class = positive class (1)
            scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
                       "f1": "f1", "roc_auc": "roc_auc"}
            info["positive_class"] = str(minority)
        else:
            y_enc = y.astype("category").cat.codes
            scoring = {"accuracy": "accuracy", "precision": "precision_macro",
                       "recall": "recall_macro", "f1": "f1_macro"}
        minority_pct = round(float(freq.iloc[-1] / freq.sum() * 100), 1)
        imbalanced = len(freq) == 2 and minority_pct < 30
        info.update(minority_class_pct=minority_pct, imbalanced=imbalanced)
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
            "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=150, class_weight="balanced",
                                                    n_jobs=-1, random_state=42),
            "Hist Gradient Boosting": HistGradientBoostingClassifier(random_state=42),
        }
        if HAS_XGB:
            models["XGBoost"] = XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.1,
                                              eval_metric="logloss", n_jobs=2, random_state=42)
        cv = StratifiedKFold(5, shuffle=True, random_state=42)
        primary = "f1" if (imbalanced or len(freq) > 2) else "accuracy"
        higher_better = True
    else:
        y_enc = y.astype(float)
        scoring = {"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"}
        models = {
            "Ridge Regression": Ridge(alpha=1.0),
            "Random Forest": RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=42),
            "Hist Gradient Boosting": HistGradientBoostingRegressor(random_state=42),
        }
        if HAS_XGB:
            models["XGBoost"] = XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.1,
                                             n_jobs=2, random_state=42)
        cv = KFold(5, shuffle=True, random_state=42)
        primary, higher_better, imbalanced = "rmse", False, False

    results = []
    for name, model in models.items():
        t0 = time.time()
        pipe = Pipeline([("pre", pre), ("model", model)])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cvres = cross_validate(pipe, X, y_enc, cv=cv, scoring=scoring, n_jobs=1)
        except Exception as e:
            results.append({"model": name, "error": str(e)[:120]})
            continue
        row = {"model": name}
        for m in scoring:
            vals = cvres[f"test_{m}"]
            if m in ("rmse", "mae"):
                vals = -vals
            row[m] = round(float(np.mean(vals)), 4)
            row[m + "_std"] = round(float(np.std(vals)), 4)
        row["train_seconds"] = round(time.time() - t0, 2)
        results.append(row)

    ok = [r for r in results if "error" not in r]
    if not ok:
        return {"error": "All candidate models failed.", "details": results}
    best = (max if higher_better else min)(ok, key=lambda r: r[primary])
    ranked = sorted(ok, key=lambda r: r[primary], reverse=higher_better)

    reasons = []
    if task == "classification":
        if imbalanced:
            reasons.append(f"The positive class '{info['positive_class']}' is only {info['minority_class_pct']}% "
                           f"of rows, so accuracy is misleading; models were ranked by F1.")
        else:
            reasons.append("Classes are reasonably balanced, so models were ranked by accuracy.")
    else:
        reasons.append("Models were ranked by RMSE (lower is better) using 5-fold cross-validation.")
    if len(ranked) > 1:
        gap = abs(ranked[0][primary] - ranked[1][primary])
        std = ranked[0].get(primary + "_std", 0)
        if gap < std:
            reasons.append(f"The gap between {ranked[0]['model']} and {ranked[1]['model']} "
                           f"({gap:.3f}) is smaller than the fold-to-fold variation ({std:.3f}); "
                           f"treat them as roughly tied and prefer the simpler/faster one.")
    if len(data) < 500:
        reasons.append("The dataset is small (<500 rows), so these scores are unstable.")

    info.update(primary_metric=primary, best_model=best["model"], best_score=best[primary],
                results=ranked, reasons=reasons)
    return info
