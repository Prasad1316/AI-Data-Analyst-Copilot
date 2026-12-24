"""Orchestrator: decides which tool to call and writes the answer.

Two modes (same tools, same API response):
  1. LLM mode  - if ANTHROPIC_API_KEY is set and `anthropic` is installed: real tool-calling loop.
  2. Offline mode - rule-based router, no API key needed. Great for demos/tests.

GOLDEN RULE: numbers come from tools (code); the LLM / templates only explain them.
"""
import json
import os
import re

import pandas as pd

from . import session as sess
from .tools.pandas_runner import safe_run
from .tools.profiler import profile
from .tools.rag import search_knowledge
from .tools.recommender import recommend

MODEL = os.getenv("COPILOT_MODEL", "claude-sonnet-5-5")
MAX_STEPS = 5

SYSTEM = (
    "You are a data analyst assistant working on ONE uploaded CSV (dataframe `df`). "
    "Use the tools for anything involving numbers. NEVER state a number that did not come from a tool result. "
    "If the user wants a model recommendation but gave no target column, ask which column to predict. "
    "For custom questions, call run_pandas with short pandas code that assigns the final answer to `result`. "
    "For ML concept questions, call search_knowledge and answer only from its results, citing the source file; "
    "if nothing relevant is found, say you don't know. Be concise and use plain language."
)

TOOLS = [
    {"name": "profile_dataset",
     "description": "Get row/column counts, types, missing values, stats, data-quality issues and possible target columns.",
     "input_schema": {"type": "object", "properties": {"target_column": {"type": "string"}}, "required": []}},
    {"name": "recommend_model",
     "description": "Train several candidate ML models with cross-validation and return metrics and the best model.",
     "input_schema": {"type": "object",
                      "properties": {"target_column": {"type": "string"},
                                     "task_type": {"type": "string", "enum": ["classification", "regression"]}},
                      "required": ["target_column"]}},
    {"name": "run_pandas",
     "description": "Run read-only pandas code on `df` (also `pd`, `np`). Assign the answer to `result`. No imports or file access.",
     "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "search_knowledge",
     "description": "Search short notes about ML concepts (metrics, overfitting, imbalance, etc.). Returns chunks with sources.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
]


def run_tool(name: str, args: dict, df: pd.DataFrame) -> dict:
    try:
        if name == "profile_dataset":
            return profile(df, args.get("target_column"))
        if name == "recommend_model":
            return recommend(df, args["target_column"], args.get("task_type"))
        if name == "run_pandas":
            return safe_run(df, args["code"])
        if name == "search_knowledge":
            return search_knowledge(args["query"])
        return {"error": f"unknown tool {name}"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------- formatting helpers
def _tables_from(tool: str, res: dict) -> list[dict]:
    if res.get("error"):
        return []
    if tool == "run_pandas" and res.get("ok", {}).get("type") == "table":
        o = res["ok"]
        return [{"title": f"Result ({min(o['total_rows'], len(o['rows']))} of {o['total_rows']} rows)",
                 "columns": o["columns"], "rows": o["rows"]}]
    if tool == "recommend_model":
        cols = ["model"] + [k for k in res["results"][0] if k not in ("model",) and not k.endswith("_std")]
        return [{"title": "Cross-validated model comparison (5-fold)", "columns": cols,
                 "rows": [[r.get(c) for c in cols] for r in res["results"]]}]
    if tool == "profile_dataset":
        cols = ["column", "type", "missing %", "unique"]
        return [{"title": "Columns", "columns": cols,
                 "rows": [[c["name"], c["dtype"], c["missing_pct"], c["unique"]] for c in res["columns"]]}]
    return []


# ---------------------------------------------------------------- offline answers (templates)
def _answer_profile(res):
    t = (f"The dataset has **{res['rows']:,} rows** and **{res['columns_count']} columns** "
         f"({len(res['numeric_columns'])} numeric, {len(res['categorical_columns'])} categorical) with "
         f"{res['total_missing_cells']:,} missing cells and {res['duplicate_rows']} duplicate rows.")
    if res["issues"]:
        t += "\n\nData-quality notes:\n" + "\n".join(f"- {i}" for i in res["issues"][:8])
    if res.get("target_balance"):
        t += "\n\nTarget balance (%): " + ", ".join(f"{k}: {v}" for k, v in res["target_balance"].items())
    if res["possible_targets"]:
        t += "\n\nColumns that could be a prediction target: " + ", ".join(res["possible_targets"][:6]) + "."
    return t


def _answer_recommend(res):
    if res.get("error"):
        return f"I couldn't run the comparison: {res['error']}"
    b = [r for r in res["results"] if r["model"] == res["best_model"]][0]
    pm = res["primary_metric"]
    t = (f"**{res['best_model']}** is the best fit for predicting **{res['target']}** "
         f"({res['task_type']}), with a cross-validated {pm.upper()} of **{res['best_score']}** "
         f"(±{b.get(pm + '_std', 0)}).\n\n")
    t += "Why:\n" + "\n".join(f"- {r}" for r in res["reasons"])
    if res.get("dropped_columns"):
        t += "\n- Columns removed automatically (ID-like/constant): " + ", ".join(res["dropped_columns"])
    t += "\n\nThis is a quick comparison with default settings, a starting point rather than a final model."
    return t


def _answer_pandas(res):
    if res.get("error"):
        return f"That didn't work: {res['error']}"
    o = res["ok"]
    if o["type"] == "table":
        return f"Here is the result ({o['total_rows']} rows in total)."
    return f"Result: **{o['value']}**"


def _answer_rag(res):
    if not res.get("found"):
        return res.get("message", "I don't have that in my notes.")
    h = res["results"][0]
    body = "\n".join(h["text"].splitlines()[1:]).strip()
    return f"{body}\n\n*Source: {h['source']} - {h['title']}*"


# ---------------------------------------------------------------- offline router
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def _find_columns(msg: str, df: pd.DataFrame) -> list[str]:
    m = " " + _norm(msg) + " "
    found = [(m.find(" " + _norm(c) + " "), c) for c in df.columns if " " + _norm(c) + " " in m]
    return [c for _, c in sorted(found)]


AGG = {"average": "mean", "avg": "mean", "mean": "mean", "sum": "sum", "total": "sum",
       "max": "max", "maximum": "max", "highest": "max", "min": "min", "minimum": "min",
       "lowest": "min", "median": "median", "count": "count"}


def _offline_route(msg: str, df: pd.DataFrame):
    """Returns (tool, args, preface) or (None, None, text_to_user)."""
    low = msg.lower()
    cols = _find_columns(msg, df)

    if re.search(r"\b(which|best|recommend|suitable|suggest)\b.*\b(model|algorithm)\b|\bpredict\b|\bclassif|\bregress", low):
        m = re.search(r"(?:target|predict(?:ing)?|for)\s+(?:the\s+)?([\w .-]+?)(?:[?.,]|$| column| using| with)", msg, re.I)
        target = None
        if m:
            cand = _find_columns(m.group(1), df)
            target = cand[0] if cand else None
        target = target or (cols[0] if cols else None)
        if not target:
            return None, None, ("Which column do you want to predict? For example: "
                                "'Which model should I use to predict Churn?'. "
                                "Columns: " + ", ".join(map(str, df.columns[:15])))
        return "recommend_model", {"target_column": target}, None

    if re.search(r"\b(summar\w*|describe|overview|profile|about this data|quality|missing|info)\b", low):
        return "profile_dataset", {}, None

    # aggregation:  average X by Y   /  total X per Y
    for word, fn in AGG.items():
        if re.search(rf"\b{word}\b", low):
            if fn == "count" and not cols:
                return "run_pandas", {"code": "result = len(df)"}, None
            by = re.search(r"\b(?:by|per|for each|grouped by)\b\s+(.*)", msg, re.I)
            if by and cols:
                by_cols = _find_columns(by.group(1), df)
                before = _find_columns(msg[:by.start()], df)
                if by_cols and before:
                    g, v = by_cols[0], before[0]
                    return "run_pandas", {"code": f"result = df.groupby({g!r})[{v!r}].{fn}().round(2).reset_index()"}, None
                if by_cols and fn == "count":
                    return "run_pandas", {"code": f"result = df[{by_cols[0]!r}].value_counts().reset_index()"}, None
            if cols and not by:
                v = cols[0]
                if pd.api.types.is_numeric_dtype(df[v]):
                    return "run_pandas", {"code": f"result = round(float(df[{v!r}].{fn}()), 3)"}, None

    if re.search(r"\bcorrelat", low):
        return "run_pandas", {"code": "result = df.corr(numeric_only=True).round(2).reset_index()"}, None
    if re.search(r"\b(top|most common|distribution|value counts?|breakdown)\b", low) and cols:
        return "run_pandas", {"code": f"result = df[{cols[0]!r}].value_counts().head(10).reset_index()"}, None
    if re.search(r"\b(how many rows|number of rows|row count|how many records)\b", low):
        return "run_pandas", {"code": "result = len(df)"}, None
    if re.search(r"\b(first|head|sample|show me the data|preview)\b", low):
        return "run_pandas", {"code": "result = df.head(10)"}, None

    if re.search(r"\b(what is|what does|what's|explain|meaning|define|difference|why|how does|mean by)\b", low):
        return "search_knowledge", {"query": msg}, None

    return None, None, ("I can: summarize the data, recommend a model (say which column to predict), "
                        "answer questions like 'average MonthlyCharges by Contract', or explain ML concepts "
                        "like 'what is recall?'.")


ANSWERERS = {"profile_dataset": _answer_profile, "recommend_model": _answer_recommend,
             "run_pandas": _answer_pandas, "search_knowledge": _answer_rag}


def _offline_chat(msg: str, s: dict) -> dict:
    df = s["df"]
    tool, args, text = _offline_route(msg, df)
    if tool is None:
        return {"answer": text, "tool_calls": [], "tables": [], "mode": "offline-rules"}
    res = run_tool(tool, args, df)
    answer = res["error"] if res.get("error") and tool != "run_pandas" else ANSWERERS[tool](res)
    return {"answer": answer, "tables": _tables_from(tool, res), "mode": "offline-rules",
            "tool_calls": [{"tool": tool, "args": args, "code": res.get("code") if tool == "run_pandas" else None,
                            "error": res.get("error")}]}


# ---------------------------------------------------------------- LLM mode
def _llm_available() -> bool:
    if not os.getenv("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401
        return True
    except ImportError:
        return False


def _trim_for_llm(tool: str, res: dict) -> dict:
    """Keep tool results small: send summaries, not raw data (privacy + token cost)."""
    if tool == "profile_dataset":
        r = dict(res)
        r["columns"] = [{k: v for k, v in c.items()} for c in res["columns"][:40]]
        return r
    return res


def _llm_chat(msg: str, s: dict) -> dict:
    import anthropic
    client = anthropic.Anthropic()
    df = s["df"]
    sys_prompt = SYSTEM + f"\nDataset columns: {[str(c) for c in df.columns][:60]}; rows: {len(df)}."
    messages = list(s["history"][-6:]) + [{"role": "user", "content": msg}]
    calls, tables = [], []
    for _ in range(MAX_STEPS):
        resp = client.messages.create(model=MODEL, max_tokens=1000, system=sys_prompt,
                                      tools=TOOLS, messages=messages)
        if resp.stop_reason != "tool_use":
            text = "".join(b.text for b in resp.content if b.type == "text")
            return {"answer": text, "tool_calls": calls, "tables": tables, "mode": f"llm:{MODEL}"}
        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for b in resp.content:
            if b.type == "tool_use":
                out = run_tool(b.name, b.input, df)
                calls.append({"tool": b.name, "args": b.input,
                              "code": out.get("code") if b.name == "run_pandas" else None,
                              "error": out.get("error")})
                tables += _tables_from(b.name, out)
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": json.dumps(_trim_for_llm(b.name, out), default=str)[:12000]})
        messages.append({"role": "user", "content": results})
    return {"answer": "I couldn't finish this request. Please try a simpler question.",
            "tool_calls": calls, "tables": tables, "mode": f"llm:{MODEL}"}


def chat(session_id: str, msg: str) -> dict:
    s = sess.get(session_id)
    if s is None:
        raise KeyError("unknown session")
    try:
        out = _llm_chat(msg, s) if _llm_available() else _offline_chat(msg, s)
    except Exception as e:  # noqa: BLE001  (LLM/network failure -> graceful fallback)
        out = _offline_chat(msg, s)
        out["answer"] = f"(LLM unavailable: {type(e).__name__}; used offline mode)\n\n" + out["answer"]
    s["history"] += [{"role": "user", "content": msg}, {"role": "assistant", "content": out["answer"]}]
    return out
