"""Sandboxed pandas execution for LLM-written code.

Layers: (1) AST static check, (2) restricted builtins + namespace (df, pd, np only),
(3) separate process with a timeout, (4) output size cap, (5) works on a copy of df.

HONEST LIMITATION: this reduces risk, it is not a perfect sandbox. For production use
containers / a dedicated code-execution service.
"""
import ast
import multiprocessing as mp
import numpy as np
import pandas as pd

TIMEOUT_SECONDS = 8
MAX_ROWS_OUT = 50

BANNED_NODES = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Lambda,
                ast.AsyncFunctionDef, ast.ClassDef, ast.Try, ast.With, ast.Delete)
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "locals",
                "vars", "dir", "getattr", "setattr", "delattr", "breakpoint", "exit", "quit",
                "os", "sys", "subprocess", "builtins"}
ALLOWED_TO_ATTRS = {"to_frame", "to_dict", "to_list", "to_numpy", "to_datetime", "to_period",
                    "to_timestamp", "to_string", "to_numeric", "to_timedelta"}
BANNED_ATTRS = {"eval", "query", "system", "popen", "pipe", "open"}

SAFE_BUILTINS = {n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n)
                 for n in ["len", "range", "sum", "min", "max", "sorted", "round", "abs", "list",
                           "dict", "set", "tuple", "str", "int", "float", "bool", "enumerate", "zip",
                           "any", "all", "map", "filter", "isinstance", "reversed", "print"]}


def check_code(code: str) -> None:
    if len(code) > 2000:
        raise ValueError("Code too long (max 2000 characters).")
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, BANNED_NODES):
            raise ValueError(f"'{type(node).__name__}' statements are not allowed.")
        if isinstance(node, ast.Name):
            if node.id in BANNED_NAMES or node.id.startswith("__"):
                raise ValueError(f"Use of '{node.id}' is not allowed.")
        if isinstance(node, ast.Attribute):
            a = node.attr
            if a.startswith("_"):
                raise ValueError("Access to private/dunder attributes is not allowed.")
            if a in BANNED_ATTRS:
                raise ValueError(f"Attribute '{a}' is not allowed.")
            if a.startswith("read_") or (a.startswith("to_") and a not in ALLOWED_TO_ATTRS):
                raise ValueError(f"Attribute '{a}' (file/IO access) is not allowed.")


def _to_jsonable(obj):
    if isinstance(obj, pd.Series):
        obj = obj.reset_index() if obj.index.name or not isinstance(obj.index, pd.RangeIndex) else obj.to_frame()
    if isinstance(obj, pd.DataFrame):
        total = len(obj)
        out = obj.head(MAX_ROWS_OUT)
        out.columns = [str(c) for c in out.columns]
        return {"type": "table", "columns": list(out.columns), "total_rows": total,
                "rows": out.astype(object).where(out.notna(), None).values.tolist()}
    if isinstance(obj, (np.generic,)):
        return {"type": "value", "value": obj.item()}
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return {"type": "value", "value": obj}
    if isinstance(obj, (list, tuple, set)):
        return {"type": "value", "value": [x.item() if isinstance(x, np.generic) else x for x in list(obj)[:200]]}
    if isinstance(obj, dict):
        return {"type": "value", "value": {str(k): (v.item() if isinstance(v, np.generic) else v)
                                           for k, v in list(obj.items())[:200]}}
    return {"type": "value", "value": str(obj)[:2000]}


def _worker(code, df, queue):
    try:
        ns = {"df": df, "pd": pd, "np": np}
        exec(compile(code, "<llm_code>", "exec"), {"__builtins__": SAFE_BUILTINS}, ns)
        if "result" not in ns:
            queue.put({"error": "Your code must assign the final answer to a variable named 'result'."})
            return
        queue.put({"ok": _to_jsonable(ns["result"])})
    except Exception as e:  # noqa: BLE001
        queue.put({"error": f"{type(e).__name__}: {str(e)[:300]}"})


def safe_run(df: pd.DataFrame, code: str) -> dict:
    try:
        check_code(code)
    except (SyntaxError, ValueError) as e:
        return {"error": f"Rejected by safety check: {e}", "code": code}
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(code, df.copy(), q))
    p.start()
    p.join(TIMEOUT_SECONDS)
    if p.is_alive():
        p.terminate()
        p.join()
        return {"error": f"Timed out after {TIMEOUT_SECONDS}s.", "code": code}
    try:
        res = q.get(timeout=2)
    except Exception:  # noqa: BLE001
        return {"error": "Code produced no result.", "code": code}
    res["code"] = code
    return res
