"""In-memory session store: session_id -> dataset + chat history.

Prototype choice: a dict. For production, swap for Redis / disk storage.
"""
import time
import uuid
import pandas as pd

TTL_SECONDS = 60 * 60  # sessions expire after 1 hour
_SESSIONS: dict[str, dict] = {}


def _cleanup():
    now = time.time()
    for sid in [s for s, v in _SESSIONS.items() if now - v["created"] > TTL_SECONDS]:
        del _SESSIONS[sid]


def create(df: pd.DataFrame, filename: str) -> str:
    _cleanup()
    sid = str(uuid.uuid4())
    _SESSIONS[sid] = {"df": df, "filename": filename, "created": time.time(), "history": []}
    return sid


def get(sid: str) -> dict | None:
    _cleanup()
    return _SESSIONS.get(sid)
