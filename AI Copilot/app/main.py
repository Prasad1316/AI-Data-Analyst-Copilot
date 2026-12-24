import io
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import orchestrator, session
from .tools.profiler import profile
from .tools.recommender import recommend

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 10 * 1024 * 1024
MAX_ROWS = 200_000

app = FastAPI(title="AI Data Analyst Copilot", version="0.1.0")


class ChatRequest(BaseModel):
    session_id: str
    message: str


class RecommendRequest(BaseModel):
    session_id: str
    target_column: str
    task_type: str | None = None


def _get(sid: str) -> dict:
    s = session.get(sid)
    if s is None:
        raise HTTPException(404, "Unknown or expired session. Upload a CSV first.")
    return s


def _new_session(df: pd.DataFrame, name: str) -> dict:
    if df.shape[1] < 2:
        raise HTTPException(400, "CSV needs at least 2 columns.")
    sid = session.create(df, name)
    return {"session_id": sid, "filename": name, "rows": len(df),
            "columns": [str(c) for c in df.columns], "preview": df.head(5).astype(object).where(df.head(5).notna(), None).values.tolist()}


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "llm_mode": orchestrator._llm_available()}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(400, "Only .csv files are allowed.")
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "File too large (max 10 MB).")
    try:
        df = pd.read_csv(io.BytesIO(raw), nrows=MAX_ROWS)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Could not parse CSV: {e}")
    return _new_session(df, file.filename)


@app.post("/sample")
def sample():
    path = ROOT / "sample_data" / "churn_sample.csv"
    return _new_session(pd.read_csv(path), path.name)


@app.get("/profile/{session_id}")
def get_profile(session_id: str, target: str | None = None):
    return profile(_get(session_id)["df"], target)


@app.post("/recommend-model")
def recommend_model(req: RecommendRequest):
    return recommend(_get(req.session_id)["df"], req.target_column, req.task_type)


@app.post("/chat")
def chat(req: ChatRequest):
    _get(req.session_id)
    if not req.message.strip():
        raise HTTPException(400, "Empty message.")
    return orchestrator.chat(req.session_id, req.message.strip()[:1000])
