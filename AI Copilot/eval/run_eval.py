"""Runs the question set and reports: correct-tool rate and answer-content rate."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient  # noqa: E402
from app.main import app  # noqa: E402

client = TestClient(app)
sid = client.post("/sample").json()["session_id"]
qs = json.loads((Path(__file__).parent / "questions.json").read_text())
tool_ok = content_ok = 0
for item in qs:
    out = client.post("/chat", json={"session_id": sid, "message": item["q"]}).json()
    used = out["tool_calls"][0]["tool"] if out["tool_calls"] else None
    blob = out["answer"] + json.dumps(out.get("tables", [])) + json.dumps(out["tool_calls"])
    t = used == item["tool"]
    c = all(s.lower() in blob.lower() for s in item["must_contain"])
    tool_ok += t
    content_ok += c
    print(("PASS" if t and c else "FAIL"), "|", item["q"], "->", used)
n = len(qs)
print(f"\nCorrect tool chosen: {tool_ok}/{n} ({100*tool_ok/n:.0f}%)")
print(f"Answer content check: {content_ok}/{n} ({100*content_ok/n:.0f}%)")
