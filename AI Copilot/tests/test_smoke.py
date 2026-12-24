import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.tools.pandas_runner import safe_run

client = TestClient(app)
DF = pd.DataFrame({"a": [1, 2, 3, 4], "b": ["x", "y", "x", "y"]})


def _sample():
    return client.post("/sample").json()["session_id"]


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_upload_rejects_non_csv():
    r = client.post("/upload", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_profile_and_recommend():
    sid = _sample()
    p = client.get(f"/profile/{sid}", params={"target": "Churn"}).json()
    assert p["rows"] == 3000 and "Churn" in p["possible_targets"]
    assert p["target_balance"]["Yes"] < 30
    r = client.post("/recommend-model", json={"session_id": sid, "target_column": "Churn"}).json()
    assert r["best_model"] and r["primary_metric"] == "f1" and "CustomerID" in r["dropped_columns"]


def test_chat_routes():
    sid = _sample()
    c = lambda m: client.post("/chat", json={"session_id": sid, "message": m}).json()
    assert c("Summarize this dataset")["tool_calls"][0]["tool"] == "profile_dataset"
    assert c("which model should I use to predict Churn?")["tool_calls"][0]["tool"] == "recommend_model"
    out = c("average MonthlyCharges by Contract")
    assert out["tool_calls"][0]["tool"] == "run_pandas" and out["tables"]
    assert c("what is recall?")["tool_calls"][0]["tool"] == "search_knowledge"
    assert c("tell me a joke")["tool_calls"] == []


def test_sandbox_blocks_attacks():
    for bad in ["import os\nresult = 1", "result = open('/etc/passwd').read()",
                "result = df.__class__", "result = pd.read_csv('x.csv')",
                "result = eval('1+1')", "df.to_csv('out.csv')\nresult = 1"]:
        assert "error" in safe_run(DF, bad), bad


def test_sandbox_timeout_and_ok():
    assert safe_run(DF, "result = df['a'].sum()")["ok"]["value"] == 10
    assert "Timed out" in safe_run(DF, "x = 0\nwhile True:\n    x += 1\nresult = x")["error"]
