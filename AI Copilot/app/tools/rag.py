"""Tiny RAG over markdown notes. Retrieval uses TF-IDF (works offline, no model download).
Upgrade path: swap TfidfVectorizer for sentence-transformers embeddings + ChromaDB."""
import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KNOWLEDGE_DIR = Path(__file__).resolve().parents[2] / "knowledge"
MIN_SCORE = 0.12  # below this we say "I don't know"

_chunks: list[dict] = []
_vec = None
_matrix = None


def _load():
    global _vec, _matrix
    if _chunks:
        return
    for f in sorted(KNOWLEDGE_DIR.glob("*.md")):
        text = f.read_text(encoding="utf-8")
        for part in re.split(r"\n(?=## )", text):
            part = part.strip()
            if len(part) > 40:
                title = part.splitlines()[0].lstrip("# ").strip()
                _chunks.append({"source": f.name, "title": title, "text": part})
    _vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2))
    _matrix = _vec.fit_transform([c["title"] + " " + c["title"] + " " + c["text"] for c in _chunks])


def search_knowledge(query: str, k: int = 2) -> dict:
    _load()
    if not _chunks:
        return {"found": False, "message": "Knowledge base is empty."}
    scores = cosine_similarity(_vec.transform([query]), _matrix)[0]
    order = scores.argsort()[::-1][:k]
    hits = [{"source": _chunks[i]["source"], "title": _chunks[i]["title"],
             "text": _chunks[i]["text"], "score": round(float(scores[i]), 3)}
            for i in order if scores[i] >= MIN_SCORE]
    if not hits:
        return {"found": False, "message": "I don't have that in my notes."}
    return {"found": True, "results": hits}
