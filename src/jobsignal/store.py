"""Vector store abstraction with two backends.

- ChromaStore: persistent ChromaDB collection (pip install chromadb).
- SimpleVectorStore: built-in, zero-dependency hashing-trick embeddings with
  cosine similarity, persisted to a JSON file. Keeps the app (and tests)
  runnable offline with nothing but the base requirements.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

_DIMS = 512
_TOKEN_RE = re.compile(r"[a-z0-9+#.]+")


@dataclass
class Hit:
    id: str
    text: str
    metadata: dict
    score: float  # higher is better


def _tokens(text: str) -> list[str]:
    # Strip sentence punctuation so "skills." matches "skills",
    # while keeping interior dots ("node.js") and suffixes ("c++", "c#").
    toks = (t.strip(".") for t in _TOKEN_RE.findall(text.lower()))
    return [t for t in toks if t]


def _embed(text: str) -> list[float]:
    """Hashing-trick bag-of-words embedding, L2-normalised."""
    vec = [0.0] * _DIMS
    for tok in _tokens(text):
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        vec[h % _DIMS] += 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


class SimpleVectorStore:
    """In-memory cosine-similarity store with JSON persistence."""

    def __init__(self, data_dir: Path):
        self._path = data_dir / "simple_store.json"
        self._rows: list[dict] = []
        if self._path.exists():
            self._rows = json.loads(self._path.read_text(encoding="utf-8"))

    def add(self, ids: list[str], texts: list[str], metadatas: list[dict]) -> None:
        for i, t, m in zip(ids, texts, metadatas):
            self._rows.append({"id": i, "text": t, "metadata": m, "vec": _embed(t)})
        self._path.write_text(json.dumps(self._rows), encoding="utf-8")

    def delete_by_posting(self, posting_id: str) -> None:
        self._rows = [r for r in self._rows if r["metadata"].get("posting_id") != posting_id]
        self._path.write_text(json.dumps(self._rows), encoding="utf-8")

    def query(self, text: str, k: int) -> list[Hit]:
        q = _embed(text)
        scored = [
            (sum(a * b for a, b in zip(q, r["vec"])), r) for r in self._rows
        ]
        scored.sort(key=lambda s: s[0], reverse=True)
        return [
            Hit(id=r["id"], text=r["text"], metadata=r["metadata"], score=round(s, 4))
            for s, r in scored[:k]
            if s > 0
        ]

    @property
    def count(self) -> int:
        return len(self._rows)


class ChromaStore:
    """Persistent ChromaDB collection. Raises ImportError if chromadb missing."""

    def __init__(self, data_dir: Path):
        import chromadb  # noqa: deferred import — optional dependency

        self._client = chromadb.PersistentClient(path=str(data_dir / "chroma"))
        self._col = self._client.get_or_create_collection("postings")

    def add(self, ids: list[str], texts: list[str], metadatas: list[dict]) -> None:
        self._col.add(ids=ids, documents=texts, metadatas=metadatas)

    def delete_by_posting(self, posting_id: str) -> None:
        self._col.delete(where={"posting_id": posting_id})

    def query(self, text: str, k: int) -> list[Hit]:
        res = self._col.query(query_texts=[text], n_results=k)
        hits = []
        for i, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            hits.append(Hit(id=i, text=doc, metadata=dict(meta), score=round(1 - dist, 4)))
        return hits

    @property
    def count(self) -> int:
        return self._col.count()


def make_store(backend: str, data_dir: Path):
    """Pick the vector store: explicit env choice, else chroma if available."""
    if backend == "simple":
        return SimpleVectorStore(data_dir)
    if backend == "chroma":
        return ChromaStore(data_dir)
    try:
        return ChromaStore(data_dir)
    except ImportError:
        return SimpleVectorStore(data_dir)
