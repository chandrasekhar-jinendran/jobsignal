"""Posting registry + chunking. Postings are chunked, embedded, and stored."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path


def chunk_text(text: str, size: int = 700, overlap: int = 120) -> list[str]:
    """Split on paragraph boundaries, packing paragraphs up to `size` chars.

    A paragraph longer than `size` is hard-split with `overlap` carryover so
    no chunk exceeds roughly `size` characters.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for p in paragraphs:
        while len(p) > size:
            chunks.append((current + "\n\n" + p[:size]).strip())
            p = p[size - overlap:]
            current = ""
        if len(current) + len(p) + 2 > size and current:
            chunks.append(current)
            current = p
        else:
            current = (current + "\n\n" + p).strip()
    if current:
        chunks.append(current)
    return chunks


class PostingRegistry:
    """JSON-file registry of postings; vector chunks live in the store."""

    def __init__(self, data_dir: Path, store):
        self._path = data_dir / "postings.json"
        self._store = store
        self._postings: dict[str, dict] = {}
        if self._path.exists():
            self._postings = json.loads(self._path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        self._path.write_text(
            json.dumps(self._postings, indent=2), encoding="utf-8"
        )

    def add(self, title: str, text: str, company: str = "") -> dict:
        posting_id = uuid.uuid4().hex[:12]
        chunks = chunk_text(text)
        ids = [f"{posting_id}-{i}" for i in range(len(chunks))]
        metas = [
            {"posting_id": posting_id, "title": title, "company": company, "chunk": i}
            for i in range(len(chunks))
        ]
        self._store.add(ids, chunks, metas)
        record = {
            "id": posting_id,
            "title": title,
            "company": company,
            "n_chunks": len(chunks),
            "added_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self._postings[posting_id] = record
        self._save()
        return record

    def delete(self, posting_id: str) -> bool:
        if posting_id not in self._postings:
            return False
        self._store.delete_by_posting(posting_id)
        del self._postings[posting_id]
        self._save()
        return True

    def list(self) -> list[dict]:
        return sorted(self._postings.values(), key=lambda p: p["added_at"], reverse=True)

    def __len__(self) -> int:
        return len(self._postings)
