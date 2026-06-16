"""End-to-end tests in stub mode: ingest → retrieve → chat over the API."""

import os
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

JD_RAG = """We are hiring a GenAI Engineer.

You will build retrieval-augmented generation (RAG) pipelines with vector
databases such as pgvector and Pinecone, and deploy FastAPI services.

Requirements: Python, embeddings, semantic search, prompt engineering."""

JD_VOICE = """Voice AI Engineer wanted.

Build conversational voice agents using Vapi and LiveKit with low latency.

Requirements: Python, real-time audio, prompt engineering, FastAPI."""


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("JOBSIGNAL_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("JOBSIGNAL_STORE", "simple")
    for var in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "JOBSIGNAL_PROVIDER"):
        monkeypatch.delenv(var, raising=False)
    from fastapi.testclient import TestClient
    from jobsignal.app import create_app

    return TestClient(create_app())


def _add(client, title, text):
    r = client.post("/api/postings", json={"title": title, "text": text})
    assert r.status_code == 201
    return r.json()


def test_health_starts_in_stub_mode(client):
    h = client.get("/api/health").json()
    assert h["mode"] == "stub"
    assert h["postings"] == 0


def test_ingest_and_list(client):
    rec = _add(client, "GenAI Engineer", JD_RAG)
    assert rec["n_chunks"] >= 1
    listed = client.get("/api/postings").json()
    assert [p["id"] for p in listed] == [rec["id"]]


def test_chat_retrieves_relevant_posting(client):
    _add(client, "GenAI Engineer", JD_RAG)
    _add(client, "Voice AI Engineer", JD_VOICE)
    res = client.post("/api/chat", json={"question": "Which posting mentions vector databases and RAG?"}).json()
    assert res["mode"] == "stub"
    assert res["sources"], "expected retrieved sources"
    # The RAG posting should rank first for a vector-database question.
    assert res["sources"][0]["title"] == "GenAI Engineer"
    assert "GenAI Engineer" in res["answer"]


def test_delete_posting_removes_chunks(client):
    rec = _add(client, "Voice AI Engineer", JD_VOICE)
    assert client.delete(f"/api/postings/{rec['id']}").status_code == 204
    h = client.get("/api/health").json()
    assert h["postings"] == 0 and h["chunks"] == 0
    res = client.post("/api/chat", json={"question": "voice agents Vapi"}).json()
    assert res["sources"] == []


def test_chunking_long_text():
    from jobsignal.ingest import chunk_text

    text = "word " * 1000
    chunks = chunk_text(text)
    assert len(chunks) > 1
    assert all(len(c) <= 900 for c in chunks)


def test_provider_resolution(monkeypatch):
    from jobsignal.config import Settings

    for var in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "JOBSIGNAL_PROVIDER"):
        monkeypatch.delenv(var, raising=False)
    assert Settings().provider == "stub"

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-x")
    assert Settings().provider == "claude"

    # A Gemini key wins over Claude under auto-detection.
    monkeypatch.setenv("GEMINI_API_KEY", "g-x")
    assert Settings().provider == "gemini"

    # Explicit override beats key presence.
    monkeypatch.setenv("JOBSIGNAL_PROVIDER", "stub")
    assert Settings().provider == "stub"
