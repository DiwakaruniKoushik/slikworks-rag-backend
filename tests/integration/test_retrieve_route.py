# tests/integration/test_retrieve_route.py
"""
Route specs for POST /api/v1/retrieve and the health endpoints.

Tier: integration (full ASGI in-process via httpx ASGITransport). The `client`
fixture (conftest) pre-seeds the fake singletons, so requests exercise the real
route -> real retrieve() -> real build_context_block() path, only the two SDK
singletons are faked. ASGITransport does NOT run lifespan, so main.py warm-up
never fires (consistent with main being omitted from coverage).

Auth: INTERNAL_SECRET defaults to "" (config default), so the route takes the
local-dev skip path and no header is needed. The secret-enforced path is
covered in the security tier.

Under test:
  - 200 happy path: chunks above threshold -> context_block + chunks +
    rag_used=true + chunks_returned + timed_out=false.
  - Empty result -> "" context_block, rag_used=false, chunks_returned=0.
  - Timeout -> rag_used=false, timed_out=true, empty block (graceful fallback).
  - standard=iso21448 request flows through to the SOTIF filter + header.
  - Request validation (422) on bad top_k / score_threshold / missing query.
  - Response schema keys present and typed.
  - GET /api/v1/retrieve/health and GET /health static shape.
"""

import pytest

from app.config import settings

pytestmark = pytest.mark.integration


# =============================================================================
# HAPPY PATH
# =============================================================================

async def test_retrieve_returns_context_block_and_chunks(client, seed_singletons, monkeypatch, make_match):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    seed_singletons.index.matches = [
        make_match("c1", 0.90, text="Fault detection requirement text.",
                   clause="6.4.3", content_type="requirement", part=3),
        make_match("c2", 0.85, text="Related note text.",
                   clause="6.4.4", content_type="note", part=3),
    ]
    resp = await client.post("/api/v1/retrieve", json={
        "query": "how to detect faults",
        "standard": "iso26262",
        "score_threshold": 0.80,
        "caller": "hara",
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["rag_used"] is True
    assert body["timed_out"] is False
    assert body["chunks_returned"] == 2
    assert len(body["chunks"]) == 2
    assert "--- ISO 26262 REFERENCE CONTEXT ---" in body["context_block"]
    assert "Fault detection requirement text." in body["context_block"]
    assert body["chunks"][0]["chunk_id"] == "c1"


async def test_retrieve_iso21448_flows_through_to_sotif(client, seed_singletons, monkeypatch, make_match):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    seed_singletons.index.matches = [
        make_match("s1", 0.88, text="SOTIF activity guidance.",
                   clause="6.3", content_type="requirement", standard="iso21448"),
    ]
    resp = await client.post("/api/v1/retrieve", json={
        "query": "sotif unknown scenarios",
        "standard": "iso21448",
        "caller": "hara",
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["rag_used"] is True
    assert "--- ISO 21448 (SOTIF) REFERENCE CONTEXT ---" in body["context_block"]
    # The request routed to the SOTIF standard filter, not the part filter.
    assert seed_singletons.index.query_calls[0]["filter"] == {"standard": {"$eq": "iso21448"}}


# =============================================================================
# EMPTY / FALLBACK RESULTS
# =============================================================================

async def test_retrieve_empty_result_reports_rag_not_used(client, seed_singletons, monkeypatch):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    seed_singletons.index.matches = []  # nothing comes back
    resp = await client.post("/api/v1/retrieve", json={"query": "no hits", "caller": "hara"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["context_block"] == ""
    assert body["rag_used"] is False
    assert body["chunks_returned"] == 0
    assert body["chunks"] == []
    assert body["timed_out"] is False


async def test_retrieve_disabled_reports_rag_not_used(client, monkeypatch):
    monkeypatch.setattr(settings, "RAG_ENABLED", False)
    resp = await client.post("/api/v1/retrieve", json={"query": "anything", "caller": "hara"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["rag_used"] is False
    assert body["context_block"] == ""
    assert body["timed_out"] is False


async def test_retrieve_timeout_reports_graceful_fallback(client, seed_singletons, monkeypatch):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    monkeypatch.setattr(settings, "RAG_RETRIEVAL_TIMEOUT_MS", 50)
    seed_singletons.voyage.delay = 0.5  # exceeds 50ms -> TimeoutError -> ([], True)
    resp = await client.post("/api/v1/retrieve", json={"query": "slow", "caller": "hara"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["rag_used"] is False
    assert body["timed_out"] is True
    assert body["context_block"] == ""


async def test_retrieve_backend_error_reports_rag_not_used(client, seed_singletons, monkeypatch):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    seed_singletons.index.exc = RuntimeError("pinecone down")
    resp = await client.post("/api/v1/retrieve", json={"query": "boom", "caller": "hara"})
    # retrieve() swallows the exception -> route still returns 200 with empty result.
    assert resp.status_code == 200
    body = resp.json()
    assert body["rag_used"] is False
    assert body["timed_out"] is False
    assert body["context_block"] == ""


# =============================================================================
# REQUEST VALIDATION (422)
# =============================================================================

async def test_missing_query_is_422(client):
    resp = await client.post("/api/v1/retrieve", json={"caller": "hara"})
    assert resp.status_code == 422


async def test_top_k_above_max_is_422(client):
    resp = await client.post("/api/v1/retrieve", json={"query": "q", "top_k": 21})
    assert resp.status_code == 422


async def test_top_k_below_min_is_422(client):
    resp = await client.post("/api/v1/retrieve", json={"query": "q", "top_k": 0})
    assert resp.status_code == 422


async def test_score_threshold_above_one_is_422(client):
    resp = await client.post("/api/v1/retrieve", json={"query": "q", "score_threshold": 1.5})
    assert resp.status_code == 422


async def test_score_threshold_below_zero_is_422(client):
    resp = await client.post("/api/v1/retrieve", json={"query": "q", "score_threshold": -0.1})
    assert resp.status_code == 422


# =============================================================================
# DEFAULTS - request minimal body, defaults applied server-side
# =============================================================================

async def test_minimal_body_uses_defaults(client, seed_singletons, monkeypatch, make_match):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    monkeypatch.setattr(settings, "RAG_TOP_K", 5)
    seed_singletons.index.matches = []
    resp = await client.post("/api/v1/retrieve", json={"query": "only query"})
    assert resp.status_code == 200
    # standard defaulted to iso26262 -> part filter; top_k defaulted to setting.
    call = seed_singletons.index.query_calls[0]
    assert call["filter"] == {"part": {"$in": [1, 3]}}
    assert call["top_k"] == 5


# =============================================================================
# RESPONSE SCHEMA
# =============================================================================

async def test_response_has_all_schema_keys(client, seed_singletons, monkeypatch, make_match):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    seed_singletons.index.matches = [
        make_match("c1", 0.90, text="t", clause="6.4", content_type="requirement", part=3),
    ]
    resp = await client.post("/api/v1/retrieve", json={"query": "q", "score_threshold": 0.1})
    body = resp.json()
    assert set(body.keys()) == {
        "context_block", "chunks", "rag_used", "chunks_returned", "timed_out",
    }
    chunk = body["chunks"][0]
    assert set(chunk.keys()) == {
        "chunk_id", "score", "text", "clause", "content_type", "part", "standard",
    }


# =============================================================================
# HEALTH
# =============================================================================

async def test_retrieve_health(client, monkeypatch):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    resp = await client.get("/api/v1/retrieve/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["rag_enabled"] is True
    assert body["embedding_model"] == settings.EMBEDDING_MODEL
    assert body["pinecone_index"] == settings.PINECONE_INDEX_NAME


async def test_root_and_health_endpoints(client):
    r1 = await client.get("/")
    assert r1.status_code == 200
    assert "running" in r1.json()["message"].lower()

    r2 = await client.get("/health")
    assert r2.status_code == 200
    assert r2.json()["status"] == "healthy"