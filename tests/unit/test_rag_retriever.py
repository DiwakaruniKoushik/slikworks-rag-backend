# tests/unit/test_rag_retriever.py
"""
Specs for app.services.rag_retriever.retrieve and its helpers.

Seam: _voyage_client / _pinecone_index module globals, seeded with sync fakes
via the seed_singletons fixture (conftest). The retriever calls both SDKs
through run_in_executor, so the fakes are plain sync objects.

Under test:
  - RAG_ENABLED=false -> ([], False) with no client calls (gate short-circuit).
  - _build_metadata_filter routing: iso21448 -> standard filter; iso26262 ->
    part filter (default [1,3] or caller parts); via retrieve() side effects.
  - Score threshold: matches below threshold dropped; default vs override.
  - Metadata mapping into RetrievedChunk: part int-cast when present, None when
    absent; standard defaults iso26262; match.metadata=None handled.
  - Fallback arms: timeout -> ([], True); inner exception -> ([], False).
  - Query kwargs (top_k, filter, include_metadata) passed through to index.query.
  - retrieve() never raises.

These are async tests (retrieve is a coroutine); asyncio_mode=auto runs them.
"""

import asyncio

import pytest

from app.config import settings
from app.services import rag_retriever
from app.services.rag_retriever import retrieve, _build_metadata_filter


# =============================================================================
# _build_metadata_filter - pure routing (no seam needed)
# =============================================================================

def test_filter_iso21448_uses_standard_filter():
    f = _build_metadata_filter("iso21448", None)
    assert f == {"standard": {"$eq": "iso21448"}}


def test_filter_iso26262_default_parts():
    f = _build_metadata_filter("iso26262", None)
    assert f == {"part": {"$in": [1, 3]}}


def test_filter_iso26262_caller_parts_override():
    f = _build_metadata_filter("iso26262", [2, 4])
    assert f == {"part": {"$in": [2, 4]}}


def test_filter_unknown_standard_routes_to_part_filter():
    # Documents current behaviour: anything != "iso21448" -> part filter.
    # (This is the parked "standard unvalidated" decision, characterized here.)
    f = _build_metadata_filter("iso99999", None)
    assert f == {"part": {"$in": [1, 3]}}


# =============================================================================
# RAG_ENABLED gate
# =============================================================================

async def test_disabled_returns_empty_no_calls(monkeypatch, seed_singletons):
    monkeypatch.setattr(settings, "RAG_ENABLED", False)
    chunks, timed_out = await retrieve("query text", caller="unit")
    assert chunks == []
    assert timed_out is False
    # Gate short-circuits before touching either client.
    assert seed_singletons.voyage.calls == []
    assert seed_singletons.index.query_calls == []


# =============================================================================
# Happy path + threshold
# =============================================================================

async def test_returns_chunks_above_threshold(monkeypatch, seed_singletons, make_match):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    seed_singletons.index.matches = [
        make_match("c1", 0.90, text="high", clause="6.4.3",
                   content_type="requirement", part=3),
        make_match("c2", 0.85, text="also high", clause="6.4.4",
                   content_type="note", part=3),
    ]
    chunks, timed_out = await retrieve(
        "query", standard="iso26262", score_threshold=0.80, caller="unit"
    )
    assert timed_out is False
    assert [c.chunk_id for c in chunks] == ["c1", "c2"]
    assert chunks[0].score == 0.90
    assert chunks[0].text == "high"


async def test_below_threshold_matches_dropped(monkeypatch, seed_singletons, make_match):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    seed_singletons.index.matches = [
        make_match("hi", 0.90, text="keep", clause="1.1",
                   content_type="requirement", part=1),
        make_match("lo", 0.50, text="drop", clause="1.2",
                   content_type="note", part=1),
    ]
    chunks, _ = await retrieve("query", score_threshold=0.80, caller="unit")
    ids = [c.chunk_id for c in chunks]
    assert ids == ["hi"]
    assert "lo" not in ids


async def test_score_rounded_to_four_dp(monkeypatch, seed_singletons, make_match):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    seed_singletons.index.matches = [
        make_match("c1", 0.876543, text="t", clause="1.1",
                   content_type="requirement", part=1),
    ]
    chunks, _ = await retrieve("query", score_threshold=0.10, caller="unit")
    assert chunks[0].score == 0.8765


# =============================================================================
# Metadata mapping
# =============================================================================

async def test_iso26262_part_cast_to_int(monkeypatch, seed_singletons, make_match):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    # Pinecone can return numeric metadata as float; retriever int()-casts.
    seed_singletons.index.matches = [
        make_match("c1", 0.90, text="t", clause="6.4",
                   content_type="requirement", part=3.0, standard="iso26262"),
    ]
    chunks, _ = await retrieve("query", score_threshold=0.10, caller="unit")
    assert chunks[0].part == 3
    assert isinstance(chunks[0].part, int)


async def test_iso21448_part_absent_maps_to_none(monkeypatch, seed_singletons, make_match):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    # No 'part' key in metadata -> part=None; standard read from metadata.
    seed_singletons.index.matches = [
        make_match("c1", 0.90, text="t", clause="6.3",
                   content_type="requirement", standard="iso21448"),
    ]
    chunks, _ = await retrieve("query", standard="iso21448",
                               score_threshold=0.10, caller="unit")
    assert chunks[0].part is None
    assert chunks[0].standard == "iso21448"


async def test_standard_defaults_iso26262_when_absent(monkeypatch, seed_singletons, make_match):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    # Old vectors have no 'standard' metadata -> default iso26262.
    seed_singletons.index.matches = [
        make_match("c1", 0.90, text="t", clause="6.4",
                   content_type="requirement", part=3),  # no standard kwarg
    ]
    chunks, _ = await retrieve("query", score_threshold=0.10, caller="unit")
    assert chunks[0].standard == "iso26262"


async def test_match_metadata_none_handled(monkeypatch, seed_singletons, make_match):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    # make_match with no metadata kwargs -> match.metadata is None.
    # Retriever guards with `meta = match.metadata or {}` -> empty-string defaults.
    seed_singletons.index.matches = [make_match("c1", 0.90)]
    chunks, _ = await retrieve("query", score_threshold=0.10, caller="unit")
    assert len(chunks) == 1
    assert chunks[0].text == ""
    assert chunks[0].clause == ""
    assert chunks[0].content_type == ""
    assert chunks[0].part is None
    assert chunks[0].standard == "iso26262"


# =============================================================================
# Filter routing via retrieve() side effect (query_calls records filter)
# =============================================================================

async def test_retrieve_iso21448_sends_standard_filter(monkeypatch, seed_singletons, make_match):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    seed_singletons.index.matches = []
    await retrieve("query", standard="iso21448", caller="unit")
    assert seed_singletons.index.query_calls[0]["filter"] == {"standard": {"$eq": "iso21448"}}


async def test_retrieve_iso26262_sends_part_filter(monkeypatch, seed_singletons, make_match):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    seed_singletons.index.matches = []
    await retrieve("query", standard="iso26262", parts=[2, 4], caller="unit")
    assert seed_singletons.index.query_calls[0]["filter"] == {"part": {"$in": [2, 4]}}


async def test_retrieve_default_standard_is_iso26262(monkeypatch, seed_singletons, make_match):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    seed_singletons.index.matches = []
    await retrieve("query", caller="unit")  # no standard -> iso26262 default
    assert seed_singletons.index.query_calls[0]["filter"] == {"part": {"$in": [1, 3]}}


async def test_top_k_override_passed_to_query(monkeypatch, seed_singletons, make_match):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    seed_singletons.index.matches = []
    await retrieve("query", top_k=17, caller="unit")
    assert seed_singletons.index.query_calls[0]["top_k"] == 17
    assert seed_singletons.index.query_calls[0]["include_metadata"] is True


async def test_top_k_defaults_to_setting(monkeypatch, seed_singletons, make_match):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    monkeypatch.setattr(settings, "RAG_TOP_K", 9)
    seed_singletons.index.matches = []
    await retrieve("query", caller="unit")
    assert seed_singletons.index.query_calls[0]["top_k"] == 9


# =============================================================================
# Fallback arms - never raises
# =============================================================================

async def test_timeout_returns_empty_true(monkeypatch, seed_singletons):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    monkeypatch.setattr(settings, "RAG_RETRIEVAL_TIMEOUT_MS", 50)  # 0.05s
    # Voyage embed sleeps 0.5s > timeout -> asyncio.wait_for raises TimeoutError.
    seed_singletons.voyage.delay = 0.5
    chunks, timed_out = await retrieve("query", caller="unit")
    assert chunks == []
    assert timed_out is True


async def test_inner_exception_returns_empty_false(monkeypatch, seed_singletons):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    # Pinecone query raises -> caught by outer `except Exception` -> ([], False).
    seed_singletons.index.exc = RuntimeError("pinecone exploded")
    chunks, timed_out = await retrieve("query", caller="unit")
    assert chunks == []
    assert timed_out is False


async def test_embed_exception_returns_empty_false(monkeypatch, seed_singletons):
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    seed_singletons.voyage.exc = RuntimeError("voyage exploded")
    chunks, timed_out = await retrieve("query", caller="unit")
    assert chunks == []
    assert timed_out is False