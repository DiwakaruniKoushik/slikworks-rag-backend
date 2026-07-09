# tests/unit/test_prompt_builder.py
"""
Specs for app.services.rag_prompt_builder.build_context_block.

Under test:
  - Empty input -> "" (caller guard contract).
  - ISO 26262 header/footer + per-chunk line format (Part N, Clause, type, score).
  - ISO 21448 header/footer + per-chunk line format (no Part label).
  - part=None on a 26262 chunk -> Part label omitted, no "Part None".
  - Header/footer chosen from chunks[0].standard.
  - Score formatted to 4 dp.
  - Token-budget truncation at chunk boundaries.
  - Bug #2 (xfail): once a chunk overflows the budget the loop `continue`s
    instead of `break`ing, so a later smaller (lower-score) chunk still gets
    included -> relevance inversion + numbering gap.

RetrievedChunk requires: chunk_id, score, text, clause, content_type
(part optional, standard defaults "iso26262"). _chunk() builds valid ones.
"""

import pytest

from app.models.schemas import RetrievedChunk
from app.services.rag_prompt_builder import build_context_block
from app.config import settings


def _chunk(text, *, score=0.80, clause="6.4.3", content_type="requirement",
           part=3, standard="iso26262", chunk_id="c1"):
    return RetrievedChunk(
        chunk_id=chunk_id,
        score=score,
        text=text,
        clause=clause,
        content_type=content_type,
        part=part,
        standard=standard,
    )


# =============================================================================
# EMPTY
# =============================================================================

def test_empty_chunks_returns_empty_string():
    # Caller guards with `if context_block:` - must be falsy, not a bare header.
    assert build_context_block([]) == ""


# =============================================================================
# ISO 26262 FORMAT
# =============================================================================

def test_iso26262_header_and_footer_present():
    block = build_context_block([_chunk("some requirement text")])
    assert "--- ISO 26262 REFERENCE CONTEXT ---" in block
    assert "--- END ISO 26262 REFERENCE CONTEXT ---" in block
    assert "SOTIF" not in block


def test_iso26262_chunk_line_has_part_clause_type_score():
    block = build_context_block([
        _chunk("body", score=0.8821, clause="6.4.3", content_type="requirement", part=3)
    ])
    # [1] Part 3, Clause 6.4.3 (requirement) | Score: 0.8821
    assert "[1] Part 3, Clause 6.4.3 (requirement) | Score: 0.8821" in block
    assert "body" in block


def test_iso26262_part_none_omits_part_label():
    block = build_context_block([_chunk("body", clause="3.76", part=None)])
    assert "Part None" not in block
    # Falls back to "[1] Clause 3.76 ..." with no "Part" prefix.
    assert "[1] Clause 3.76 (requirement)" in block


def test_score_formatted_to_four_decimals():
    block = build_context_block([_chunk("body", score=0.8)])
    assert "Score: 0.8000" in block


# =============================================================================
# ISO 21448 FORMAT
# =============================================================================

def test_iso21448_header_and_footer_present():
    block = build_context_block([
        _chunk("sotif text", standard="iso21448", clause="6.3", part=None)
    ])
    assert "--- ISO 21448 (SOTIF) REFERENCE CONTEXT ---" in block
    assert "--- END ISO 21448 (SOTIF) REFERENCE CONTEXT ---" in block
    assert "ISO 26262 REFERENCE" not in block


def test_iso21448_chunk_line_has_no_part_label():
    block = build_context_block([
        _chunk("sotif text", score=0.8712, standard="iso21448",
               clause="6.3", content_type="requirement", part=None)
    ])
    # [1] Clause 6.3 (requirement) | Score: 0.8712  - no "Part" token anywhere.
    assert "[1] Clause 6.3 (requirement) | Score: 0.8712" in block
    assert "Part" not in block


def test_header_chosen_from_first_chunk_standard():
    # First chunk's standard drives header/footer selection.
    block = build_context_block([
        _chunk("first", standard="iso21448", clause="4.2", part=None),
    ])
    assert "ISO 21448 (SOTIF) REFERENCE CONTEXT" in block


# =============================================================================
# TOKEN BUDGET
# =============================================================================

def test_all_chunks_included_when_under_budget():
    block = build_context_block([
        _chunk("alpha text", chunk_id="c1", clause="1.1"),
        _chunk("bravo text", chunk_id="c2", clause="2.2"),
    ])
    assert "alpha text" in block
    assert "bravo text" in block
    assert "[1]" in block
    assert "[2]" in block


def test_oversized_first_chunk_dropped_by_budget(monkeypatch):
    # Budget so small the first chunk alone overflows -> it is dropped, footer
    # still appended (never mid-chunk truncation).
    monkeypatch.setattr(settings, "RAG_MAX_CONTEXT_TOKENS", 10)  # 40 char budget
    big = "X" * 500
    block = build_context_block([_chunk(big, chunk_id="c1")])
    assert big not in block
    assert "--- END ISO 26262 REFERENCE CONTEXT ---" in block


# =============================================================================
# BUG #2 (xfail, strict) - continue-vs-break: budget overflow must STOP inclusion
#
# Chunks arrive score-descending from Pinecone. When chunk[0] overflows the
# budget, the loop should STOP (break): everything after it is lower-score and
# the block is already at capacity. Instead it `continue`s, so a small later
# chunk still gets appended - a lower-relevance chunk jumps a higher one, and
# the numbering skips ([2] with no [1]). The warning log also lies ("dropping N
# remaining" while it keeps iterating).
#
# Setup: budget fits the SMALL chunk but not the BIG one. big is chunk[0]
# (higher score), small is chunk[1] (lower score). Correct behaviour: big
# dropped, break -> small NOT included. Buggy behaviour: big dropped via
# continue -> small included.
#
# Fix: `break` instead of `continue`; set dropped = len(chunks) - included.
# When fixed -> small absent -> assertion holds -> XPASS -> strict fail ->
# remove marker.
# =============================================================================

@pytest.mark.xfail(
    strict=True,
    reason=(
        "Bug #2: budget overflow uses `continue` not `break`, so a lower-score "
        "later chunk is still included after a higher-score chunk is dropped "
        "(relevance inversion + numbering gap). Fix: break; dropped = "
        "len(chunks) - included."
    ),
)
def test_budget_overflow_stops_at_first_drop_not_cherry_pick(monkeypatch):
    # Budget ~ 120 chars: header+footer overhead + a small chunk fit; the big
    # chunk does not. Big is first (higher score), small is second (lower).
    monkeypatch.setattr(settings, "RAG_MAX_CONTEXT_TOKENS", 40)  # 160 char budget
    big   = _chunk("B" * 400, chunk_id="big",   score=0.95, clause="1.1")
    small = _chunk("s",       chunk_id="small", score=0.10, clause="2.2")

    block = build_context_block([big, small])

    # big overflowed and was dropped; correct behaviour breaks, so the lower-
    # score small chunk must NOT sneak in behind it.
    assert "B" * 400 not in block          # big dropped (both behaviours agree)
    assert "\ns\n" not in block            # small must be absent (fails today)