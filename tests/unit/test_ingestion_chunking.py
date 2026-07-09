# tests/unit/test_ingestion_chunking.py
"""
Regression armor for the PURE functions in the ingestion scripts.

Scope (locked): pure logic only - no PDF I/O, no Voyage/Pinecone calls.
    _detect_clause / CLAUSE_PATTERN   (clause-boundary detection)
    _infer_content_type               (requirement/note/example/... heuristic)
    _is_boilerplate                   (page-skip heuristic)
    chunk_pages / _split_if_oversized / _make_chunk  (section-aware chunking)

These scripts live OUTSIDE app/, so they do NOT count toward source=app
coverage. This file exists purely to freeze chunking behaviour: a silent
regression here corrupts the vector store (wrong clause labels, dropped
definitions, oversized chunks), which is the RAG quality floor.

Import strategy: scripts/ has no __init__.py (loose files), so we put it on
sys.path and import directly. Confirmed importable in the venv (dotenv + SDKs
present; load_dotenv() at module top runs clean).

Both scripts define near-identical pure fns with intentional differences:
  - 26262 _infer_content_type: "note" via substring in t[:60] (matches "denote")
  - 21448 _infer_content_type: "note" via regex ^note\\s*\\d*, plus "definition"
    for "means "/"is defined as", plus "table" for table/figure starts
  - 26262 chunk_pages(pages, part) takes a part arg; 21448 chunk_pages(pages)
    does not (single document, standard="iso21448")
Tests target each script's own behaviour - they are NOT asserted identical.
"""

import os
import sys
from pathlib import Path

import pytest

# --- Put scripts/ on the path and import the two modules directly -----------
_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import ingest_iso26262 as iso262   # noqa: E402
import ingest_iso21448 as iso214   # noqa: E402


# =============================================================================
# CLAUSE DETECTION - shared pattern shape, one test class per script
# =============================================================================

class TestDetectClause26262:
    @pytest.mark.parametrize("line", [
        "3.6 Term and definition",
        "6.4.3 Requirements",
        "6.4.3.1 Sub-requirement",
        "B.2 Annex clause",
        "B.2.1 Deeper annex clause",
        "Annex A Informative",
    ])
    def test_headings_detected(self, line):
        assert iso262._detect_clause(line) == line.strip()

    @pytest.mark.parametrize("line", [
        "1",                       # bare single top-level number - excluded
        "2",
        "This is a normal sentence.",
        "shall be ensured that ...",
        "",
        "   ",
    ])
    def test_non_headings_rejected(self, line):
        assert iso262._detect_clause(line) is None

    def test_long_line_rejected_even_if_starts_like_clause(self):
        # len >= 80 -> not a heading even if it matches the pattern.
        long_line = "6.4.3 " + ("x" * 90)
        assert iso262._detect_clause(long_line) is None


class TestDetectClause21448:
    @pytest.mark.parametrize("line", [
        "4.2.1 Something",
        "6.3 Requirements",
        "A.2 Annex",
        "B.3.1 Deeper",
        "Annex A Title",
    ])
    def test_headings_detected(self, line):
        assert iso214._detect_clause(line) == line.strip()

    @pytest.mark.parametrize("line", [
        "1", "2", "3",
        "A normal paragraph of text.",
        "",
    ])
    def test_non_headings_rejected(self, line):
        assert iso214._detect_clause(line) is None


# =============================================================================
# CONTENT TYPE - per-script heuristics (deliberately different)
# =============================================================================

class TestInferContentType26262:
    def test_requirement(self):
        assert iso262._infer_content_type("The system shall detect faults.") == "requirement"

    def test_note(self):
        assert iso262._infer_content_type("NOTE This clarifies the above.") == "note"

    def test_example(self):
        assert iso262._infer_content_type("EXAMPLE A brake ECU.") == "example"

    def test_table(self):
        assert iso262._infer_content_type("Table 1 lists the ASILs.") == "table"

    def test_definition(self):
        assert iso262._infer_content_type("means the absence of unreasonable risk") == "definition"

    def test_guidance_fallback(self):
        assert iso262._infer_content_type("This section describes the approach.") == "guidance"

    def test_note_substring_matches_inside_word(self):
        # Documents a KNOWN weak heuristic: "note" is matched as a substring in
        # t[:60], so a sentence containing "denote"/"footnote" is misclassified
        # as a note. Characterization, not endorsement - freezes current output.
        assert iso262._infer_content_type("These symbols denote hazards.") == "note"


class TestInferContentType21448:
    def test_requirement(self):
        assert iso214._infer_content_type("The function shall degrade safely.") == "requirement"

    def test_note_regex_true_note(self):
        # 21448 uses a regex ^note\\s*\\d* - a real NOTE line classifies as note.
        assert iso214._infer_content_type("NOTE 1 This is a note.") == "note"

    def test_note_regex_does_not_match_denote(self):
        # The regex is anchored at start, so "denote" does NOT become a note
        # (contrast with 26262's substring bug above). Falls through to guidance.
        assert iso214._infer_content_type("These markers denote hazards.") == "guidance"

    def test_example(self):
        assert iso214._infer_content_type("EXAMPLE sensor dropout.") == "example"

    def test_definition_means(self):
        assert iso214._infer_content_type("hazard means a potential source of harm") == "definition"

    def test_table(self):
        assert iso214._infer_content_type("Figure 3 shows the flow.") == "table"

    def test_guidance_fallback(self):
        assert iso214._infer_content_type("This subclause outlines the process.") == "guidance"


# =============================================================================
# BOILERPLATE DETECTION
# =============================================================================

class TestBoilerplate26262:
    def test_copyright_page_is_boilerplate(self):
        assert iso262._is_boilerplate("COPYRIGHT PROTECTED DOCUMENT\n...") is True

    def test_toc_contents_page_is_boilerplate(self):
        assert iso262._is_boilerplate("Contents\t\tPage\n1 Scope") is True

    def test_normal_clause_text_not_boilerplate(self):
        assert iso262._is_boilerplate("6.4.3 The system shall ...") is False


class TestBoilerplate21448:
    def test_contents_page_is_boilerplate(self):
        assert iso214._is_boilerplate("Contents   Page") is True

    def test_ics_line_is_boilerplate(self):
        assert iso214._is_boilerplate("ICS 43.040") is True

    def test_price_line_is_boilerplate(self):
        assert iso214._is_boilerplate("Price based on 55 pages") is True

    def test_normal_text_not_boilerplate(self):
        assert iso214._is_boilerplate("6.3 The SOTIF activities shall ...") is False


# =============================================================================
# CHUNK_PAGES - the core, exercised on synthetic pages (no PDF)
# =============================================================================

def _page(page_no, text):
    return {"page": page_no, "text": text}


class TestChunkPages26262:
    def test_preamble_before_first_clause_is_dropped(self):
        # Text before any detected clause stays under current_clause="preamble"
        # and is skipped by _flush. Only real clauses survive.
        pages = [_page(1, "Some foreword text\nwith no clause heading at all\n" * 3)]
        chunks = iso262.chunk_pages(pages, part=3)
        assert chunks == []

    def test_single_clause_produces_one_chunk_with_prefix(self):
        body = "The system shall detect faults and report them within 10 ms. " * 3
        pages = [_page(5, f"6.4.3 Fault detection\n{body}")]
        chunks = iso262.chunk_pages(pages, part=3)
        assert len(chunks) == 1
        c = chunks[0]
        assert c["clause"] == "6.4.3 Fault detection"
        assert c["part"] == 3
        assert c["page"] == 5
        assert c["text"].startswith("ISO 26262 Part 3 | 6.4.3 Fault detection\n")
        assert c["chunk_id"].startswith("iso26262-p3-")

    def test_too_short_clause_body_dropped(self):
        # Total text < MIN_CHARS (100) -> _flush drops it.
        pages = [_page(1, "6.4.3 X\nshort")]
        chunks = iso262.chunk_pages(pages, part=3)
        assert chunks == []

    def test_oversized_clause_split_into_multiple_chunks(self):
        # Body > MAX_CHARS (2400) with paragraph breaks -> _split_if_oversized
        # produces more than one chunk, each carrying the prefix.
        para = ("This requirement paragraph describes behaviour in detail. " * 12).strip()
        body = "\n\n".join([para] * 6)  # ~4000+ chars, multiple paragraphs
        pages = [_page(2, f"6.4.3 Big clause\n{body}")]
        chunks = iso262.chunk_pages(pages, part=3)
        assert len(chunks) >= 2
        for c in chunks:
            assert c["text"].startswith("ISO 26262 Part 3 | 6.4.3 Big clause")
            assert len(c["text"]) <= iso262.MAX_CHARS + 200  # prefix+overlap slack

    def test_two_clauses_produce_two_chunks(self):
        b1 = "First clause body long enough to survive the minimum char filter here. " * 2
        b2 = "Second clause body also long enough to survive the same minimum filter. " * 2
        pages = [_page(1, f"6.4.3 First\n{b1}\n6.4.4 Second\n{b2}")]
        chunks = iso262.chunk_pages(pages, part=3)
        clauses = [c["clause"] for c in chunks]
        assert "6.4.3 First" in clauses
        assert "6.4.4 Second" in clauses

    def test_make_chunk_id_is_deterministic(self):
        pages = [_page(1, "6.4.3 Determinism\n" + ("stable body text here. " * 8))]
        a = iso262.chunk_pages(pages, part=3)
        b = iso262.chunk_pages(pages, part=3)
        assert [c["chunk_id"] for c in a] == [c["chunk_id"] for c in b]


class TestChunkPages21448:
    def test_single_clause_produces_one_chunk_with_sotif_prefix(self):
        body = "The SOTIF activities shall address unknown unsafe scenarios thoroughly. " * 3
        pages = [_page(9, f"6.3 SOTIF activities\n{body}")]
        chunks = iso214.chunk_pages(pages)
        assert len(chunks) == 1
        c = chunks[0]
        assert c["clause"] == "6.3 SOTIF activities"
        assert c["standard"] == "iso21448"
        assert "part" not in c            # 21448 chunks carry NO part field
        assert c["text"].startswith("ISO 21448 | 6.3 SOTIF activities\n")
        assert c["chunk_id"].startswith("iso21448-")

    def test_preamble_dropped(self):
        pages = [_page(1, "Foreword paragraph with no clause heading whatsoever.\n" * 3)]
        assert iso214.chunk_pages(pages) == []

    def test_too_short_dropped(self):
        pages = [_page(1, "6.3 X\ntiny")]
        assert iso214.chunk_pages(pages) == []