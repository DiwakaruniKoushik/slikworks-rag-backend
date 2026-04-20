"""
scripts/validate_rag_chunks.py

Validates RAG pipeline quality after ingestion.
Queries Pinecone with realistic HARA-style queries and prints
the top-K results with scores and metadata for manual inspection.

Usage:
    python scripts/validate_rag_chunks.py
    python scripts/validate_rag_chunks.py --top-k 8
    python scripts/validate_rag_chunks.py --threshold 0.65
    python scripts/validate_rag_chunks.py --parts 1
    python scripts/validate_rag_chunks.py --query "your custom query here"

Run this after ingestion to verify:
    1. Chunks are retrievable
    2. Scores are above threshold for relevant queries
    3. Metadata (part, clause, content_type) is correct
    4. Text content looks right (no watermark artifacts, no junk pages)
"""

import argparse
import os
import sys
import time
from dotenv import load_dotenv

load_dotenv()

import voyageai
from pinecone import Pinecone

# =============================================================================
# CONFIGURATION
# =============================================================================

PINECONE_API_KEY    = os.getenv("PINECONE_API_KEY",    "")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "slikworks-iso26262-hara")
VOYAGE_API_KEY      = os.getenv("VOYAGE_API_KEY",      "")
EMBEDDING_MODEL     = os.getenv("EMBEDDING_MODEL",     "voyage-3-large")

# Pause between queries to respect Voyage free tier (3 RPM).
# Set to 0 after adding a payment method to Voyage dashboard.
QUERY_SLEEP_S = 25

# =============================================================================
# HARA-STYLE VALIDATION QUERIES
# These mirror the exact query template used by the RAG retriever at runtime:
# "ISO 26262 Part 3 guidance for: Hazard: {x}, Vehicle function: {y}, Parameter: {z}"
# Covers Parts 1 and 3 only (what's currently ingested).
# =============================================================================

VALIDATION_QUERIES = [
    # ── Part 3 — HARA core workflow ───────────────────────────────────────────
    {
        "label": "HARA — ASIL determination table",
        "query": "ISO 26262 Part 3 guidance for: ASIL determination from severity exposure controllability",
        "expected_part": 3,
        "expected_clause_hint": "6.4.3",
    },
    {
        "label": "HARA — Severity classification S0–S3",
        "query": "ISO 26262 Part 3 guidance for: Hazard: loss of steering, severity classification S2 S3 life-threatening injuries",
        "expected_part": 3,
        "expected_clause_hint": "6.4.3",
    },
    {
        "label": "HARA — Exposure classification E1–E4",
        "query": "ISO 26262 Part 3 guidance for: probability of exposure classification operational situation high speed driving",
        "expected_part": 3,
        "expected_clause_hint": "6.4.3",
    },
    {
        "label": "HARA — Controllability classification C0–C3",
        "query": "ISO 26262 Part 3 guidance for: controllability classification driver reaction uncontrollable hazardous event",
        "expected_part": 3,
        "expected_clause_hint": "6.4.3",
    },
    {
        "label": "HARA — Safety goal determination",
        "query": "ISO 26262 Part 3 guidance for: safety goal specification prevent avoid ensure vehicle level functional objective",
        "expected_part": 3,
        "expected_clause_hint": "6.4.4",
    },
    {
        "label": "HARA — Item definition requirements",
        "query": "ISO 26262 Part 3 guidance for: item definition boundary interfaces operational scenarios vehicle function",
        "expected_part": 3,
        "expected_clause_hint": "5",
    },
    {
        "label": "HARA — Functional safety concept",
        "query": "ISO 26262 Part 3 guidance for: functional safety requirements fault tolerance safe state emergency operation",
        "expected_part": 3,
        "expected_clause_hint": "7",
    },

    # ── Part 1 — Key definitions ──────────────────────────────────────────────
    {
        "label": "Part 1 — ASIL definition",
        "query": "ISO 26262 definition of automotive safety integrity level ASIL unreasonable risk",
        "expected_part": 1,
        "expected_clause_hint": "3.6",
    },
    {
        "label": "Part 1 — Hazardous event definition",
        "query": "ISO 26262 definition of hazardous event combination hazard operational situation",
        "expected_part": 1,
        "expected_clause_hint": "3.77",
    },
    {
        "label": "Part 1 — Safe state definition",
        "query": "ISO 26262 definition of safe state operating mode failure unreasonable risk",
        "expected_part": 1,
        "expected_clause_hint": "3.131",
    },
    {
        "label": "Part 1 — Fault tolerant time interval",
        "query": "ISO 26262 fault tolerant time interval FTTI minimum time span fault occurrence hazardous event",
        "expected_part": 1,
        "expected_clause_hint": "3.61",
    },
    {
        "label": "Part 1 — Safety mechanism definition",
        "query": "ISO 26262 definition safety mechanism detect mitigate tolerate faults maintain safe state",
        "expected_part": 1,
        "expected_clause_hint": "3.142",
    },
]


# =============================================================================
# HELPERS
# =============================================================================

def _embed(query: str, client: voyageai.Client) -> list[float]:
    result = client.embed(
        texts      = [query],
        model      = EMBEDDING_MODEL,
        input_type = "query",
    )
    return result.embeddings[0]


def _score_bar(score: float, width: int = 20) -> str:
    filled = int(score * width)
    return "█" * filled + "░" * (width - filled)


def _truncate(text: str, max_chars: int = 200) -> str:
    text = text.strip().replace("\n", " ")
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "..."


def _check_expected(match, expected_part: int, expected_clause_hint: str) -> str:
    meta      = match.metadata or {}
    part_ok   = meta.get("part") == expected_part
    clause    = str(meta.get("clause", ""))
    clause_ok = expected_clause_hint in clause
    if part_ok and clause_ok:
        return "✅"
    if part_ok:
        return "⚠️  (part ok, clause mismatch)"
    return "❌ (wrong part)"


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Validate RAG chunk retrieval quality")
    parser.add_argument("--top-k",     type=int,   default=5,    help="Chunks to retrieve per query")
    parser.add_argument("--threshold", type=float, default=0.72, help="Score threshold to flag low results")
    parser.add_argument("--parts",     type=int,   nargs="+",    help="Filter to specific parts only")
    parser.add_argument("--query",     type=str,   default=None, help="Run a single custom query instead")
    args = parser.parse_args()

    # ── Validate env ──────────────────────────────────────────────────────────
    if not PINECONE_API_KEY:
        print("❌ PINECONE_API_KEY not set"); sys.exit(1)
    if not VOYAGE_API_KEY:
        print("❌ VOYAGE_API_KEY not set");   sys.exit(1)

    # ── Init clients ──────────────────────────────────────────────────────────
    voyage_client = voyageai.Client(api_key=VOYAGE_API_KEY)
    pc            = Pinecone(api_key=PINECONE_API_KEY)
    index         = pc.Index(PINECONE_INDEX_NAME)

    # ── Index stats ───────────────────────────────────────────────────────────
    stats = index.describe_index_stats()
    print(f"\n{'='*60}")
    print(f"  Pinecone Index: {PINECONE_INDEX_NAME}")
    print(f"  Total vectors:  {stats.total_vector_count}")
    print(f"  Top-K:          {args.top_k}")
    print(f"  Threshold:      {args.threshold}")
    print(f"  Query sleep:    {QUERY_SLEEP_S}s (Voyage free tier rate limit)")
    print(f"{'='*60}\n")

    if stats.total_vector_count == 0:
        print("❌ Index is empty. Run ingest_iso26262.py first.")
        sys.exit(1)

    # ── Build query list ──────────────────────────────────────────────────────
    if args.query:
        queries = [{
            "label":                "Custom query",
            "query":                args.query,
            "expected_part":        args.parts[0] if args.parts else 3,
            "expected_clause_hint": "",
        }]
    else:
        queries = VALIDATION_QUERIES
        if args.parts:
            queries = [q for q in queries if q["expected_part"] in args.parts]

    total_queries = len(queries)
    est_minutes   = round((total_queries * QUERY_SLEEP_S) / 60, 1)
    print(f"  Running {total_queries} queries (~{est_minutes} min at {QUERY_SLEEP_S}s/query)\n")

    # ── Run queries ───────────────────────────────────────────────────────────
    passed = 0
    warned = 0
    failed = 0

    for i, q in enumerate(queries, start=1):
        label                = q["label"]
        query_text           = q["query"]
        expected_part        = q["expected_part"]
        expected_clause_hint = q["expected_clause_hint"]

        # Rate limit pause — Voyage free tier is 3 RPM.
        # Skip on first query. Remove QUERY_SLEEP_S after adding payment method.
        if i > 1 and QUERY_SLEEP_S > 0:
            print(f"  ⏳ Waiting {QUERY_SLEEP_S}s (rate limit)...")
            time.sleep(QUERY_SLEEP_S)

        print(f"[{i}/{total_queries}] {label}")
        print(f"  Query: {query_text[:100]}")

        # Embed
        vector = _embed(query_text, voyage_client)

        # Build metadata filter
        if args.parts:
            metadata_filter = {"part": {"$in": args.parts}}
        else:
            metadata_filter = {"part": {"$in": [1, 3]}}

        # Query Pinecone
        response = index.query(
            vector           = vector,
            top_k            = args.top_k,
            filter           = metadata_filter,
            include_metadata = True,
        )

        if not response.matches:
            print(f"  ❌ No results returned\n")
            failed += 1
            continue

        top_score = response.matches[0].score

        if top_score < args.threshold:
            print(f"  ⚠️  Top score {top_score:.4f} is BELOW threshold {args.threshold}")
            warned += 1
        else:
            passed += 1

        for j, match in enumerate(response.matches, start=1):
            meta       = match.metadata or {}
            status     = _check_expected(match, expected_part, expected_clause_hint)
            score_bar  = _score_bar(match.score)
            chunk_text = _truncate(meta.get("text", ""), 200)

            print(
                f"\n  [{j}] {status} score={match.score:.4f} {score_bar}\n"
                f"       Part {meta.get('part','?')} | "
                f"Clause: {meta.get('clause','?')} | "
                f"Type: {meta.get('content_type','?')} | "
                f"Page: {meta.get('page','?')}\n"
                f"       {chunk_text}"
            )

        print()

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"{'='*60}")
    print(f"  Results: {passed} passed | {warned} low-score | {failed} no-results")
    print(f"  Threshold used: {args.threshold}")
    if warned or failed:
        print(f"\n  💡 If scores are low:")
        print(f"     - Check chunking quality with --dry-run on ingest script")
        print(f"     - Try lowering --threshold to 0.65 to see borderline results")
        print(f"     - Verify PDFs were cleaned before ingestion")
    else:
        print(f"\n  ✅ All queries returned results above threshold — RAG pipeline healthy")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()