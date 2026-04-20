"""
scripts/ingest_iso26262.py

One-time ingestion script for ISO 26262 Parts 1, 2, 3, 4.
Run locally after watermark removal. Do NOT run on Railway.

Usage:
    python scripts/ingest_iso26262.py --parts 1 3
    python scripts/ingest_iso26262.py --parts 1 2 3 4 --dry-run
    python scripts/ingest_iso26262.py --parts 3 --clear-first

Requirements:
    - .env file with PINECONE_API_KEY, VOYAGE_API_KEY, PINECONE_INDEX_NAME
    - Cleaned PDFs in scripts/pdfs/ named: 26262-1_clean.pdf, 26262-3_clean.pdf, etc.
    - Pinecone index created with dimension=1024, metric=cosine

Pinecone index creation (run once in Pinecone console or via SDK):
    from pinecone import Pinecone, ServerlessSpec
    pc = Pinecone(api_key="...")
    pc.create_index(
        name      = "slikworks-iso26262-hara",
        dimension = 1024,
        metric    = "cosine",
        spec      = ServerlessSpec(cloud="aws", region="us-east-1"),
    )
"""

import argparse
import hashlib
import os
import re
import sys
import time
from pathlib import Path
from typing import Generator

# Load .env before importing app modules
from dotenv import load_dotenv
load_dotenv()

import voyageai
from pinecone import Pinecone
from pypdf import PdfReader

# =============================================================================
# CONFIGURATION
# =============================================================================

PINECONE_API_KEY    = os.getenv("PINECONE_API_KEY",    "")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "slikworks-iso26262-hara")
VOYAGE_API_KEY      = os.getenv("VOYAGE_API_KEY",      "")
EMBEDDING_MODEL     = os.getenv("EMBEDDING_MODEL",     "voyage-3-large")

# Chunking parameters (locked spec)
MIN_TOKENS     = 25    # lowered from 100 — short ISO definitions must not be dropped
MAX_TOKENS     = 600
OVERLAP_TOKENS = 50

# Approximate chars per token (used for chunk sizing)
CHARS_PER_TOKEN = 4
MIN_CHARS       = MIN_TOKENS * CHARS_PER_TOKEN    # 100
MAX_CHARS       = MAX_TOKENS * CHARS_PER_TOKEN    # 2400
OVERLAP_CHARS   = OVERLAP_TOKENS * CHARS_PER_TOKEN  # 200

# Voyage batch size (API limit: 128 texts per call)
EMBED_BATCH_SIZE = 8

# Pinecone upsert batch size
UPSERT_BATCH_SIZE = 100

# PDF locations
PDF_DIR = Path(__file__).parent / "pdfs"

# Part number → filename mapping
PART_FILES = {
    1: "26262-1_clean.pdf",
    2: "26262-2_clean.pdf",
    3: "26262-3_clean.pdf",
    4: "26262-4_clean.pdf",
}

# Clause detection pattern — matches numbered sections and annexes only.
# Deliberately excludes Figure/Table — they appear mid-section and should
# stay attached to their parent clause, not start a new chunk.
CLAUSE_PATTERN = re.compile(
    r"^(?:"
    r"\d+(?:\.\d+)+"           # e.g. 3.6, 6.4.3.1
    r"|[A-Z]\.\d+(?:\.\d+)*"  # e.g. B.2, B.2.1
    r"|Annex\s+[A-Z]"         # e.g. Annex A, Annex B
    r")\b"
)

# Boilerplate patterns — pages matching these are skipped entirely.
# Covers copyright notice, foreword, introduction, table of contents.
BOILERPLATE_PATTERNS = [
    re.compile(r"COPYRIGHT PROTECTED DOCUMENT"),
    re.compile(r"All rights reserved.*ISO copyright office", re.DOTALL),
    re.compile(r"^ISO \(the International Organization"),
    re.compile(r"^Contents\s+Page", re.MULTILINE),
    re.compile(r"Foreword\.{10,}"),   # ToC dotted lines
    re.compile(r"Introduction\.{10,}"),
]


def _is_boilerplate(text: str) -> bool:
    """Return True if the page is boilerplate that should be skipped."""
    for pattern in BOILERPLATE_PATTERNS:
        if pattern.search(text):
            return True
    return False

# Content type heuristics
def _infer_content_type(text: str) -> str:
    t = text.strip().lower()
    if any(kw in t[:60] for kw in ("shall", "shall be", "is required")):
        return "requirement"
    if any(kw in t[:60] for kw in ("note", "note 1", "note 2")):
        return "note"
    if t.startswith("example") or t.startswith("example 1"):
        return "example"
    if t.startswith("table") or t.startswith("figure"):
        return "table"
    if any(kw in t[:60] for kw in ("definition", "means", "is defined")):
        return "definition"
    return "guidance"


# =============================================================================
# PDF EXTRACTION
# =============================================================================

def extract_pages(pdf_path: Path) -> list[dict]:
    """
    Extract raw text from each page with page number metadata.
    Skips boilerplate pages (copyright, foreword, ToC, introduction).
    Returns list of {"page": int, "text": str}.
    """
    reader = PdfReader(str(pdf_path))
    pages  = []
    skipped = 0
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if not text:
            continue
        if _is_boilerplate(text):
            skipped += 1
            continue
        pages.append({"page": i, "text": text})
    if skipped:
        print(f"  Skipped {skipped} boilerplate pages")
    return pages


# =============================================================================
# SECTION-AWARE CHUNKING
# =============================================================================

def _detect_clause(line: str) -> str | None:
    """Return clause label if the line looks like a section heading, else None."""
    line = line.strip()
    if CLAUSE_PATTERN.match(line) and len(line) < 80:
        return line
    return None


def chunk_pages(pages: list[dict], part: int) -> list[dict]:
    """
    Section-aware chunking strategy:
    - Splits on clause/section boundaries detected by CLAUSE_PATTERN
    - Each chunk = one sub-clause + parent path prefix for context
    - Enforces MIN_CHARS / MAX_CHARS with OVERLAP_CHARS carry-over
    - Never splits mid-sentence (splits on newline boundaries)

    Returns list of chunk dicts:
    {
        "chunk_id":     str,   # deterministic hash
        "part":         int,
        "clause":       str,
        "content_type": str,
        "text":         str,   # includes parent path prefix
        "page":         int,   # page where chunk starts
    }
    """
    chunks: list[dict] = []

    current_clause  = "preamble"
    current_lines:  list[str] = []
    current_page    = 1
    clause_stack:   list[str] = []  # tracks heading hierarchy for prefix

    def _flush(clause: str, lines: list[str], page: int):
        text = "\n".join(lines).strip()
        if len(text) < MIN_CHARS:
            return  # too short — skip (boilerplate, page numbers, etc.)

        # Skip preamble — title page, foreword, ToC, introduction.
        # Zero retrieval value; only pollutes results.
        if clause == "preamble":
            return

        # Build parent path prefix for context
        prefix = f"ISO 26262 Part {part} | {clause}\n"

        # If chunk exceeds MAX_CHARS, split on paragraph boundaries
        sub_chunks = _split_if_oversized(text, prefix, clause, part, page)
        chunks.extend(sub_chunks)

    def _split_if_oversized(
        text: str, prefix: str, clause: str, part: int, page: int
    ) -> list[dict]:
        full_text = prefix + text
        if len(full_text) <= MAX_CHARS:
            return [_make_chunk(full_text, part, clause, page)]

        # Split into paragraphs and regroup
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        result     = []
        window     = prefix  # always start with prefix
        prev_para  = ""      # for overlap carry-over

        for para in paragraphs:
            candidate = window + ("\n\n" if window != prefix else "") + para
            if len(candidate) > MAX_CHARS and len(window) > len(prefix):
                # Flush current window
                result.append(_make_chunk(window, part, clause, page))
                # Start new window with overlap from previous paragraph
                overlap = prev_para[-OVERLAP_CHARS:] if prev_para else ""
                window  = prefix + (f"[...] {overlap}\n\n" if overlap else "") + para
            else:
                window   = candidate
            prev_para = para

        if len(window.strip()) > len(prefix.strip()) + MIN_CHARS:
            result.append(_make_chunk(window, part, clause, page))

        return result

    def _make_chunk(text: str, part: int, clause: str, page: int) -> dict:
        chunk_id = hashlib.md5(
            f"part{part}|{clause}|{text[:100]}".encode()
        ).hexdigest()
        return {
            "chunk_id":     f"iso26262-p{part}-{chunk_id}",
            "part":         part,
            "clause":       clause,
            "content_type": _infer_content_type(text),
            "text":         text,
            "page":         page,
        }

    # ── Main loop over pages ──────────────────────────────────────────────────
    for page_dict in pages:
        page  = page_dict["page"]
        lines = page_dict["text"].split("\n")

        for line in lines:
            detected = _detect_clause(line)
            if detected:
                # Flush previous section
                if current_lines:
                    _flush(current_clause, current_lines, current_page)

                current_clause = detected
                current_page   = page
                current_lines  = [line]

                # Update clause stack for hierarchy tracking
                clause_stack = [detected]
            else:
                current_lines.append(line)

    # Flush final section
    if current_lines:
        _flush(current_clause, current_lines, current_page)

    return chunks


# =============================================================================
# EMBEDDING
# =============================================================================

def embed_chunks(
    chunks: list[dict],
    client: voyageai.Client,
) -> list[dict]:
    """
    Embed all chunks using voyage-3-large with input_type="document".
    Processes in batches of EMBED_BATCH_SIZE to respect API limits.
    Returns chunks with "embedding" key added.
    """
    print(f"  Embedding {len(chunks)} chunks in batches of {EMBED_BATCH_SIZE}...")

    texts = [c["text"] for c in chunks]

    for batch_start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch_texts   = texts[batch_start: batch_start + EMBED_BATCH_SIZE]
        batch_chunks  = chunks[batch_start: batch_start + EMBED_BATCH_SIZE]

        result = client.embed(
            texts      = batch_texts,
            model      = EMBEDDING_MODEL,
            input_type = "document",  # "document" for ingestion, "query" for retrieval
        )

        for chunk, embedding in zip(batch_chunks, result.embeddings):
            chunk["embedding"] = embedding

        print(
            f"    Embedded batch {batch_start // EMBED_BATCH_SIZE + 1}/"
            f"{-(-len(texts) // EMBED_BATCH_SIZE)} "
            f"({batch_start + len(batch_texts)}/{len(texts)})"
        )

        # Pause between batches.
        # Voyage free tier (no payment method): 3 RPM / 10K TPM.
        # 25s gap = 2.4 RPM, well within limit.
        # After adding a payment method, reduce to 0.2s.
        time.sleep(25)

    return chunks


# =============================================================================
# PINECONE UPSERT
# =============================================================================

def upsert_chunks(chunks: list[dict], index) -> int:
    """
    Upsert embedded chunks into Pinecone.
    Returns number of vectors upserted.
    """
    vectors = []
    for chunk in chunks:
        vectors.append({
            "id":       chunk["chunk_id"],
            "values":   chunk["embedding"],
            "metadata": {
                "part":         chunk["part"],
                "clause":       chunk["clause"],
                "content_type": chunk["content_type"],
                "page":         chunk["page"],
                # Store text in metadata for retrieval (no separate fetch needed)
                "text":         chunk["text"][:4000],  # Pinecone metadata limit: 40KB
            },
        })

    total_upserted = 0
    for batch_start in range(0, len(vectors), UPSERT_BATCH_SIZE):
        batch = vectors[batch_start: batch_start + UPSERT_BATCH_SIZE]
        index.upsert(vectors=batch)
        total_upserted += len(batch)
        print(
            f"    Upserted batch {batch_start // UPSERT_BATCH_SIZE + 1}/"
            f"{-(-len(vectors) // UPSERT_BATCH_SIZE)} "
            f"({total_upserted}/{len(vectors)})"
        )

    return total_upserted


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Ingest ISO 26262 PDFs into Pinecone")
    parser.add_argument(
        "--parts", nargs="+", type=int, default=[1, 3],
        help="Which parts to ingest (e.g. --parts 1 3)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Parse and chunk only — do not embed or upsert",
    )
    parser.add_argument(
        "--clear-first", action="store_true",
        help="Delete all existing vectors for the specified parts before upserting",
    )
    args = parser.parse_args()

    # ── Validate env ──────────────────────────────────────────────────────────
    if not PINECONE_API_KEY:
        print("❌ PINECONE_API_KEY not set in .env")
        sys.exit(1)
    if not VOYAGE_API_KEY and not args.dry_run:
        print("❌ VOYAGE_API_KEY not set in .env")
        sys.exit(1)

    # ── Init clients ──────────────────────────────────────────────────────────
    voyage_client = voyageai.Client(api_key=VOYAGE_API_KEY) if not args.dry_run else None
    pc            = Pinecone(api_key=PINECONE_API_KEY)
    index         = pc.Index(PINECONE_INDEX_NAME)

    print(f"✅ Connected to Pinecone index: {PINECONE_INDEX_NAME}")
    print(f"   Parts to ingest: {args.parts}")
    print(f"   Dry run: {args.dry_run}")
    print(f"   Clear first: {args.clear_first}")
    print()

    total_chunks   = 0
    total_upserted = 0

    for part in args.parts:
        pdf_name = PART_FILES.get(part)
        if not pdf_name:
            print(f"⚠️  No PDF mapping for Part {part} — skipping")
            continue

        pdf_path = PDF_DIR / pdf_name
        if not pdf_path.exists():
            print(f"❌ PDF not found: {pdf_path}")
            print(f"   Place cleaned PDFs in: {PDF_DIR}/")
            continue

        print(f"📄 Processing Part {part}: {pdf_name}")

        # ── Extract ───────────────────────────────────────────────────────────
        pages = extract_pages(pdf_path)
        print(f"  Extracted {len(pages)} pages")

        # ── Chunk ─────────────────────────────────────────────────────────────
        chunks = chunk_pages(pages, part)
        print(f"  Generated {len(chunks)} chunks")
        total_chunks += len(chunks)

        if args.dry_run:
            print(f"  [DRY RUN] Skipping embed + upsert")
            # Print sample chunks for inspection
            for i, c in enumerate(chunks[:3]):
                print(f"\n  --- Sample chunk {i+1} ---")
                print(f"  clause:       {c['clause']}")
                print(f"  content_type: {c['content_type']}")
                print(f"  page:         {c['page']}")
                print(f"  text ({len(c['text'])} chars):")
                print("  " + c["text"][:300].replace("\n", "\n  ") + "...")
            continue

        # ── Clear existing vectors for this part ──────────────────────────────
        if args.clear_first:
            print(f"  Clearing existing Part {part} vectors...")
            try:
                index.delete(filter={"part": {"$eq": part}})
                print(f"  Cleared Part {part} vectors")
            except Exception as exc:
                print(f"  ⚠️  Clear failed (non-fatal): {exc}")

        # ── Embed ─────────────────────────────────────────────────────────────
        chunks = embed_chunks(chunks, voyage_client)

        # ── Upsert ───────────────────────────────────────────────────────────
        print(f"  Upserting to Pinecone...")
        n = upsert_chunks(chunks, index)
        total_upserted += n
        print(f"  ✅ Part {part} done — {n} vectors upserted")
        print()

    # ── Summary ───────────────────────────────────────────────────────────────
    print("=" * 50)
    print(f"✅ Ingestion complete")
    print(f"   Total chunks generated: {total_chunks}")
    if not args.dry_run:
        print(f"   Total vectors upserted: {total_upserted}")
        stats = index.describe_index_stats()
        print(f"   Pinecone total vectors: {stats.total_vector_count}")


if __name__ == "__main__":
    main()