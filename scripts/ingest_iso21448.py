"""
scripts/ingest_iso21448.py
 
One-time ingestion script for ISO 21448:2022 (SOTIF).
Run locally after watermark removal. Do NOT run on Railway.
 
Usage:
    python scripts/ingest_iso21448.py
    python scripts/ingest_iso21448.py --dry-run
    python scripts/ingest_iso21448.py --clear-first
 
Requirements:
    - .env file with PINECONE_API_KEY, VOYAGE_API_KEY, PINECONE_INDEX_NAME
    - Cleaned PDF at scripts/pdfs/21448_clean.pdf
    - Same Pinecone index as ISO 26262 (slikworks-iso26262-hara)
      ISO 21448 vectors are distinguished by standard="iso21448" metadata,
      so they coexist with ISO 26262 vectors without interference.
 
Metadata schema (ISO 21448 vectors):
    {
        "standard":     "iso21448",
        "clause":       "6.3",          # e.g. "6.3", "B.2.1", "Annex A"
        "content_type": "requirement",  # requirement / note / example / definition / guidance
        "page":         45,
        "text":         "..."           # chunk text (capped at 4000 chars for Pinecone limit)
    }
 
Note: ISO 21448 vectors do NOT have a "part" field. ISO 26262 vectors do NOT have
a "standard" field. The retrieve service routes by standard to use the correct filter.
"""

import argparse
import hashlib
import os 
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import voyageai
from pinecone import Pinecone
from pypdf import PdfReader


# =============================================================================
# CONFIGURATION
# =============================================================================

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "slikworks-iso26262-hara")
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "voyage-3-large")

STANDARD = "iso21448"

# Chunking parameters — match ISO 26262 ingestion spec exactly
MIN_TOKENS = 25
MAX_TOKENS = 600
OVERLAP_TOKENS = 50

CHARS_PER_TOKEN = 4
MIN_CHARS = MIN_TOKENS * CHARS_PER_TOKEN   # 100
MAX_CHARS = MAX_TOKENS * CHARS_PER_TOKEN   # 2400
OVERLAP_CHARS = OVERLAP_TOKENS * CHARS_PER_TOKEN # 200

EMBED_BATCH_SIZE = 8
UPSERT_BATCH_SIZE = 100

PDF_DIR  = Path(__file__).parent / "pdfs"
PDF_FILE = PDF_DIR / "21448_clean.pdf"


# Clause detection — same pattern as ISO 26262 ingestion.
# Matches: 3.6 / 6.4.3 / B.2 / B.2.1 / Annex A
# Single top-level numbers (1, 2, 3) are deliberately excluded to avoid
# false positives on list items and page numbers.

CLAUSE_PATTERN = re.compile(
    r"^(?:"
    r"\d+(?:\.\d+)+"           # e.g. 4.2.1, 6.4
    r"|[A-Z]\.\d+(?:\.\d+)*"  # e.g. A.2, B.3.1
    r"|Annex\s+[A-Z]"         # e.g. Annex A
    r")\b"
)

# Boilerplate patterns — pages matching any of these are skipped.
# The PDF has already been watermark-cleaned, but ToC dotted lines and
# the "ISO 21448:2022(E)" page-number header still need filtering.
BOILERPLATE_PATTERNS = [
    re.compile(r"Contents\s+Page"),
    re.compile(r"Foreword\.{10,}"),
    re.compile(r"Introduction\.{10,}"),
    re.compile(r"Scope\.{10,}"),
    re.compile(r"(?:4|5|6|7|8|9|10|11|12)\s+[A-Z][^\n]{0,80}\.{10,}"),  # ToC entries
    re.compile(r"ICS \d+\.\d+"),           # ICS classification line (back matter)
    re.compile(r"Price based on \d+ pages"),
]

def _is_boilerplate(text: str) -> bool:
    for pattern in BOILERPLATE_PATTERNS:
        if pattern.search(text):
            return True
    return False

def _infer_content_type(text: str) -> str:
    t = text.strip().lower()
    if any(kw in t[:80] for kw in ("shall", "shall be", "is required", "is prohibited")):
        return "requirement"
    if re.match(r"note\s*\d*\s*(to entry)?", t[:20]):
        return "note"
    if t.startswith("example"):
        return "example"
    if any(kw in t[:60] for kw in ("means ", "is defined as", "definition")):
        return "definition"
    if t.startswith(("table", "figure")):
        return "table"
    return "guidance"

# =============================================================================
# PDF EXTRACTION
# =============================================================================

def extract_pages(pdf_path: Path) -> list[dict]:
    """
    Extract raw text from each page with page number metadata.
    Skips blank and boilerplate pages.
    Returns list of {"page": int, "text": str}.
    """
    reader  = PdfReader(str(pdf_path))
    pages   = []
    skipped = 0
 
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            skipped += 1
            continue
        if _is_boilerplate(text):
            skipped += 1
            continue
        pages.append({"page": i, "text": text})
 
    if skipped:
        print(f"  Skipped {skipped} boilerplate/blank pages")
 
    return pages
 
 
# =============================================================================
# SECTION-AWARE CHUNKING
# =============================================================================
 
def _detect_clause(line: str) -> str | None:
    """Return clause label if the line is a section heading, else None."""
    line = line.strip()
    if CLAUSE_PATTERN.match(line) and len(line) < 80:
        return line
    return None
 
 
def chunk_pages(pages: list[dict]) -> list[dict]:
    """
    Section-aware chunking for ISO 21448.
 
    Strategy mirrors ISO 26262 ingestion:
    - Split on clause/annex boundaries
    - Prefix each chunk with standard + clause for retrieval context
    - Enforce MIN_CHARS / MAX_CHARS with OVERLAP_CHARS carry-over
    - Skip the preamble (title / foreword / ToC)
 
    Returns list of chunk dicts:
    {
        "chunk_id":     str,   # deterministic MD5 hash
        "standard":     str,   # always "iso21448"
        "clause":       str,   # e.g. "6.3", "Annex A"
        "content_type": str,
        "text":         str,   # includes "ISO 21448 | {clause}" prefix
        "page":         int,
    }
    """
    chunks: list[dict] = []
 
    current_clause = "preamble"
    current_lines: list[str] = []
    current_page  = 1
 
    def _flush(clause: str, lines: list[str], page: int):
        text = "\n".join(lines).strip()
        if len(text) < MIN_CHARS:
            return
        if clause == "preamble":
            return  # skip title page / foreword / ToC
 
        prefix     = f"ISO 21448 | {clause}\n"
        sub_chunks = _split_if_oversized(text, prefix, clause, page)
        chunks.extend(sub_chunks)
 
    def _split_if_oversized(
        text: str, prefix: str, clause: str, page: int
    ) -> list[dict]:
        full_text = prefix + text
        if len(full_text) <= MAX_CHARS:
            return [_make_chunk(full_text, clause, page)]
 
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        result     = []
        window     = prefix
        prev_para  = ""
 
        for para in paragraphs:
            candidate = window + ("\n\n" if window != prefix else "") + para
            if len(candidate) > MAX_CHARS and len(window) > len(prefix):
                result.append(_make_chunk(window, clause, page))
                overlap = prev_para[-OVERLAP_CHARS:] if prev_para else ""
                window  = prefix + (f"[...] {overlap}\n\n" if overlap else "") + para
            else:
                window   = candidate
            prev_para = para
 
        if len(window.strip()) > len(prefix.strip()) + MIN_CHARS:
            result.append(_make_chunk(window, clause, page))
 
        return result
 
    def _make_chunk(text: str, clause: str, page: int) -> dict:
        chunk_id = hashlib.md5(
            f"iso21448|{clause}|{text[:100]}".encode()
        ).hexdigest()
        return {
            "chunk_id":     f"iso21448-{chunk_id}",
            "standard":     STANDARD,
            "clause":       clause,
            "content_type": _infer_content_type(text),
            "text":         text,
            "page":         page,
        }
 
    # ── Main loop ─────────────────────────────────────────────────────────────
    for page_dict in pages:
        page  = page_dict["page"]
        lines = page_dict["text"].split("\n")
 
        for line in lines:
            detected = _detect_clause(line)
            if detected:
                if current_lines:
                    _flush(current_clause, current_lines, current_page)
                current_clause = detected
                current_page   = page
                current_lines  = [line]
            else:
                current_lines.append(line)
 
    if current_lines:
        _flush(current_clause, current_lines, current_page)
 
    return chunks
 
 
# =============================================================================
# EMBEDDING
# =============================================================================
 
def embed_chunks(chunks: list[dict], client: voyageai.Client) -> list[dict]:
    """
    Embed all chunks via voyage-3-large (input_type="document").
    Batched at EMBED_BATCH_SIZE. Pauses 25s between batches for Voyage
    free-tier rate limit (3 RPM / 10K TPM). Reduce to 0.2s after adding
    a payment method to the Voyage dashboard.
    """
    total  = len(chunks)
    texts  = [c["text"] for c in chunks]
    n_batches = -(-total // EMBED_BATCH_SIZE)  # ceiling division
 
    print(f"  Embedding {total} chunks in {n_batches} batches of {EMBED_BATCH_SIZE}...")
 
    for batch_start in range(0, total, EMBED_BATCH_SIZE):
        batch_texts  = texts[batch_start : batch_start + EMBED_BATCH_SIZE]
        batch_chunks = chunks[batch_start : batch_start + EMBED_BATCH_SIZE]
        batch_num    = batch_start // EMBED_BATCH_SIZE + 1
 
        result = client.embed(
            texts      = batch_texts,
            model      = EMBEDDING_MODEL,
            input_type = "document",
        )
 
        for chunk, embedding in zip(batch_chunks, result.embeddings):
            chunk["embedding"] = embedding
 
        print(
            f"    Batch {batch_num}/{n_batches} done "
            f"({min(batch_start + EMBED_BATCH_SIZE, total)}/{total} chunks)"
        )
 
        if batch_start + EMBED_BATCH_SIZE < total:
            print(f"    Waiting 25s (Voyage free-tier rate limit)...")
            time.sleep(25)
 
    return chunks
 
 
# =============================================================================
# PINECONE UPSERT
# =============================================================================
 
def upsert_chunks(chunks: list[dict], index) -> int:
    """
    Upsert embedded chunks into Pinecone.
    Metadata schema: standard, clause, content_type, page, text.
    No "part" field — ISO 21448 is a single document.
    """
    vectors = []
    for chunk in chunks:
        vectors.append({
            "id":     chunk["chunk_id"],
            "values": chunk["embedding"],
            "metadata": {
                "standard":     chunk["standard"],
                "clause":       chunk["clause"],
                "content_type": chunk["content_type"],
                "page":         chunk["page"],
                "text":         chunk["text"][:4000],  # Pinecone metadata limit: 40KB
            },
        })
 
    total_upserted = 0
    n_batches      = -(-len(vectors) // UPSERT_BATCH_SIZE)
 
    for batch_start in range(0, len(vectors), UPSERT_BATCH_SIZE):
        batch = vectors[batch_start : batch_start + UPSERT_BATCH_SIZE]
        index.upsert(vectors=batch)
        total_upserted += len(batch)
        batch_num = batch_start // UPSERT_BATCH_SIZE + 1
        print(
            f"    Upserted batch {batch_num}/{n_batches} "
            f"({total_upserted}/{len(vectors)})"
        )
 
    return total_upserted
 
 
# =============================================================================
# MAIN
# =============================================================================
 
def main():
    parser = argparse.ArgumentParser(description="Ingest ISO 21448 (SOTIF) PDF into Pinecone")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Parse and chunk only — do not embed or upsert",
    )
    parser.add_argument(
        "--clear-first", action="store_true",
        help="Delete all existing ISO 21448 vectors before upserting",
    )
    args = parser.parse_args()
 
    # ── Validate env ──────────────────────────────────────────────────────────
    if not PINECONE_API_KEY:
        print("❌ PINECONE_API_KEY not set in .env"); sys.exit(1)
    if not VOYAGE_API_KEY and not args.dry_run:
        print("❌ VOYAGE_API_KEY not set in .env"); sys.exit(1)
    if not PDF_FILE.exists():
        print(f"❌ PDF not found: {PDF_FILE}")
        print(f"   Place the cleaned PDF at: {PDF_FILE}")
        sys.exit(1)
 
    # ── Init clients ──────────────────────────────────────────────────────────
    voyage_client = voyageai.Client(api_key=VOYAGE_API_KEY) if not args.dry_run else None
    pc            = Pinecone(api_key=PINECONE_API_KEY)
    index         = pc.Index(PINECONE_INDEX_NAME)
 
    stats = index.describe_index_stats()
 
    print(f"\n{'='*55}")
    print(f"  ISO 21448 Ingestion")
    print(f"  Pinecone Index:  {PINECONE_INDEX_NAME}")
    print(f"  Current vectors: {stats.total_vector_count}")
    print(f"  Embedding model: {EMBEDDING_MODEL}")
    print(f"  Dry run:         {args.dry_run}")
    print(f"  Clear first:     {args.clear_first}")
    print(f"{'='*55}\n")
 
    # ── Extract ───────────────────────────────────────────────────────────────
    print(f"📄 Extracting pages from: {PDF_FILE.name}")
    pages = extract_pages(PDF_FILE)
    print(f"  Extracted {len(pages)} content pages")
 
    # ── Chunk ─────────────────────────────────────────────────────────────────
    print(f"\n✂️  Chunking...")
    chunks = chunk_pages(pages)
    print(f"  Generated {len(chunks)} chunks")
 
    if args.dry_run:
        print(f"\n[DRY RUN] Skipping embed + upsert. Sample chunks:\n")
        for i, c in enumerate(chunks[:5]):
            print(f"  --- Chunk {i+1} ---")
            print(f"  clause:       {c['clause']}")
            print(f"  content_type: {c['content_type']}")
            print(f"  page:         {c['page']}")
            print(f"  chars:        {len(c['text'])}")
            print(f"  text preview: {c['text'][:200].replace(chr(10), ' ')}...")
            print()
        print(f"[DRY RUN] {len(chunks)} chunks would be upserted")
        return
 
    # ── Clear ─────────────────────────────────────────────────────────────────
    if args.clear_first:
        print(f"\n🗑️  Clearing existing ISO 21448 vectors...")
        try:
            index.delete(filter={"standard": {"$eq": STANDARD}})
            print(f"  Cleared all standard=iso21448 vectors")
        except Exception as exc:
            print(f"  ⚠️  Clear failed (non-fatal): {exc}")
 
    # ── Embed ─────────────────────────────────────────────────────────────────
    print(f"\n🔢 Embedding...")
    chunks = embed_chunks(chunks, voyage_client)
 
    # ── Upsert ────────────────────────────────────────────────────────────────
    print(f"\n⬆️  Upserting to Pinecone...")
    n = upsert_chunks(chunks, index)
 
    # ── Summary ───────────────────────────────────────────────────────────────
    stats_after = index.describe_index_stats()
    print(f"\n{'='*55}")
    print(f"✅ Ingestion complete")
    print(f"   Chunks generated:       {len(chunks)}")
    print(f"   Vectors upserted:       {n}")
    print(f"   Pinecone total vectors: {stats_after.total_vector_count}")
    print(f"   (ISO 26262 vectors are unaffected)")
    print(f"{'='*55}\n")
 
 
if __name__ == "__main__":
    main()