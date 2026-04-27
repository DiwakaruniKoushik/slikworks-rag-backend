from typing import List, Optional
from pydantic import BaseModel, Field

# =============================================================================
# RETRIEVE REQUEST
# =============================================================================

class RetrieveRequest(BaseModel):
    """
    Request body for POST /retrieve.

    Called by HARA (and future modules) to fetch ISO standard context
    before constructing a Claude prompt.
    """

    # The natural-language query to embed and search against Pinecone.
    query: str = Field(..., description="Query string to embed and search")

    # Which ISO standard to retrieve from.
    # - "iso26262": filters by part metadata (ISO 26262 Parts 1+3 by default)
    # - "iso21448": filters by standard="iso21448" metadata (SOTIF)
    # Defaults to "iso26262" for backward compatibility with HARA ISO 26262 flow.
    standard: Optional[str] = Field(
        default="iso26262",
        description='ISO standard to retrieve from. "iso26262" or "iso21448".',
    )

    # ISO 26262 only: which parts to filter by. Ignored when standard="iso21448".
    parts: Optional[List[int]] = Field(
        default=None,
        description="ISO 26262 parts to filter by. Defaults to [1,3]. Ignored for iso21448.",
    )

    # Optional top-K override. Defaults to RAG_TOP_K env var (5).
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=20,
        description="Number of chunks to retrieve. Defaults to service RAG_TOP_K setting.",
    )

    # Optional score threshold override. Defaults to RAG_SCORE_THRESHOLD (0.72).
    score_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score. Defaults to service RAG_SCORE_THRESHOLD setting.",
    )

    # Context tag — used for logging/tracing which module made the call.
    caller: Optional[str] = Field(
        default=None,
        description="Identifier of the calling module (for logging).",
    )


# =============================================================================
# CHUNK — individual retrieved result
# =============================================================================

class RetrievedChunk(BaseModel):
    """A single chunk returned from Pinecone with its metadata and score."""

    chunk_id: str   = Field(..., description="Pinecone vector ID")
    score:    float = Field(..., description="Cosine similarity score (0–1)")
    text:     str   = Field(..., description="Raw chunk text from the standard")
    clause:   str   = Field(..., description="Clause reference, e.g. '6.4.3' or 'Annex A'")
    content_type: str = Field(..., description="Type: requirement / note / example / definition / guidance")

    # ISO 26262 only — None for ISO 21448 vectors (single document, no parts).
    part: Optional[int] = Field(
        default=None,
        description="ISO 26262 part number. None for ISO 21448 chunks.",
    )

    # ISO standard this chunk came from. Populated from metadata where present;
    # defaults to "iso26262" for existing vectors ingested before this field was added.
    standard: str = Field(
        default="iso26262",
        description='ISO standard this chunk belongs to. "iso26262" or "iso21448".',
    )


# =============================================================================
# RETRIEVE RESPONSE
# =============================================================================

class RetrieveResponse(BaseModel):
    """
    Response from POST /retrieve.

    Returns the formatted context block (ready for Claude prompt injection)
    and the raw chunks (for debugging / frontend traceability panels).
    """

    # The formatted block injected into Claude prompts.
    # Empty string if RAG_ENABLED=false or no chunks passed threshold.
    context_block: str = Field(
        ...,
        description="Formatted ISO reference block ready for prompt injection.",
    )

    # Raw chunks for debugging and traceability.
    chunks: List[RetrievedChunk] = Field(
        default_factory=list,
        description="Raw retrieved chunks with scores and metadata.",
    )

    # Whether RAG actually ran.
    rag_used: bool = Field(
        ...,
        description="True if RAG retrieval ran and returned results.",
    )

    # Number of chunks that passed the score threshold.
    chunks_returned: int = Field(
        ...,
        description="Number of chunks returned above the score threshold.",
    )

    # Graceful degradation flag.
    timed_out: bool = Field(
        default=False,
        description="True if retrieval hit the timeout and fell back to zero-shot.",
    )