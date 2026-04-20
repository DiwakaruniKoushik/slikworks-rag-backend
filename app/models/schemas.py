from typing import List, Optional
from pydantic import BaseModel, Field

# =============================================================================
# RETRIEVE REQUEST
# =============================================================================

class RetrieveRequest(BaseModel):
    """
    Request body for POST /retrieve.
 
    Called by HARA (and future modules) to fetch ISO 26262 context
    before constructing a Claude prompt.
    """
    
    # The natural-language query to embed and search against Pinecone.
    # Callers should use the template:
    #   "ISO 26262 Part 3 guidance for: Hazard: {x}, Vehicle function: {y}, Parameter: {z}"
    
    query: str = Field(..., description="Query string to embed and search")
    
    # Optional part filter override. Defaults to [1, 3] per pipeline spec.
    # Pass [1, 2, 3, 4] to search across more parts once ingested.
    parts: Optional[List[int]] = Field(
        default=None,
        description="ISO 26262 parts to filter by. Defaults to [1,3]."
    )
    
    # Optional top-K override. Defaults to RAG_TOP_K env var (5).
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=20,
        description="Numbeer of chunks to retrieve. Defaults to service RAG_TOP_K setting.",
    )
    
    # Optional score threshold override. Defaults to RAG_SCORE_THRESHOLD (0.72).
    score_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score. Defaults to service RAG_SCORE_THRESHOLD setting.",
    )
    
    # Context tag — used for logging/tracing which module made the call.
    # e.g. "hara", "fmea", "fmeda", "stpa"
    caller: Optional[str] = Field(
        default=None,
        description="Identifier of the calling module ( for logging ).",
    )
    
    
# =============================================================================
# CHUNK — individual retrieved result
# =============================================================================

class RetrievedChunk(BaseModel):
    """A single chunk returned from Pinecone with its metadata and score."""
    
    chunk_id: str = Field(..., description="Pinecone vector ID")
    score: float = Field(..., description="Cosine similarity score (0-1)")
    text: str = Field(..., description="Raw chunk text from the standard")
    part: int = Field(..., description="ISO 26262 part number")
    clause: str = Field(..., description="Clause reference, e.g. '3-6.4.3")
    content_type: str = Field(..., description="Type of content, e.g. 'requirement', 'note', 'table'")
    
# =============================================================================
# RETRIEVE RESPONSE
# =============================================================================

class RetrieveResponse(BaseModel):
    """
    Response from POST /retrieve.
 
    Returns both the formatted context block (ready to inject into a Claude prompt)
    and the raw chunks (for debugging / frontend traceability panels).
    """
 
    # The formatted block injected into Claude prompts.
    # Empty string if RAG_ENABLED=false or no chunks passed threshold.
    context_block: str = Field(
        ...,
        description="Formatted ISO 26262 reference block ready for prompt injection.",
    )
 
    # Raw chunks for debugging and traceability.
    chunks: List[RetrievedChunk] = Field(
        default_factory=list,
        description="Raw retrieved chunks with scores and metadata.",
    )
 
    # Whether RAG actually ran (False if RAG_ENABLED=false or timed out).
    rag_used: bool = Field(
        ...,
        description="True if RAG retrieval ran and returned results.",
    )
 
    # Number of chunks that passed the score threshold.
    chunks_returned: int = Field(
        ...,
        description="Number of chunks returned above the score threshold.",
    )
 
    # Graceful degradation flag — True if retrieval timed out.
    timed_out: bool = Field(
        default=False,
        description="True if retrieval hit the timeout and fell back to zero-shot.",
    )