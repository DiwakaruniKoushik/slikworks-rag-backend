import logging
from fastapi import APIRouter, Header, HTTPException, status

from app.config import settings
from app.models.schemas import RetrieveRequest, RetrieveResponse
from app.services.rag_retriever import retrieve
from app.services.rag_prompt_builder import build_context_block

router = APIRouter()
logger = logging.getLogger(__name__)

# =============================================================================
# INTERNAL AUTH
# Backend-to-backend only — no Supabase JWT.
# Callers must pass INTERNAL_SECRET in X-Internal-Secret header.
# Auth is skipped if INTERNAL_SECRET is not configured (safe for local dev).
# =============================================================================

def _verify_internal_secret(x_internal_secret: str = Header(default=None)) -> None:
    if not settings.INTERNAL_SECRET:
        return  # not configured — skip (local dev)
    if x_internal_secret != settings.INTERNAL_SECRET:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,  # fixed: was HTTP_404_UNAUTHORIZED
            detail="Invalid or missing X-Internal-Secret header",
        )


# =============================================================================
# POST /retrieve
# =============================================================================

@router.post(
    "/retrieve",
    response_model=RetrieveResponse,
    summary="Retrieve ISO standard context chunks for a HARA query",
    description=(
        "Embeds the query using voyage-3-large, queries Pinecone filtered by "
        "the requested standard (iso26262 or iso21448), filters by score threshold, "
        "and returns a formatted context block ready for injection into a Claude prompt. "
        "Falls back gracefully to an empty context block on timeout or error."
    ),
)
async def retrieve_context(
    request: RetrieveRequest,
    x_internal_secret: str = Header(default=None),
) -> RetrieveResponse:

    _verify_internal_secret(x_internal_secret)

    logger.info(
        f"[/retrieve] caller={request.caller!r}, standard={request.standard!r}, "
        f"parts={request.parts}, top_k={request.top_k}, "
        f"query={request.query[:80]!r}{'...' if len(request.query) > 80 else ''}"
    )

    chunks, timed_out = await retrieve(
        query           = request.query,
        standard        = request.standard,
        parts           = request.parts,
        top_k           = request.top_k,
        score_threshold = request.score_threshold,
        caller          = request.caller,
    )

    context_block = build_context_block(chunks)
    rag_used      = bool(chunks) and not timed_out

    logger.info(
        f"[/retrieve] done — standard={request.standard!r}, "
        f"chunks={len(chunks)}, rag_used={rag_used}, timed_out={timed_out}"
    )

    return RetrieveResponse(
        context_block   = context_block,
        chunks          = chunks,
        rag_used        = rag_used,
        chunks_returned = len(chunks),
        timed_out       = timed_out,
    )


# =============================================================================
# GET /retrieve/health
# =============================================================================

@router.get(
    "/retrieve/health",
    summary="RAG pipeline health check",
)
async def retrieve_health():
    return {
        "status":           "healthy",
        "rag_enabled":      settings.RAG_ENABLED,
        "embedding_model":  settings.EMBEDDING_MODEL,
        "pinecone_index":   settings.PINECONE_INDEX_NAME,
        "top_k":            settings.RAG_TOP_K,
        "score_threshold":  settings.RAG_SCORE_THRESHOLD,
        "timeout_ms":       settings.RAG_RETRIEVAL_TIMEOUT_MS,
    }