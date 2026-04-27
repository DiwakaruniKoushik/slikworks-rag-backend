import asyncio
import logging
from typing import List, Optional

import voyageai
from pinecone import Pinecone

from app.config import settings
from app.models.schemas import RetrievedChunk

logger = logging.getLogger(__name__)

# =============================================================================
# CLIENT SINGLETONS
# Lazy initialisation — created on first call, not at import time.
# Avoids Railway cold-start failures if env vars aren't set yet.
# Note: voyageai SDK is sync-only — all calls run via run_in_executor.
# =============================================================================

_voyage_client: Optional[voyageai.Client] = None
_pinecone_index = None   # fixed: was "_pincone_index" (typo) causing cache miss on every call


def _get_voyage_client() -> voyageai.Client:
    global _voyage_client
    if _voyage_client is None:
        if not settings.VOYAGE_API_KEY:
            raise ValueError("VOYAGE_API_KEY is not set")
        _voyage_client = voyageai.Client(api_key=settings.VOYAGE_API_KEY)
    return _voyage_client


def _get_pinecone_index():
    global _pinecone_index
    if _pinecone_index is None:
        if not settings.PINECONE_API_KEY:
            raise ValueError("PINECONE_API_KEY is not set")
        pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        _pinecone_index = pc.Index(settings.PINECONE_INDEX_NAME)
        logger.info(f"[RAG] Pinecone index '{settings.PINECONE_INDEX_NAME}' connected")
    return _pinecone_index


# =============================================================================
# METADATA FILTER BUILDER
# Routes to the correct Pinecone filter based on which standard is requested.
#
# ISO 26262 vectors: have "part" metadata field (int), no "standard" field.
# ISO 21448 vectors: have "standard"="iso21448" metadata, no "part" field.
# Both coexist in the same Pinecone index — filters keep them separate.
# =============================================================================

def _build_metadata_filter(standard: str, parts: Optional[List[int]]) -> dict:
    """
    Build the Pinecone metadata filter for a retrieval request.

    - standard="iso26262": filter by part in [1,3] (or caller-supplied parts)
    - standard="iso21448": filter by standard="iso21448"
    """
    if standard == "iso21448":
        return {"standard": {"$eq": "iso21448"}}

    # iso26262 (default) — filter by part
    effective_parts = parts if parts is not None else [1, 3]
    return {"part": {"$in": effective_parts}}


# =============================================================================
# EMBED QUERY
# =============================================================================

async def _embed_query(query: str) -> List[float]:
    """
    Embed a query string using voyage-3-large (1024 dimensions).
    input_type="query" optimises the vector for retrieval (vs "document" for ingestion).
    Voyage SDK is sync — runs in executor to avoid blocking the event loop.
    """
    client = _get_voyage_client()
    loop   = asyncio.get_event_loop()

    result = await loop.run_in_executor(
        None,
        lambda: client.embed(
            texts      = [query],
            model      = settings.EMBEDDING_MODEL,
            input_type = "query",
        ),
    )
    return result.embeddings[0]


# =============================================================================
# RETRIEVE — PUBLIC ENTRY POINT
# =============================================================================

async def retrieve(
    query:           str,
    standard:        Optional[str]       = None,
    parts:           Optional[List[int]] = None,
    top_k:           Optional[int]       = None,
    score_threshold: Optional[float]     = None,
    caller:          Optional[str]       = None,
) -> tuple[List[RetrievedChunk], bool]:
    """
    Retrieve ISO standard chunks from Pinecone relevant to the query.

    Args:
        query:           Natural language query string.
        standard:        "iso26262" (default) or "iso21448".
        parts:           ISO 26262 part filter (ignored for iso21448).
        top_k:           Number of chunks to retrieve. Defaults to RAG_TOP_K.
        score_threshold: Minimum similarity score. Defaults to RAG_SCORE_THRESHOLD.
        caller:          Calling module identifier for log tagging.

    Returns:
        (chunks, timed_out)
        - chunks:    list of RetrievedChunk above the score threshold
        - timed_out: True if retrieval exceeded RAG_RETRIEVAL_TIMEOUT_MS

    Behaviour:
        - Returns ([], False) immediately if RAG_ENABLED=false
        - Returns ([], True)  if retrieval times out (caller falls back to zero-shot)
        - Never raises — all exceptions are caught and logged
    """
    tag = f"[RAG:{caller}]" if caller else "[RAG]"

    if not settings.RAG_ENABLED:
        logger.info(f"{tag} RAG_ENABLED=false — skipping retrieval")
        return [], False

    effective_standard  = standard or "iso26262"
    effective_top_k     = top_k if top_k is not None else settings.RAG_TOP_K
    effective_threshold = score_threshold if score_threshold is not None else settings.RAG_SCORE_THRESHOLD
    timeout_s           = settings.RAG_RETRIEVAL_TIMEOUT_MS / 1000.0

    logger.info(
        f"{tag} Retrieving — standard={effective_standard}, "
        f"parts={parts}, top_k={effective_top_k}, "
        f"threshold={effective_threshold}, timeout={timeout_s}s"
    )

    try:
        chunks, timed_out = await asyncio.wait_for(
            _do_retrieve(
                query           = query,
                standard        = effective_standard,
                parts           = parts,
                top_k           = effective_top_k,
                score_threshold = effective_threshold,
                tag             = tag,
            ),
            timeout=timeout_s,
        )
        return chunks, timed_out

    except asyncio.TimeoutError:
        logger.warning(
            f"{tag} Retrieval timed out after {settings.RAG_RETRIEVAL_TIMEOUT_MS}ms "
            f"— falling back to zero-shot"
        )
        return [], True

    except Exception as exc:
        logger.error(f"{tag} Retrieval failed: {exc}", exc_info=True)
        return [], False


# =============================================================================
# _DO_RETRIEVE — INNER ASYNC OPERATION
# =============================================================================

async def _do_retrieve(
    query:           str,
    standard:        str,
    parts:           Optional[List[int]],
    top_k:           int,
    score_threshold: float,
    tag:             str,
) -> tuple[List[RetrievedChunk], bool]:
    """
    Inner async retrieval — embed → query Pinecone → filter by threshold.
    Separated so asyncio.wait_for wraps the full operation cleanly.
    """

    # 1. Embed
    vector = await _embed_query(query)
    logger.debug(f"{tag} Query embedded ({len(vector)} dims)")

    # 2. Build metadata filter
    metadata_filter = _build_metadata_filter(standard, parts)
    logger.debug(f"{tag} Metadata filter: {metadata_filter}")

    # 3. Query Pinecone (sync SDK → executor)
    index = _get_pinecone_index()
    loop  = asyncio.get_event_loop()

    query_response = await loop.run_in_executor(
        None,
        lambda: index.query(
            vector           = vector,
            top_k            = top_k,
            filter           = metadata_filter,
            include_metadata = True,
        ),
    )

    # 4. Filter by score threshold and build RetrievedChunk list
    chunks: List[RetrievedChunk] = []

    for match in query_response.matches:
        if match.score < score_threshold:
            logger.debug(
                f"{tag} Dropping chunk {match.id} — "
                f"score {match.score:.3f} < threshold {score_threshold}"
            )
            continue

        meta = match.metadata or {}

        chunks.append(RetrievedChunk(
            chunk_id     = match.id,
            score        = round(match.score, 4),
            text         = meta.get("text", ""),
            clause       = meta.get("clause", ""),
            content_type = meta.get("content_type", ""),
            # part: present for ISO 26262, absent for ISO 21448
            part         = int(meta["part"]) if "part" in meta else None,
            # standard: present for ISO 21448, default to "iso26262" for old vectors
            standard     = meta.get("standard", "iso26262"),
        ))

    logger.info(
        f"{tag} Retrieved {len(chunks)}/{len(query_response.matches)} chunks "
        f"above threshold {score_threshold}"
    )

    return chunks, False