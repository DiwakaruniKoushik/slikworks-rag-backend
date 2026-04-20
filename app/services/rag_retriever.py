import asyncio 
import logging
from typing import List, Optional

import voyageai
from pinecone import Pinecone

from app.config import settings
from app.models.schemas import RetrievedChunk

logger = logging.getLogger(__name__)

# =============================================================================
# CLIENT INITIALISATION
# Lazy singletons — initialised on first call, not at import time.
# Avoids Railway cold-start failures if env vars aren't set yet.
# Note: voyageai SDK is sync-only — all calls run via run_in_executor.
# =============================================================================

_voyage_client: Optional[voyageai.Client] = None
_pincone_index = None

def _get_voyage_client() -> voyageai.Client:
    global _voyage_client
    if _voyage_client is None:
        if not settings.VOYAGE_API_KEY:
            raise ValueError("VOYAGE_API_KEY is not set")
        _voyage_client = voyageai.Client(api_key=settings.VOYAGE_API_KEY)
        
    return _voyage_client

def _get_pinecone_index():
    global _pincone_index
    if _pincone_index is None:
        if not settings.PINECONE_API_KEY:
            raise ValueError("PINECONE_API_KEY iss not set")
        pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        _pinecone_index = pc.Index(settings.PINECONE_INDEX_NAME)
        logger.info(f"[RAG] Pinecone index '{settings.PINECONE_INDEX_NAME}' connected")
        
    return _pinecone_index

# =============================================================================
# EMBED QUERY
# =============================================================================
 
async def _embed_query(query: str) -> List[float]:
    """
    Embed a query string using voyage-3-large (1024 dimensions).
    Voyage SDK is sync — runs in executor to avoid blocking the event loop.
    input_type="query" tells Voyage to optimise the vector for retrieval queries
    (as opposed to "document" used during ingestion).
    """
    
    client = _get_voyage_client()
    loop = asyncio.get_event_loop()
    
    result = await loop.run_in_executor(
        None,
        lambda: client.embed(
            texts = [query],
            model = settings.EMBEDDING_MODEL,
            input_type = "query",
        )
    )
    return result.embeddings[0]


# =============================================================================
# RETRIEVE
# =============================================================================

async def retrieve(
    query: str,
    parts: Optional[List[int]] = None,
    top_k: Optional[int] = None,
    score_threshold: Optional[float] = None,
    caller: Optional[str] = None,
) -> tuple[List[RetrievedChunk], bool]:
    """
    Retrieve ISO 26262 chunks from Pinecone relevant to the query.
 
    Returns:
        (chunks, timed_out)
        - chunks:     list of RetrievedChunk above the score threshold
        - timed_out:  True if retrieval exceeded RAG_RETRIEVAL_TIMEOUT_MS
 
    Behaviour:
        - Returns ([], False) immediately if RAG_ENABLED=false
        - Returns ([], True)  if retrieval times out — caller falls back to zero-shot
        - Never raises — all exceptions are caught and logged
    """
    tag = f"[RAG:{caller}]" if caller else "[RAG]"
    
    # Feature flag
    if not settings.RAG_ENABLED:
        logger.info(f"{tag} RAG_ENABLED=false - skipping retrieval")
        return [], False
    
    effective_parts = parts if parts is not None else [1,3]
    effective_top_k = top_k if top_k is not None else settings.RAG_TOP_K
    effective_threshold = score_threshold if score_threshold is not None else settings.RAG_SCORE_THRESHOLD
    timeout_s = settings.RAG_RETRIEVAL_TIMEOUT_MS / 1000.0
    
    logger.info(
        f"{tag} Retrieving — parts={effective_parts}, "
        f"top_k={effective_top_k}, threshold={effective_threshold}, "
        f"timeout={timeout_s}s"
    )
    
    try:
        chunks, timed_out = await asyncio.wait_for(
            _do_retrieve(
                query = query,
                parts = effective_parts,
                top_k = effective_top_k,
                score_threshold = effective_threshold,
                tag = tag,
            ),
            timeout= timeout_s,
        )
        
        return chunks, timed_out
    except asyncio.TimeoutError:
        logger.warning(
            f"{tag} Retrieval timed out after {settings.RAG_RETRIEVAL_TIMEOUT_MS}ms "
            f"— falling back to zero-shot"
        )
        
        return [], True
    
    except Exception as exc:
        logger.error(f"{tag} Retrieval failed: {exc}")
        return [], False
    

async def _do_retrieve(
    query: str,
    parts: List[int],
    top_k: int,
    score_threshold: float,
    tag: str,
) -> tuple[List[RetrievedChunk], bool]:
    """
    Inner async retrieval — embed → query Pinecone → filter by threshold.
    Separated so asyncio.wait_for wraps the full operation cleanly.
    """
    
    # 1. Embed
    vector = await _embed_query(query)
    logger.debug(f"{tag} Query embedded ({len(vector)} dims)")
    
    # 2. Build Pinecone metadata filter
    metadata_filter = {"part": { "$in": parts}}
    
    # 3. Quuery Pinecone (sync SDK -> executor)
    index = _get_pinecone_index()
    loop = asyncio.get_event_loop()
    
    query_response = await loop.run_in_executor(
        None, 
        lambda: index.query(
            vector = vector,
            top_k = top_k,
            filter = metadata_filter,
            include_metadata = True,
        ),
    )
    
    # 4. Filter by threshold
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
            chunk_id = match.id,
            score = round(match.score, 4),
            text = meta.get("text", ""),
            part = int(meta.get("part", 0)),
            clause = meta.get("clause", ""),
            content_type = meta.get("content_type", ""),
        ))
        
    logger.info(
        f"{tag} Retrieved {len(chunks)}/{len(query_response.matches)} chunks "
        f"above threshold {score_threshold}"
    )
    
    return chunks, False

