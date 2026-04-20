import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.api.v1.retrieve import router as retrieve_router

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt = "%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)

# =============================================================================
# LIFESPAN
# Mirrors HARA lifespan pattern — startup/shutdown hooks.
# No MongoDB here, but good place to warm up Pinecone/Voyage connections
# eagerly so first request doesn't pay cold-start cost.
# =============================================================================
 
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 RAG Service starting up...")
    logger.info(f"   RAG_ENABLED:    {settings.RAG_ENABLED}")
    logger.info(f"   Pinecone Index: {settings.PINECONE_INDEX_NAME}")
    logger.info(f"   Embedding:      {settings.EMBEDDING_MODEL} ({settings.EMBEDDING_DIMENSIONS}d)")
 
    # Eagerly initialise Pinecone index on startup so the first /retrieve
    # request doesn't pay the connection overhead.
    # Skipped if RAG is disabled or keys are missing (local dev without creds).
    if settings.RAG_ENABLED and settings.PINECONE_API_KEY and settings.VOYAGE_API_KEY:
        try:
            from app.services.rag_retriever import _get_pinecone_index, _get_voyage_client
            _get_pinecone_index()
            _get_voyage_client()
            logger.info("✅ Pinecone + Voyage clients initialised")
        except Exception as exc:
            # Non-fatal — service still starts, first request will retry
            logger.warning(f"⚠️  Client warm-up failed (non-fatal): {exc}")
    else:
        logger.info("ℹ️  Skipping client warm-up (RAG disabled or keys not set)")
 
    yield
 
    logger.info("👋 RAG Service shutting down")
 
 
# =============================================================================
# APP
# =============================================================================
 
app = FastAPI(
    title       = "SLIKWORKS RAG Service",
    description = "ISO 26262 retrieval-augmented generation microservice for SLIKWORKS modules",
    version     = "1.0.0",
    lifespan    = lifespan,
)
 
# =============================================================================
# MIDDLEWARE
# =============================================================================
 
app.add_middleware(
    CORSMiddleware,
    allow_origins     = settings.ALLOWED_ORIGINS,
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)
 
# =============================================================================
# ROUTERS
# =============================================================================
 
app.include_router(
    retrieve_router,
    prefix = "/api/v1",
    tags   = ["retrieve"],
)
 
# =============================================================================
# ROOT ENDPOINTS
# =============================================================================
 
@app.get("/", tags=["health"])
async def root():
    return {"message": "SLIKWORKS RAG Service is running"}
 
 
@app.get("/health", tags=["health"])
async def health():
    return {
        "status":  "healthy",
        "service": "slikworks-rag-service",
    }
 