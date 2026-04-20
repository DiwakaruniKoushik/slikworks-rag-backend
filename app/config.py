import os
from typing import List
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    Environment-aware configuration for slikworks-rag-service.

    Automatically detects:
    - PRODUCTION: When RAILWAY_ENVIRONMENT=production or ENVIRONMENT=production
    - PREVIEW:    When RAILWAY_ENVIRONMENT=preview  or ENVIRONMENT=preview
    - LOCAL:      When running locally (no Railway env vars)
    """

    # ==========================================================================
    # ENVIRONMENT DETECTION
    # ==========================================================================
    ENVIRONMENT:         str = os.getenv("ENVIRONMENT",         "local")
    RAILWAY_ENVIRONMENT: str = os.getenv("RAILWAY_ENVIRONMENT", "")

    # ==========================================================================
    # SERVICE CONFIGURATION
    # ==========================================================================
    SERVICE_PORT: int = int(os.getenv("PORT", "5010"))

    # ==========================================================================
    # PINECONE CONFIGURATION
    # ==========================================================================
    PINECONE_API_KEY:   str = os.getenv("PINECONE_API_KEY",   "")
    PINECONE_INDEX_NAME: str = os.getenv("PINECONE_INDEX_NAME", "slikworks-iso26262-hara")

    # ==========================================================================
    # VOYAGE AI CONFIGURATION (embeddings only)
    # Anthropic's recommended embedding partner for Claude RAG pipelines.
    # 200M free tokens per account — well within SLIKWORKS ingestion volume.
    # voyage-3-large: 1024 dims, outperforms text-embedding-3-large by ~9.74%
    # ==========================================================================
    VOYAGE_API_KEY:       str = os.getenv("VOYAGE_API_KEY",       "")
    EMBEDDING_MODEL:      str = os.getenv("EMBEDDING_MODEL",      "voyage-3-large")
    EMBEDDING_DIMENSIONS: int = int(os.getenv("EMBEDDING_DIMENSIONS", "1024"))

    # ==========================================================================
    # RAG RETRIEVAL CONFIGURATION
    # ==========================================================================
    RAG_ENABLED:              bool  = os.getenv("RAG_ENABLED", "true").lower() == "true"
    RAG_TOP_K:                int   = int(os.getenv("RAG_TOP_K",               "5"))
    RAG_SCORE_THRESHOLD:      float = float(os.getenv("RAG_SCORE_THRESHOLD",   "0.72"))
    RAG_RETRIEVAL_TIMEOUT_MS: int   = int(os.getenv("RAG_RETRIEVAL_TIMEOUT_MS","3000"))

    # Max tokens to include in the injected context block.
    # Approximate — using character count (1 token ≈ 4 chars) as a fast proxy.
    RAG_MAX_CONTEXT_TOKENS: int = int(os.getenv("RAG_MAX_CONTEXT_TOKENS", "2000"))

    # ==========================================================================
    # INTERNAL SERVICE AUTH
    # This service is called backend-to-backend only (no user JWT needed).
    # Callers must supply this secret in the X-Internal-Secret header.
    # ==========================================================================
    INTERNAL_SECRET: str = os.getenv("INTERNAL_SECRET", "")

    # ==========================================================================
    # CORS ORIGINS
    # ==========================================================================
    @property
    def allowed_origins(self) -> List[str]:
        env = self.RAILWAY_ENVIRONMENT or self.ENVIRONMENT

        origins = [
            "http://localhost:3000",
            "http://localhost:3001",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:3001",
            # Allow all SLIKWORKS backends on Railway to call in
            "http://localhost:5001",
            "http://localhost:5002",
            "http://localhost:5003",
            "http://localhost:5004",
            "http://localhost:5005",
        ]

        if env == "production":
            origins.extend([
                "https://slikworks.app",
                "https://www.slikworks.app",
                "https://striking-vision-production-d219.up.railway.app",
            ])
        elif env == "preview":
            origins.extend([
                "https://slikworks-frontend.vercel.app",
                "https://slikworks-frontend-git-develop-*.vercel.app",
                "https://*.vercel.app",
                "https://slikworks-frontend-lyetoz9qe-safe-link-innovations.vercel.app",
                "https://slikworks-frontend-encyxagr1-safe-link-innovations.vercel.app",
            ])

        custom_origins = os.getenv("ALLOWED_ORIGINS", "")
        if custom_origins:
            origins.extend([o.strip() for o in custom_origins.split(",")])

        return origins

    ALLOWED_ORIGINS: List[str] = []

    class Config:
        env_file       = ".env"
        case_sensitive = True
        extra          = "allow"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.ALLOWED_ORIGINS = self.allowed_origins

        env = self.RAILWAY_ENVIRONMENT or self.ENVIRONMENT
        print(f"🔧 RAG Service Configuration:")
        print(f"   Environment:      {env}")
        print(f"   Service Port:     {self.SERVICE_PORT}")
        print(f"   Pinecone Index:   {self.PINECONE_INDEX_NAME}")
        print(f"   Embedding Model:  {self.EMBEDDING_MODEL}")
        print(f"   RAG Enabled:      {self.RAG_ENABLED}")
        print(f"   Top-K:            {self.RAG_TOP_K}")
        print(f"   Score Threshold:  {self.RAG_SCORE_THRESHOLD}")
        print(f"   Timeout (ms):     {self.RAG_RETRIEVAL_TIMEOUT_MS}")
        print(f"   Max Context Tok:  {self.RAG_MAX_CONTEXT_TOKENS}")
        print(f"   CORS Origins:     {len(self.ALLOWED_ORIGINS)} configured")
        print(f"   CORS Origins:     {len(self.ALLOWED_ORIGINS)} configured")
        print(f"   Voyage API Key:   {'set' if self.VOYAGE_API_KEY else '⚠️  NOT SET'}")
        print(f"   Internal Secret:  {'set' if self.INTERNAL_SECRET else '⚠️  NOT SET'}")


settings = Settings()