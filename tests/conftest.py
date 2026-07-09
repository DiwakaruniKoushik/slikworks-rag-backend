# tests/conftest.py
"""
Shared fixtures for slikworks-rag-service.

SEAM (carry forward — differs from project-level's app.db.database):
    State lives in TWO module-global singletons in app.services.rag_retriever:
        _voyage_client   (voyageai.Client | None)
        _pinecone_index  (pinecone Index | None)
    Both are gated by `if <global> is None` in their getters. Pre-seeding the
    globals with a non-None fake short-circuits the getter BEFORE it reads
    settings.*_API_KEY or constructs a real client. So the injection point is:
        monkeypatch.setattr("app.services.rag_retriever._voyage_client", fake)
        monkeypatch.setattr("app.services.rag_retriever._pinecone_index",  fake)
    monkeypatch restores both to None after each test — no cross-test leakage,
    and an unseeded test that hits retrieval fails loudly (getter raises).

NO Docker, NO testcontainers, NO respx:
    Voyage + Pinecone are hosted APIs with no local. We own the client OBJECTS
    (the seeded fakes), not the HTTP layer, so there is nothing to intercept.
    Both SDKs are sync; the retriever calls them via run_in_executor, so the
    fakes are plain sync objects run on the default thread-pool executor.

TIERS:
    - service unit  : call retrieve()/build_context_block() directly, seed fakes.
    - route (integration marker): full ASGI in-process via httpx ASGITransport.
      ASGITransport does NOT run lifespan, so main.py warm-up never fires (main
      is omitted from coverage accordingly).
    - config        : rebuild Settings(_env_file=None) under a scrubbed env via
      build_settings — isolates from any local .env and the import-time singleton.
    - security      : monkeypatch settings.INTERNAL_SECRET, exercise the header.
"""

import time
from types import SimpleNamespace

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.main import app


# =============================================================================
# FAKES — sync, mirror the exact SDK call sites in rag_retriever
# =============================================================================

class FakeVoyageResult:
    def __init__(self, embeddings):
        self.embeddings = embeddings


class FakeVoyageClient:
    """
    Stands in for voyageai.Client. Call site (keyword-only):
        client.embed(texts=[query], model=..., input_type="query")
    Returns one vector per input text. delay/exc drive timeout/error paths.
    """
    def __init__(self, vector=None, delay=0.0, exc=None):
        self.vector = vector if vector is not None else [0.1, 0.2, 0.3, 0.4]
        self.delay  = delay
        self.exc    = exc
        self.calls  = []

    def embed(self, *, texts, model, input_type):
        self.calls.append({"texts": list(texts), "model": model, "input_type": input_type})
        if self.delay:
            time.sleep(self.delay)
        if self.exc:
            raise self.exc
        return FakeVoyageResult(embeddings=[list(self.vector) for _ in texts])


class FakeMatch:
    """Mirrors a Pinecone match: .id / .score / .metadata (dict or None)."""
    def __init__(self, id, score, metadata=None):
        self.id       = id
        self.score    = score
        self.metadata = metadata


class FakeQueryResponse:
    def __init__(self, matches):
        self.matches = matches


class FakePineconeIndex:
    """
    Stands in for the object held by _pinecone_index (pc.Index(...)), NOT the
    Pinecone client. Call site (keyword-only):
        index.query(vector=..., top_k=..., filter=..., include_metadata=True)
    Reads self.matches at call time, so tests can set matches AFTER the client
    fixture is built. query_calls records kwargs for filter/top_k pass-through
    assertions. Keyword-only signature pins the call contract.
    """
    def __init__(self, matches=None, delay=0.0, exc=None):
        self.matches     = list(matches) if matches else []
        self.delay       = delay
        self.exc         = exc
        self.query_calls = []

    def query(self, *, vector, top_k, filter, include_metadata):
        self.query_calls.append({
            "vector":           list(vector),
            "top_k":            top_k,
            "filter":           filter,
            "include_metadata": include_metadata,
        })
        if self.delay:
            time.sleep(self.delay)
        if self.exc:
            raise self.exc
        return FakeQueryResponse(matches=list(self.matches))


# =============================================================================
# FAKE FIXTURES + SEAM SEEDING
# =============================================================================

@pytest.fixture
def fake_voyage():
    return FakeVoyageClient()


@pytest.fixture
def fake_index():
    return FakePineconeIndex()


@pytest.fixture
def seed_singletons(monkeypatch, fake_voyage, fake_index):
    """
    Seed both retriever globals with fakes. Because fixtures are cached per
    test, a test that also requests `fake_index`/`fake_voyage` receives the
    SAME objects that were seeded — mutate `fake_index.matches` to control
    what /retrieve returns. Restored to None after the test by monkeypatch.
    """
    monkeypatch.setattr("app.services.rag_retriever._voyage_client", fake_voyage)
    monkeypatch.setattr("app.services.rag_retriever._pinecone_index", fake_index)
    return SimpleNamespace(voyage=fake_voyage, index=fake_index)


@pytest.fixture
def make_match():
    """
    Factory for FakeMatch. No metadata kwargs => metadata is None (exercises
    the retriever's `match.metadata or {}` guard). With kwargs => dict.
        make_match("c1", 0.88, text="...", clause="6.4.3",
                   content_type="requirement", part=3)
    """
    def _make(chunk_id, score, **metadata):
        return FakeMatch(id=chunk_id, score=score, metadata=metadata or None)
    return _make


# =============================================================================
# ROUTE CLIENT (integration tier) — full ASGI in-process, no lifespan
# =============================================================================

@pytest_asyncio.fixture
async def client(seed_singletons, monkeypatch):
    """
    httpx ASGITransport against the real app with singletons pre-seeded.

    INTERNAL_SECRET is force-blanked here so the route's _verify_internal_secret
    takes the local-dev skip path regardless of the developer's .env (config
    loads .env at import, so a populated INTERNAL_SECRET would otherwise 401
    every POST). Security tests opt INTO auth via the `internal_secret` fixture,
    which sets a value on the same singleton.
    """
    from app.config import settings
    monkeypatch.setattr(settings, "INTERNAL_SECRET", "")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


# =============================================================================
# INTERNAL-SECRET SETTER (security tier)
# =============================================================================

@pytest.fixture
def internal_secret(monkeypatch):
    """Set settings.INTERNAL_SECRET live on the imported singleton (route reads it)."""
    from app.config import settings

    def _set(value):
        monkeypatch.setattr(settings, "INTERNAL_SECRET", value)
        return value
    return _set


# =============================================================================
# CONFIG REBUILD (config tier) — isolate from .env and the import-time singleton
# =============================================================================

# Every env name the Settings model / properties read. Scrubbed before each
# rebuild so the test controls exactly what is set.
_CONFIG_ENV_VARS = [
    "ENVIRONMENT", "RAILWAY_ENVIRONMENT", "PORT",
    "PINECONE_API_KEY", "PINECONE_INDEX_NAME",
    "VOYAGE_API_KEY", "EMBEDDING_MODEL", "EMBEDDING_DIMENSIONS",
    "RAG_ENABLED", "RAG_TOP_K", "RAG_SCORE_THRESHOLD",
    "RAG_RETRIEVAL_TIMEOUT_MS", "RAG_MAX_CONTEXT_TOKENS",
    "INTERNAL_SECRET", "ALLOWED_ORIGINS",
]


@pytest.fixture
def build_settings(monkeypatch):
    """
    Rebuild Settings under a scrubbed env. _env_file=None disables .env loading
    so results are deterministic regardless of a developer's local .env.
        build_settings(ENVIRONMENT="production")
        build_settings(ALLOWED_ORIGINS="https://a.dev,https://b.dev")  # bug #1
    """
    from app.config import Settings

    def _build(**env):
        for key in _CONFIG_ENV_VARS:
            monkeypatch.delenv(key, raising=False)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        return Settings(_env_file=None)

    return _build