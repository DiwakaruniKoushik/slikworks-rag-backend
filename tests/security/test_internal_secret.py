# tests/security/test_internal_secret.py
"""
Internal-secret auth posture for POST /api/v1/retrieve.

STATUS: CHARACTERIZATION (parked decision - analog to the collaboration
backend's webhook-auth question). These tests document what the service does
TODAY; they do NOT assert a target security posture, because the posture is
undecided:

    _verify_internal_secret:
        if not settings.INTERNAL_SECRET:   # unset/blank -> SKIP entirely
            return
        if x_internal_secret != settings.INTERNAL_SECRET:
            raise 401

  => When INTERNAL_SECRET is configured (as it is in the real .env), the guard
     enforces: no/mismatched header -> 401, correct header -> 200.
  => When INTERNAL_SECRET is blank/missing (a misconfigured deploy), retrieval
     is FULLY OPEN to any caller that reaches the service.

The open-when-unset branch is captured by test_open_when_secret_unset below as
a PASSING characterization test. If Sahil rules it a bug (require the secret in
prod/preview regardless), that test flips to a strict-xfail red-spec asserting a
403/401, and the guard grows an environment check - same shape as the webhook
shared-secret red-spec. Until then it stays green and documents reality.

The `client` fixture blanks INTERNAL_SECRET (local-dev path). Here we drive the
secret explicitly via the `internal_secret` fixture (sets it on the singleton),
so these tests own the value and don't depend on the developer's .env.
"""

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import settings
from app.main import app

pytestmark = pytest.mark.security

_SECRET = "s3cr3t-internal-token"


# =============================================================================
# Helper: a client that does NOT blank the secret (unlike the default `client`
# fixture). We build transport inline so the secret set by `internal_secret`
# survives - the shared `client` fixture would overwrite it with "".
# =============================================================================

async def _post(body, headers=None):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        return await ac.post("/api/v1/retrieve", json=body, headers=headers or {})


# =============================================================================
# SECRET CONFIGURED - guard enforces
# =============================================================================

async def test_missing_header_rejected_when_secret_set(seed_singletons, internal_secret):
    internal_secret(_SECRET)  # settings.INTERNAL_SECRET = _SECRET
    resp = await _post({"query": "q", "caller": "hara"})  # no header
    assert resp.status_code == 401
    assert "X-Internal-Secret" in resp.json()["detail"]


async def test_wrong_header_rejected_when_secret_set(seed_singletons, internal_secret):
    internal_secret(_SECRET)
    resp = await _post({"query": "q", "caller": "hara"},
                       headers={"X-Internal-Secret": "wrong-value"})
    assert resp.status_code == 401


async def test_correct_header_accepted_when_secret_set(seed_singletons, internal_secret, monkeypatch):
    internal_secret(_SECRET)
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    seed_singletons.index.matches = []
    resp = await _post({"query": "q", "caller": "hara"},
                       headers={"X-Internal-Secret": _SECRET})
    assert resp.status_code == 200
    assert resp.json()["rag_used"] is False  # empty matches, but auth passed


# =============================================================================
# SECRET UNSET - guard skips (CHARACTERIZATION of the parked risk)
# =============================================================================

async def test_open_when_secret_unset(seed_singletons, internal_secret, monkeypatch):
    """
    CHARACTERIZATION (parked): with INTERNAL_SECRET blank, ANY caller reaches
    retrieval with no header. This documents the misconfigured-deploy exposure.
    If ruled a bug, flip to strict-xfail asserting rejection + add an env guard.
    """
    internal_secret("")  # blank -> skip path
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    seed_singletons.index.matches = []
    resp = await _post({"query": "q", "caller": "hara"})  # no header at all
    assert resp.status_code == 200  # <-- open. Reality today.


async def test_open_when_secret_unset_ignores_any_header(seed_singletons, internal_secret, monkeypatch):
    # When unset, even a garbage header is ignored (guard returns before compare).
    internal_secret("")
    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    seed_singletons.index.matches = []
    resp = await _post({"query": "q"}, headers={"X-Internal-Secret": "anything"})
    assert resp.status_code == 200


# =============================================================================
# HEALTH endpoints are unguarded regardless of secret (intentional - probes)
# =============================================================================

async def test_health_unguarded_when_secret_set(internal_secret):
    internal_secret(_SECRET)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        resp = await ac.get("/api/v1/retrieve/health")
    assert resp.status_code == 200  # no secret needed for health probe