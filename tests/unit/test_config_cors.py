# tests/unit/test_config_cors.py
"""
Config + CORS specs for app.config.Settings.

Two things under test:
  1. The `allowed_origins` PROPERTY - env-driven origin list (base localhost
     always, prod/preview extensions, RAILWAY_ENVIRONMENT precedence, custom
     ALLOWED_ORIGINS append). Covered directly to keep config.py in coverage.
  2. Bug #1 (xfail) - ALLOWED_ORIGINS is ALSO a typed model FIELD (List[str]),
     so pydantic-settings v2 JSON-decodes the ALLOWED_ORIGINS env var at
     construction, BEFORE __init__ assigns the property result. Setting it in
     the documented comma-separated form crashes Settings() at boot.

All construction goes through the build_settings fixture (Settings(_env_file=None)
under a scrubbed env) so results don't depend on a developer's local .env or the
import-time singleton.
"""

import pytest


# =============================================================================
# PROPERTY - base + environment arms
# =============================================================================

def test_base_localhost_origins_always_present(build_settings):
    s = build_settings(ENVIRONMENT="local")
    assert "http://localhost:3000" in s.ALLOWED_ORIGINS
    assert "http://127.0.0.1:3001" in s.ALLOWED_ORIGINS
    # Sibling-backend localhost ports are always allowed in.
    assert "http://localhost:5001" in s.ALLOWED_ORIGINS


def test_local_env_has_no_prod_or_preview_origins(build_settings):
    s = build_settings(ENVIRONMENT="local")
    assert "https://slikworks.app" not in s.ALLOWED_ORIGINS
    assert "https://slikworks-frontend.vercel.app" not in s.ALLOWED_ORIGINS


def test_production_env_extends_prod_origins(build_settings):
    s = build_settings(ENVIRONMENT="production")
    assert "https://slikworks.app" in s.ALLOWED_ORIGINS
    assert "https://www.slikworks.app" in s.ALLOWED_ORIGINS
    # Preview-only origins must NOT leak into production.
    assert "https://slikworks-frontend.vercel.app" not in s.ALLOWED_ORIGINS


def test_preview_env_extends_preview_origins(build_settings):
    s = build_settings(ENVIRONMENT="preview")
    assert "https://slikworks-frontend.vercel.app" in s.ALLOWED_ORIGINS
    # Production-only origins must NOT leak into preview.
    assert "https://slikworks.app" not in s.ALLOWED_ORIGINS


def test_railway_environment_takes_precedence_over_environment(build_settings):
    # env = self.RAILWAY_ENVIRONMENT or self.ENVIRONMENT - RAILWAY wins when set.
    s = build_settings(RAILWAY_ENVIRONMENT="production", ENVIRONMENT="local")
    assert "https://slikworks.app" in s.ALLOWED_ORIGINS


def test_empty_railway_environment_falls_through_to_environment(build_settings):
    # RAILWAY_ENVIRONMENT="" is falsy -> env resolves to ENVIRONMENT.
    s = build_settings(RAILWAY_ENVIRONMENT="", ENVIRONMENT="preview")
    assert "https://slikworks-frontend.vercel.app" in s.ALLOWED_ORIGINS


# =============================================================================
# PROPERTY - custom origins append
#
# The property reads os.getenv("ALLOWED_ORIGINS") LIVE and splits on comma.
# We set the env var AFTER construction and call the property directly, because
# setting it BEFORE construction triggers Bug #1 (the field-parse crash below).
# This isolates the property's custom-origins branch from the field bug.
# =============================================================================

def test_custom_origins_appended_via_property(build_settings, monkeypatch):
    s = build_settings(ENVIRONMENT="local")  # no ALLOWED_ORIGINS env yet -> no crash
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://custom-a.dev,https://custom-b.dev")
    origins = s.allowed_origins  # property, live getenv
    assert "https://custom-a.dev" in origins
    assert "https://custom-b.dev" in origins


def test_custom_origins_stripped_of_whitespace(build_settings, monkeypatch):
    s = build_settings(ENVIRONMENT="local")
    monkeypatch.setenv("ALLOWED_ORIGINS", " https://spaced.dev , https://tight.dev ")
    origins = s.allowed_origins
    assert "https://spaced.dev" in origins
    assert "https://tight.dev" in origins


# =============================================================================
# BUG #1 (xfail, strict) - ALLOWED_ORIGINS env in documented comma form crashes boot
#
# `ALLOWED_ORIGINS: List[str] = []` is a typed field, so pydantic-settings v2
# treats the ALLOWED_ORIGINS env var as complex and json.loads() it during
# super().__init__() - before __init__ assigns self.ALLOWED_ORIGINS = property.
# A comma-separated value (the format the property itself expects and the code
# documents) is not valid JSON -> construction raises -> import app.config -> boot
# crash on Railway.
#
# NOTE: raises is intentionally NOT pinned - the exact pydantic-settings
# exception type is a library internal we can't verify offline, and the spec is
# "construction blows up", not "raises class X". When fixed (drop the field so
# the property owns the env name), Settings() constructs and the property splits
# the value -> both assertions pass -> XPASS -> strict xfail fails -> remove marker.
# =============================================================================

@pytest.mark.xfail(
    strict=True,
    reason=(
        "Bug #1: ALLOWED_ORIGINS is a typed List[str] field; pydantic-settings "
        "v2 JSON-parses the comma-separated env var at construction and crashes "
        "before the property runs. Fix: drop the field, let allowed_origins own "
        "the ALLOWED_ORIGINS env name."
    ),
)
def test_comma_separated_allowed_origins_env_does_not_crash_boot(build_settings):
    s = build_settings(ALLOWED_ORIGINS="https://a.dev,https://b.dev")
    assert "https://a.dev" in s.ALLOWED_ORIGINS
    assert "https://b.dev" in s.ALLOWED_ORIGINS