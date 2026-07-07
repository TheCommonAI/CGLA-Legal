"""Smoke tests for the built-in rate limiting.

Run with:
  python3 test_rate_limits.py

This does NOT need Ollama to be running — the test question hits the keyword
pre-pass and the graph path, so the LLM explanation step is allowed to fail.
"""

import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(__file__))

import app as app_module  # noqa: E402


# The /query route calls this to narrate the graph outcome. We don't need real
# LLM latency for rate-limit tests, so stub it to an instant empty response.
def _stub_explain(*args, **kwargs):
    return {}


QUERY_PAYLOAD = {"question": "My landlord entered without notice", "state": "SA"}
SHARE_PAYLOAD = {
    "question": "test",
    "state": "SA",
    "outcome": "landlord_entry_unlawful",
    "explanation": "test",
}


def _client():
    return app_module.app.test_client()


def test_robots_txt():
    app_module.app.config["TESTING"] = True
    app_module._RATE_BUCKETS.clear()
    r = _client().get("/robots.txt")
    assert r.status_code == 200, r.status_code
    data = r.data.decode()
    assert "Disallow: /query" in data
    assert "Disallow: /feedback" in data
    assert "Disallow: /share" in data
    assert "Disallow: /admin" in data
    assert "Allow: /" in data


def test_query_rate_limit_enforced():
    app_module.app.config["TESTING"] = False
    app_module._RATE_BUCKETS.clear()
    client = _client()

    with patch.object(app_module, "stream_explain_outcome", _stub_explain):
        for i in range(10):
            r = client.post("/query", json=QUERY_PAYLOAD)
            assert r.status_code == 200, f"request {i + 1} returned {r.status_code}"

        r = client.post("/query", json=QUERY_PAYLOAD)
        assert r.status_code == 429, f"expected 429, got {r.status_code}"
        assert "Retry-After" in r.headers


def test_rate_limits_disabled_in_testing_mode():
    app_module.app.config["TESTING"] = True
    app_module._RATE_BUCKETS.clear()
    client = _client()

    with patch.object(app_module, "stream_explain_outcome", _stub_explain):
        for i in range(15):
            r = client.post("/query", json=QUERY_PAYLOAD)
            assert r.status_code == 200, f"request {i + 1} returned {r.status_code}"


def test_share_rate_limit_enforced():
    app_module.app.config["TESTING"] = False
    app_module._RATE_BUCKETS.clear()
    client = _client()

    for i in range(20):
        r = client.post("/share", json=SHARE_PAYLOAD)
        assert r.status_code == 200, f"request {i + 1} returned {r.status_code}"

    r = client.post("/share", json=SHARE_PAYLOAD)
    assert r.status_code == 429, f"expected 429, got {r.status_code}"


def test_admin_hidden_when_disabled():
    app_module.app.config["TESTING"] = False
    app_module._RATE_BUCKETS.clear()
    client = _client()

    # No ADMIN_PASSWORD — the route should still be hidden (404) before any
    # rate-limit response, so we don't leak that /admin exists.
    original = app_module.ADMIN_PASSWORD
    try:
        app_module.ADMIN_PASSWORD = ""
        r = client.get("/admin/feedback")
        assert r.status_code == 404, r.status_code
    finally:
        app_module.ADMIN_PASSWORD = original


def test_admin_rate_limit_runs_before_auth_when_enabled():
    app_module.app.config["TESTING"] = False
    app_module._RATE_BUCKETS.clear()
    client = _client()

    original = app_module.ADMIN_PASSWORD
    try:
        app_module.ADMIN_PASSWORD = "smoketest"
        # Without credentials we get 401; after 30 attempts the bucket empties
        # and rate limiting returns 429 before auth is checked.
        for i in range(30):
            r = client.get("/admin/feedback")
            assert r.status_code == 401, f"request {i + 1} returned {r.status_code}"
        r = client.get("/admin/feedback")
        assert r.status_code == 429, f"expected 429, got {r.status_code}"
    finally:
        app_module.ADMIN_PASSWORD = original


if __name__ == "__main__":
    test_robots_txt()
    print("✓ robots.txt")
    test_query_rate_limit_enforced()
    print("✓ POST /query rate limit enforced")
    test_rate_limits_disabled_in_testing_mode()
    print("✓ Rate limits bypassed in TESTING mode")
    test_share_rate_limit_enforced()
    print("✓ POST /share rate limit enforced")
    test_admin_hidden_when_disabled()
    print("✓ /admin remains hidden when ADMIN_PASSWORD unset")
    test_admin_rate_limit_runs_before_auth_when_enabled()
    print("✓ /admin rate limit runs before auth when enabled")
    print("\nAll rate-limit smoke tests passed.")
