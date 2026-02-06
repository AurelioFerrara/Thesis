import os
import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("SRGSSR_OAUTH_CLIENT_ID") or not os.getenv("SRGSSR_OAUTH_CLIENT_SECRET"),
    reason="Missing SRGSSR OAuth credentials",
)


def test_articles_default(client, token):
    resp = client.get("/articles", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200
    payload = resp.json()
    assert "items" in payload


def test_articles_limit(client, token):
    resp = client.get("/articles", params={"limit": 1}, headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200
    payload = resp.json()
    assert len(payload["items"]) <= 1
