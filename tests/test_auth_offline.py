from types import SimpleNamespace

import pytest

from srgssr_articles.auth import OAuthClientCredentials, strip_query


def test_strip_query_removes_query_and_fragment():
    url = strip_query("https://example.test/oauth/token?foo=bar#frag")

    assert url == "https://example.test/oauth/token"


def test_get_token_posts_to_clean_token_url_and_caches(monkeypatch):
    calls = []

    class Response:
        status_code = 200
        url = "https://example.test/oauth/token"
        text = ""

        def json(self):
            return {"access_token": "token-1234567890", "expires_in": 3600}

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return Response()

    settings = SimpleNamespace(
        oauth_token_url="https://example.test/oauth/token?subscription-key=secret",
        oauth_client_id="client-id",
        oauth_client_secret="client-secret",
    )
    monkeypatch.setattr("srgssr_articles.auth.requests.post", fake_post)
    monkeypatch.setattr("srgssr_articles.auth.time.time", lambda: 1_000.0)

    auth = OAuthClientCredentials(settings)

    assert auth.get_token() == "token-1234567890"
    assert auth.get_token() == "token-1234567890"
    assert len(calls) == 1
    assert calls[0][0] == "https://example.test/oauth/token"
    assert calls[0][1]["params"] == {"grant_type": "client_credentials"}
    assert calls[0][1]["auth"] == ("client-id", "client-secret")
    assert calls[0][1]["headers"] == {"Cache-Control": "no-cache"}
    assert calls[0][1]["data"] == b""
    assert calls[0][1]["timeout"] == 30


def test_get_token_raises_with_response_details(monkeypatch):
    class Response:
        status_code = 401
        url = "https://example.test/oauth/token"
        text = "unauthorized"

    settings = SimpleNamespace(
        oauth_token_url="https://example.test/oauth/token",
        oauth_client_id="client-id",
        oauth_client_secret="client-secret",
    )
    monkeypatch.setattr("srgssr_articles.auth.requests.post", lambda *args, **kwargs: Response())

    with pytest.raises(RuntimeError, match="Token request failed \\(401\\)"):
        OAuthClientCredentials(settings).get_token()
