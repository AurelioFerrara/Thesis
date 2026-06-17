from types import SimpleNamespace

from srgssr_articles.client import SRGSSRArticlesClient


class SessionSpy:
    def __init__(self):
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return SimpleNamespace(status_code=200)


def test_get_adds_bearer_token_and_default_timeout(monkeypatch):
    monkeypatch.setattr(
        "srgssr_articles.client.OAuthClientCredentials",
        lambda settings: SimpleNamespace(get_token=lambda: "token-123"),
    )

    client = SRGSSRArticlesClient(SimpleNamespace(base_url="https://api.example.test/"))
    session = SessionSpy()
    client.session = session

    response = client.get("/articles", params={"limit": 1})

    assert response.status_code == 200
    assert session.calls == [
        (
            "https://api.example.test/articles",
            {
                "headers": {"Authorization": "Bearer token-123"},
                "timeout": 30,
                "params": {"limit": 1},
            },
        )
    ]


def test_get_keeps_caller_authorization_header(monkeypatch):
    auth = SimpleNamespace(get_token=lambda: (_ for _ in ()).throw(AssertionError("token fetched")))
    monkeypatch.setattr("srgssr_articles.client.OAuthClientCredentials", lambda settings: auth)

    client = SRGSSRArticlesClient(SimpleNamespace(base_url="https://api.example.test"))
    session = SessionSpy()
    client.session = session

    client.get("/articles", headers={"Authorization": "Bearer provided"})

    assert session.calls[0][1]["headers"] == {"Authorization": "Bearer provided"}
