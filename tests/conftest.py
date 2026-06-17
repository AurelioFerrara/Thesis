import os

import pytest

REQUIRED_LIVE_ENV = (
    "SRGSSR_BASE_URL",
    "SRGSSR_OAUTH_TOKEN_URL",
    "SRGSSR_OAUTH_CLIENT_ID",
    "SRGSSR_OAUTH_CLIENT_SECRET",
)


def pytest_addoption(parser):
    parser.addoption(
        "--run-live",
        action="store_true",
        default=False,
        help="run tests that call the real SRG SSR API",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-live"):
        return

    skip_live = pytest.mark.skip(reason="live API tests require --run-live")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


@pytest.fixture(scope="session")
def settings():
    missing = [name for name in REQUIRED_LIVE_ENV if not os.environ.get(name)]
    if missing:
        pytest.skip("live API credentials are missing: " + ", ".join(missing))

    from srgssr_articles.settings import Settings

    return Settings()

@pytest.fixture(scope="session")
def token(settings):
    from srgssr_articles.auth import OAuthClientCredentials

    auth = OAuthClientCredentials(settings)
    try:
        tok = auth.get_token()
    except Exception as e:
        pytest.skip(f"OAuth not approved/active yet: {e}")
    if not tok or len(tok) < 10:
        pytest.skip("OAuth token missing/empty (likely pending approval)")
    return tok

@pytest.fixture(scope="session")
def client(settings):
    from srgssr_articles.client import SRGSSRArticlesClient

    return SRGSSRArticlesClient(settings)
