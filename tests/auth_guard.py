import pytest
from srgssr_articles.settings import Settings
from srgssr_articles.auth import OAuthClientCredentials

@pytest.fixture(scope="session")
def token():
    s = Settings()
    auth = OAuthClientCredentials(s)
    try:
        tok = auth.get_token()
    except Exception as e:
        pytest.skip(f"OAuth not approved/active yet: {e}")
    if not tok or len(tok) < 10:
        pytest.skip("OAuth token missing/empty (likely pending approval)")
    return tok
