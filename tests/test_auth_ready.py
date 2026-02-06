import pytest
from srgssr_articles.settings import Settings
from srgssr_articles.auth import OAuthClientCredentials

def test_oauth_is_approved():
    s = Settings()
    auth = OAuthClientCredentials(s)
    try:
        token = auth.get_token()
    except RuntimeError as e:
        # Pending subscriptions usually show up as 401 here
        pytest.skip(f"OAuth not approved/active yet: {e}")
    assert token and len(token) > 10
