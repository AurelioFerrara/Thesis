import pytest


@pytest.mark.live
def test_oauth_is_approved(settings):
    from srgssr_articles.auth import OAuthClientCredentials

    auth = OAuthClientCredentials(settings)
    try:
        token = auth.get_token()
    except RuntimeError as e:
        # Pending subscriptions usually show up as 401 here
        pytest.skip(f"OAuth not approved/active yet: {e}")
    assert token and len(token) > 10
