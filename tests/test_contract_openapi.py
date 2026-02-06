import os
import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("SRGSSR_OAUTH_CLIENT_ID") or not os.getenv("SRGSSR_OAUTH_CLIENT_SECRET"),
    reason="Missing SRGSSR OAuth credentials",
)


import schemathesis
from srgssr_articles.settings import Settings
from srgssr_articles.auth import OAuthClientCredentials

settings = Settings()

schema = schemathesis.openapi.from_path("openapi/srgssr-articles-v2.yaml")

@schema.include(method="GET", path="/articles").parametrize()
def test_articles_contract(case, token):
    resp = case.call(headers={"Authorization": f"Bearer {token}"})
    case.validate_response(resp)