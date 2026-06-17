import pytest
import schemathesis


schema = schemathesis.openapi.from_path("openapi/srgssr-articles-v2.yaml")

@pytest.mark.live
@schema.include(method="GET", path="/articles").parametrize()
def test_articles_contract(case, token, settings):
    resp = case.call(
        base_url=settings.base_url,
        headers={"Authorization": f"Bearer {token}"},
    )
    case.validate_response(resp)
