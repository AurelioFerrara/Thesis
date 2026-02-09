import pytest

@pytest.mark.live
def test_articles_default(client, token):
    response = client.get("/articles", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200


@pytest.mark.live
def test_articles_limit(client, token):
    response = client.get(
        "/articles",
        params={"limit": 1},
        headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 200
