import requests
from .auth import OAuthClientCredentials
from .settings import Settings

class SRGSSRArticlesClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.auth = OAuthClientCredentials(settings)
        self.session = requests.Session()

    def get(self, path: str, **kwargs):
        headers = kwargs.pop("headers", {}) or {}

        # Only fetch token if caller didn't provide Authorization
        if "Authorization" not in headers:
            token = self.auth.get_token()
            headers["Authorization"] = f"Bearer {token}"

        url = self.settings.base_url.rstrip("/") + path
        return self.session.get(url, headers=headers, timeout=30, **kwargs)
