import time
import requests
from urllib.parse import urlsplit, urlunsplit
from .settings import Settings

def strip_query(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))

class OAuthClientCredentials:
    def __init__(self, settings: Settings):
        self.s = settings
        self._token: str | None = None
        self._expires_at: float = 0.0

    def get_token(self) -> str:
        if self._token and time.time() < self._expires_at - 60:
            return self._token

        token_url = strip_query(self.s.oauth_token_url)

        response = requests.post(
            token_url,
            params={"grant_type": "client_credentials"},
            auth=(self.s.oauth_client_id, self.s.oauth_client_secret),
            headers={"Cache-Control": "no-cache"},
            data=b"",
            timeout=30,
        )

        if response.status_code != 200:
            raise RuntimeError(
                f"Token request failed ({response.status_code})\n"
                f"URL: {response.url}\n"
                f"Response: {response.text}"
            )

        payload = response.json()
        self._token = payload["access_token"]
        expires_in = int(payload.get("expires_in", 7 * 24 * 3600))  # 7 days fallback
        self._expires_at = time.time() + expires_in
        return self._token
