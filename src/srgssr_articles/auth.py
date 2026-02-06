import time
import requests
from .settings import Settings

class OAuthClientCredentials:
    def __init__(self, settings: Settings):
        self.s = settings
        self._token: str | None = None
        self._exp: float = 0.0

    def get_token(self) -> str:
        if self._token and time.time() < self._exp - 30:
            return self._token

        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        data = {"grant_type": "client_credentials"}

        # Try Apigee-style: client_id/client_secret in body
        r = requests.post(
            self.s.oauth_token_url.split("?")[0],  # strip query if present
            headers=headers,
            data={
                **data,
                "client_id": self.s.oauth_client_id,
                "client_secret": self.s.oauth_client_secret,
            },
            timeout=30,
        )

        # If that fails, try HTTP Basic auth (your previous approach)
        if r.status_code == 401 or r.status_code == 400:
            r = requests.post(
                self.s.oauth_token_url.split("?")[0],
                headers=headers,
                data=data,
                auth=(self.s.oauth_client_id, self.s.oauth_client_secret),
                timeout=30,
            )

        if r.status_code != 200:
            raise RuntimeError(
                f"Token request failed: {r.status_code}\n"
                f"URL: {r.url}\n"
                f"Response: {r.text}"
            )

        payload = r.json()
        self._token = payload["access_token"]
        self._exp = time.time() + int(payload.get("expires_in", 3600))
        return self._token
