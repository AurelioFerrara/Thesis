from pydantic import BaseModel
from dotenv import load_dotenv
import os

load_dotenv()

class Settings(BaseModel):
    base_url: str = os.environ["SRGSSR_BASE_URL"]
    oauth_token_url: str = os.environ["SRGSSR_OAUTH_TOKEN_URL"]
    oauth_client_id: str = os.environ["SRGSSR_OAUTH_CLIENT_ID"]
    oauth_client_secret: str = os.environ["SRGSSR_OAUTH_CLIENT_SECRET"]