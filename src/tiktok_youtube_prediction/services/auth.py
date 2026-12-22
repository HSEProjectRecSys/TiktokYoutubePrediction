from tiktok_youtube_prediction.core.config import Settings
from tiktok_youtube_prediction.core.security import (
    decode_access_token,
    issue_access_token,
    verify_credentials,
)


class AuthService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def authenticate(self, username: str, password: str) -> str | None:
        if not verify_credentials(username, password, self.settings):
            return None
        return issue_access_token(username, self.settings)

    def get_username(self, token: str) -> str | None:
        return decode_access_token(token, self.settings)
