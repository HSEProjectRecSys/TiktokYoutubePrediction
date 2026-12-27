from datetime import UTC, datetime, timedelta
from secrets import compare_digest

import jwt

from tiktok_youtube_prediction.core.config import Settings


def issue_access_token(username: str, settings: Settings) -> str:
    if settings.jwt_secret is None:
        raise RuntimeError("JWT_SECRET is not configured")
    expires_at = datetime.now(UTC) + timedelta(minutes=settings.jwt_expiration_minutes)
    return jwt.encode(
        {"sub": username, "exp": expires_at},
        settings.jwt_secret.get_secret_value(),
        algorithm="HS256",
    )


def verify_credentials(username: str, password: str, settings: Settings) -> bool:
    if (
        settings.api_username is None
        or settings.api_password is None
        or settings.jwt_secret is None
    ):
        raise RuntimeError("API_USERNAME, API_PASSWORD, and JWT_SECRET must be configured")
    return compare_digest(username, settings.api_username) and compare_digest(
        password, settings.api_password.get_secret_value()
    )


def decode_access_token(token: str, settings: Settings) -> str | None:
    if settings.jwt_secret is None:
        raise RuntimeError("JWT_SECRET is not configured")
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=["HS256"],
        )
    except jwt.InvalidTokenError:
        return None
    username = payload.get("sub")
    return username if isinstance(username, str) else None
