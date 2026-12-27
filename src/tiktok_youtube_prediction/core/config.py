from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./prediction.db"
    jwt_secret: SecretStr | None = None
    jwt_expiration_minutes: int = 60
    api_username: str | None = None
    api_password: SecretStr | None = None
    model_path: Path = Path("artifacts/lightgbm_tfidf.joblib")


@lru_cache
def get_settings() -> Settings:
    return Settings()
