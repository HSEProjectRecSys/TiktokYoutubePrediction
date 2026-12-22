from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from tiktok_youtube_prediction.api.dependencies import get_predictor
from tiktok_youtube_prediction.api.schemas import TabularFeatures, TextFeatures
from tiktok_youtube_prediction.core.config import get_settings
from tiktok_youtube_prediction.db.base import Base
from tiktok_youtube_prediction.db.session import get_db, get_engine
from tiktok_youtube_prediction.main import app


class FixedPredictor:
    def predict(self, tabular: TabularFeatures, text: TextFeatures) -> float:
        return 12_345.0


@pytest.fixture
def client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[TestClient, None, None]:
    monkeypatch.setenv("JWT_SECRET", "test-secret-with-more-than-thirty-two-bytes")
    monkeypatch.setenv("API_USERNAME", "tester")
    monkeypatch.setenv("API_PASSWORD", "test-password")
    get_settings.cache_clear()
    get_engine.cache_clear()

    engine = create_engine(
        f"sqlite:///{tmp_path / 'test.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    test_session = sessionmaker(bind=engine, expire_on_commit=False)

    def override_get_db() -> Generator[Session, None, None]:
        with test_session() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_predictor] = lambda: FixedPredictor()

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    engine.dispose()
    get_engine.cache_clear()
    get_settings.cache_clear()
