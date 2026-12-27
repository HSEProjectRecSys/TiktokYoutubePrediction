from datetime import UTC, datetime, timedelta

import jwt
import pytest
from fastapi.testclient import TestClient

from tiktok_youtube_prediction.core.config import get_settings


def prediction_payload() -> dict[str, object]:
    return {
        "tabular": {
            "duration_ms": 8434.0,
            "fps": 30.0,
            "is_ad": False,
            "is_ai_generated": False,
            "has_description": True,
            "has_hashtags": True,
            "has_sticker_text": True,
            "width": 1080.0,
            "height": 1920.0,
            "desc_language": "en",
            "sticker_language": "en",
            "region": "US",
            "author_region": "US",
            "original_audio_language": "en",
            "hour_utc": 5,
            "day_of_week": 2,
            "description_length": 50,
            "hashtag_count": 3,
            "sticker_text_length": 20,
            "transcript_length": 30,
        },
        "text": {
            "description_text": "A test video #example",
            "sticker_text": "Test",
            "transcript": "Example transcript",
        },
    }


def test_info(client: TestClient) -> None:
    response = client.get("/info")

    assert response.status_code == 200
    assert response.json()["target"] == "play_count"
    assert response.json()["model_version"] == "lightgbm-tfidf-v1"


def test_forward_validation_returns_422(client: TestClient) -> None:
    response = client.post("/forward", json={"tabular": {}})

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("duration_ms", "not-a-number"),
        ("hour_utc", 24),
        ("hashtag_count", -1),
        ("unexpected_feature", 1),
    ],
)
def test_forward_rejects_invalid_feature_types_and_ranges(
    client: TestClient,
    field: str,
    value: object,
) -> None:
    payload = prediction_payload()
    tabular = payload["tabular"]
    assert isinstance(tabular, dict)
    tabular[field] = value

    response = client.post("/forward", json=payload)

    assert response.status_code == 422


def test_openapi_documents_bearer_protection(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()

    assert schema["components"]["securitySchemes"]["HTTPBearer"]["scheme"] == "bearer"
    assert schema["paths"]["/history"]["delete"]["security"]


def test_forward_persists_prediction_and_reports_stats(client: TestClient) -> None:
    response = client.post("/forward", json=prediction_payload())

    assert response.status_code == 200
    assert response.json()["predicted_views"] == 12_345.0
    assert response.json()["latency_ms"] > 0
    assert client.get("/history?offset=0&limit=1").json()["total"] == 1
    stats = client.get("/stats").json()
    assert stats["total_calls"] == 1
    assert stats["latency_p50_ms"] is not None
    assert stats["latency_p95_ms"] is not None


def test_delete_history_requires_jwt_and_succeeds_with_token(client: TestClient) -> None:
    client.post("/forward", json=prediction_payload())
    assert client.delete("/history").status_code == 401

    token_response = client.post(
        "/token",
        json={"username": "tester", "password": "test-password"},
    )
    assert token_response.status_code == 200
    token = token_response.json()["access_token"]

    response = client.delete("/history", headers={"Authorization": f"Bearer {token}"})

    assert response.status_code == 200
    assert response.json()["deleted_count"] == 1


def test_token_rejects_invalid_credentials(client: TestClient) -> None:
    response = client.post(
        "/token",
        json={"username": "tester", "password": "wrong-password"},
    )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_delete_history_rejects_expired_jwt(client: TestClient) -> None:
    settings = get_settings()
    assert settings.jwt_secret is not None
    expired_token = jwt.encode(
        {
            "sub": "tester",
            "exp": datetime.now(UTC) - timedelta(seconds=1),
        },
        settings.jwt_secret.get_secret_value(),
        algorithm="HS256",
    )

    response = client.delete(
        "/history",
        headers={"Authorization": f"Bearer {expired_token}"},
    )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
