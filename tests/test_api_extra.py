from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_api import prediction_payload

from tiktok_youtube_prediction.core.config import get_settings


def test_empty_stats(client: TestClient) -> None:
    response = client.get('/stats')
    assert response.status_code == 200
    assert response.json() == {
        'total_calls': 0,
        'latency_p50_ms': None,
        'latency_p95_ms': None,
    }


def test_history_pagination(client: TestClient) -> None:
    ids = []
    for _ in range(3):
        response = client.post('/forward', json=prediction_payload())
        assert response.status_code == 200
        ids.append(response.json()['id'])
    response = client.get('/history?offset=1&limit=1')
    assert response.status_code == 200
    data = response.json()
    assert data['total'] == 3
    assert data['offset'] == 1
    assert data['limit'] == 1
    assert [item['id'] for item in data['items']] == [ids[1]]


@pytest.mark.parametrize('query', ['limit=0', 'limit=101', 'offset=-1'])
def test_history_invalid_pagination(client: TestClient, query: str) -> None:
    assert client.get('/history?' + query).status_code == 422


def test_history_filter(client: TestClient) -> None:
    response = client.post('/forward', json=prediction_payload())
    assert response.status_code == 200
    version = response.json()['model_version']
    matching = client.get('/history', params={'model_version': version})
    assert matching.status_code == 200
    assert matching.json()['total'] == 1
    assert matching.json()['items'][0]['id'] == response.json()['id']
    missing = client.get('/history', params={'model_version': 'unknown'})
    assert missing.status_code == 200
    assert missing.json()['total'] == 0
    assert missing.json()['items'] == []


def test_health_missing_model(client: TestClient, tmp_path: Path) -> None:
    get_settings().model_path = tmp_path / 'missing.joblib'
    response = client.get('/health')
    assert response.status_code == 503
    assert response.json()['detail'] == {
        'status': 'not_ready',
        'database': 'available',
        'model': 'unavailable',
    }


def test_invalid_token(client: TestClient) -> None:
    response = client.delete('/history', headers={'Authorization': 'Bearer invalid'})
    assert response.status_code == 401
    assert response.headers['www-authenticate'] == 'Bearer'
