from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from tiktok_youtube_prediction.api.dependencies import (
    get_history_service,
    get_prediction_repository,
    get_prediction_service,
    require_current_user,
)
from tiktok_youtube_prediction.api.schemas import (
    DeleteHistoryResponse,
    HealthResponse,
    HistoryPageResponse,
    HistoryRecordResponse,
    InfoResponse,
    PredictionRequest,
    PredictionResponse,
    StatsResponse,
    TokenRequest,
    TokenResponse,
)
from tiktok_youtube_prediction.core.config import Settings, get_settings
from tiktok_youtube_prediction.core.security import issue_access_token, verify_credentials
from tiktok_youtube_prediction.db.repository import PredictionRepository
from tiktok_youtube_prediction.services.history import PredictionHistoryService
from tiktok_youtube_prediction.services.prediction import PredictionService
from tiktok_youtube_prediction.services.predictor import (
    MODEL_VERSION,
)

router = APIRouter()


@router.get("/info", response_model=InfoResponse)
def info() -> InfoResponse:
    return InfoResponse(
        service="TikTok/YouTube View Prediction",
        description="Predicts accumulated TikTok video views from Shofo metadata and text.",
        dataset="Shofo TikTok General Small",
        target="play_count",
        model_version=MODEL_VERSION,
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"description": "Database or model artifact is unavailable"}},
)
def health(
    repository: Annotated[PredictionRepository, Depends(get_prediction_repository)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    database_available = repository.is_database_available()
    model_available = settings.model_path.is_file()
    is_ready = database_available and model_available
    response = HealthResponse(
        status="ready" if is_ready else "not_ready",
        database="available" if database_available else "unavailable",
        model="available" if model_available else "unavailable",
    )
    if not is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=response.model_dump(),
        )
    return response


@router.post(
    "/token",
    response_model=TokenResponse,
    responses={401: {"description": "Invalid username or password"}},
)
def create_token(
    body: TokenRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> TokenResponse:
    try:
        valid_credentials = verify_credentials(
            body.username, body.password.get_secret_value(), settings
        )
    except RuntimeError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Token service is not configured",
        ) from error
    if not valid_credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        token = issue_access_token(body.username, settings)
    except RuntimeError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Token service is not configured",
        ) from error
    return TokenResponse(access_token=token)


@router.post(
    "/forward",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    responses={503: {"description": "Model artifact is unavailable"}},
)
def forward(
    body: PredictionRequest,
    service: Annotated[PredictionService, Depends(get_prediction_service)],
) -> PredictionResponse:
    record = service.predict(body.tabular, body.text)
    return PredictionResponse(
        id=record.id,
        predicted_views=record.predicted_views,
        model_version=record.model_version,
        latency_ms=record.latency_ms,
    )


@router.get("/history", response_model=HistoryPageResponse)
def history(
    service: Annotated[PredictionHistoryService, Depends(get_history_service)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    model_version: str | None = None,
) -> HistoryPageResponse:
    records, total = service.list_history(
        offset=offset,
        limit=limit,
        model_version=model_version,
    )
    return HistoryPageResponse(
        items=[
            HistoryRecordResponse(
                id=record.id,
                created_at=record.created_at,
                model_version=record.model_version,
                predicted_views=record.predicted_views,
                latency_ms=record.latency_ms,
            )
            for record in records
        ],
        total=total,
        offset=offset,
        limit=limit,
    )


@router.get("/stats", response_model=StatsResponse)
def stats(
    service: Annotated[PredictionHistoryService, Depends(get_history_service)],
) -> StatsResponse:
    total_calls, latency_p50_ms, latency_p95_ms = service.get_stats()
    return StatsResponse(
        total_calls=total_calls,
        latency_p50_ms=latency_p50_ms,
        latency_p95_ms=latency_p95_ms,
    )


@router.delete(
    "/history",
    response_model=DeleteHistoryResponse,
    dependencies=[Depends(require_current_user)],
    responses={401: {"description": "Bearer token is missing, invalid, or expired"}},
)
def delete_history(
    service: Annotated[PredictionHistoryService, Depends(get_history_service)],
) -> DeleteHistoryResponse:
    deleted_count = service.delete_all()
    return DeleteHistoryResponse(deleted_count=deleted_count)
