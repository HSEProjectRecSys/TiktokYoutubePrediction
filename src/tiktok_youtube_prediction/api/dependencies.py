from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from tiktok_youtube_prediction.core.config import Settings, get_settings
from tiktok_youtube_prediction.db.repository import PredictionRepository
from tiktok_youtube_prediction.db.session import get_db
from tiktok_youtube_prediction.services.auth import AuthService
from tiktok_youtube_prediction.services.history import PredictionHistoryService
from tiktok_youtube_prediction.services.prediction import PredictionService
from tiktok_youtube_prediction.services.predictor import Predictor, load_predictor

bearer_scheme = HTTPBearer(auto_error=False)
DatabaseSession = Annotated[Session, Depends(get_db)]


def get_prediction_repository(
    session: DatabaseSession,
) -> PredictionRepository:
    return PredictionRepository(session)


def get_history_service(
    repository: Annotated[PredictionRepository, Depends(get_prediction_repository)],
) -> PredictionHistoryService:
    return PredictionHistoryService(repository)


def get_auth_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> AuthService:
    return AuthService(settings)


def get_predictor(settings: Annotated[Settings, Depends(get_settings)]) -> Predictor:
    try:
        return load_predictor(str(settings.model_path))
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifact is not available",
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifact is invalid",
        ) from error


def get_prediction_service(
    repository: Annotated[PredictionRepository, Depends(get_prediction_repository)],
    predictor: Annotated[Predictor, Depends(get_predictor)],
) -> PredictionService:
    return PredictionService(repository, predictor)


def require_current_user(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(bearer_scheme)
    ],
    auth_service: Annotated[AuthService, Depends(get_auth_service)],
) -> str:
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Bearer token required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        username = auth_service.get_username(credentials.credentials)
    except RuntimeError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="JWT authentication is not configured",
        ) from error
    if username is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return username
