from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class InfoResponse(BaseModel):
    service: str
    description: str
    dataset: str
    target: str
    model_version: str


class HealthResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    database: Literal["available", "unavailable"]
    model: Literal["available", "unavailable"]


class TabularFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    duration_ms: float | None
    fps: float | None
    is_ad: bool
    is_ai_generated: bool
    has_description: bool
    has_hashtags: bool
    has_sticker_text: bool
    width: float | None
    height: float | None
    desc_language: str | None
    sticker_language: str | None
    region: str | None
    author_region: str | None
    original_audio_language: str | None
    hour_utc: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    description_length: int = Field(ge=0)
    hashtag_count: int = Field(ge=0)
    sticker_text_length: int = Field(ge=0)
    transcript_length: int = Field(ge=0)


class TextFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description_text: str = ""
    sticker_text: str = ""
    transcript: str = ""


class PredictionRequest(BaseModel):
    tabular: TabularFeatures
    text: TextFeatures = Field(default_factory=TextFeatures)


class PredictionResponse(BaseModel):
    id: int
    predicted_views: float = Field(ge=0)
    model_version: str
    latency_ms: float = Field(ge=0)


class HistoryRecordResponse(BaseModel):
    id: int
    created_at: datetime
    model_version: str
    predicted_views: float
    latency_ms: float


class HistoryPageResponse(BaseModel):
    items: list[HistoryRecordResponse]
    total: int
    offset: int
    limit: int


class StatsResponse(BaseModel):
    total_calls: int
    latency_p50_ms: float | None
    latency_p95_ms: float | None


class DeleteHistoryResponse(BaseModel):
    deleted_count: int


class TokenRequest(BaseModel):
    username: str
    password: SecretStr


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
