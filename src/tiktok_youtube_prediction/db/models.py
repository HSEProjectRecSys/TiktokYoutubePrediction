from datetime import datetime

from sqlalchemy import JSON, DateTime, Float, Index, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from tiktok_youtube_prediction.db.base import Base


class PredictionRecord(Base):
    __tablename__ = "prediction_history"
    __table_args__ = (
        Index("ix_prediction_history_created_at", "created_at"),
        Index("ix_prediction_history_model_version", "model_version"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    model_version: Mapped[str] = mapped_column(String(100), nullable=False)
    predicted_views: Mapped[float] = mapped_column(Float, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    features: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False)
