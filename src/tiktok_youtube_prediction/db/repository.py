from collections.abc import Mapping, Sequence

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from tiktok_youtube_prediction.db.models import PredictionRecord


class PredictionRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def is_database_available(self) -> bool:
        try:
            self.session.execute(select(1))
        except SQLAlchemyError:
            return False
        return True

    def create(
        self,
        *,
        model_version: str,
        predicted_views: float,
        latency_ms: float,
        features: Mapping[str, object],
    ) -> PredictionRecord:
        record = PredictionRecord(
            model_version=model_version,
            predicted_views=predicted_views,
            latency_ms=latency_ms,
            features=dict(features),
        )
        self.session.add(record)
        self.session.commit()
        self.session.refresh(record)
        return record

    def list_history(
        self,
        *,
        offset: int,
        limit: int,
        model_version: str | None,
    ) -> tuple[Sequence[PredictionRecord], int]:
        statement = select(PredictionRecord)
        count_statement = select(func.count()).select_from(PredictionRecord)
        if model_version is not None:
            statement = statement.where(PredictionRecord.model_version == model_version)
            count_statement = count_statement.where(
                PredictionRecord.model_version == model_version
            )
        records = self.session.scalars(
            statement.order_by(
                PredictionRecord.created_at.desc(),
                PredictionRecord.id.desc(),
            )
            .offset(offset)
            .limit(limit)
        ).all()
        total = self.session.scalar(count_statement) or 0
        return records, total

    def get_call_latencies(self) -> tuple[int, list[float]]:
        total_calls = self.session.scalar(
            select(func.count()).select_from(PredictionRecord)
        ) or 0
        latencies = list(
            self.session.scalars(select(PredictionRecord.latency_ms)).all()
        )
        return total_calls, latencies

    def update_latency(
        self,
        record: PredictionRecord,
        latency_ms: float,
    ) -> PredictionRecord:
        record.latency_ms = latency_ms
        self.session.commit()
        self.session.refresh(record)
        return record

    def delete_all(self) -> int:
        deleted_count = self.session.query(PredictionRecord).delete(
            synchronize_session=False
        )
        self.session.commit()
        return deleted_count
