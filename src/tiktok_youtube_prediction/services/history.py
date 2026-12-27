from collections.abc import Sequence
from math import ceil

from tiktok_youtube_prediction.db.models import PredictionRecord
from tiktok_youtube_prediction.db.repository import PredictionRepository


class PredictionHistoryService:
    def __init__(self, repository: PredictionRepository) -> None:
        self.repository = repository

    def list_history(
        self,
        *,
        offset: int,
        limit: int,
        model_version: str | None,
    ) -> tuple[Sequence[PredictionRecord], int]:
        return self.repository.list_history(
            offset=offset,
            limit=limit,
            model_version=model_version,
        )

    def get_stats(self) -> tuple[int, float | None, float | None]:
        total_calls, latencies = self.repository.get_call_latencies()
        latencies.sort()
        return (
            total_calls,
            self._nearest_rank(latencies, 0.50),
            self._nearest_rank(latencies, 0.95),
        )

    def delete_all(self) -> int:
        return self.repository.delete_all()

    @staticmethod
    def _nearest_rank(values: list[float], percentile: float) -> float | None:
        if not values:
            return None
        return values[ceil(percentile * len(values)) - 1]
