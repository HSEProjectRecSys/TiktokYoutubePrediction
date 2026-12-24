from time import perf_counter

from tiktok_youtube_prediction.api.schemas import TabularFeatures, TextFeatures
from tiktok_youtube_prediction.db.models import PredictionRecord
from tiktok_youtube_prediction.db.repository import PredictionRepository
from tiktok_youtube_prediction.services.predictor import MODEL_VERSION, Predictor


class PredictionService:
    def __init__(
        self,
        repository: PredictionRepository,
        predictor: Predictor,
    ) -> None:
        self.repository = repository
        self.predictor = predictor

    def predict(
        self,
        tabular: TabularFeatures,
        text: TextFeatures,
    ) -> PredictionRecord:
        started_at = perf_counter()
        predicted_views = self.predictor.predict(tabular, text)
        features = {
            "tabular": tabular.model_dump(mode="json"),
            "text": text.model_dump(mode="json"),
        }
        record = self.repository.create(
            model_version=MODEL_VERSION,
            predicted_views=predicted_views,
            latency_ms=0.0,
            features=features,
        )
        latency_ms = (perf_counter() - started_at) * 1000
        return self.repository.update_latency(record, latency_ms)
