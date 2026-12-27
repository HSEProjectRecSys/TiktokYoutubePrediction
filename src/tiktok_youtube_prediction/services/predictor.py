from functools import lru_cache
from pathlib import Path
from typing import Protocol

import joblib

from tiktok_youtube_prediction.api.schemas import TabularFeatures, TextFeatures
from tiktok_youtube_prediction.services.lightgbm_model import LightGBMArtifact

MODEL_VERSION = "lightgbm-tfidf-v1"


class Predictor(Protocol):
    def predict(self, tabular: TabularFeatures, text: TextFeatures) -> float: ...


class LightGBMPredictor:
    def __init__(self, artifact: LightGBMArtifact) -> None:
        self.artifact = artifact

    def predict(self, tabular: TabularFeatures, text: TextFeatures) -> float:
        return self.artifact.predict(tabular.model_dump(), text.model_dump())


@lru_cache(maxsize=4)
def load_predictor(model_path: str) -> LightGBMPredictor:
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact does not exist: {path}")
    artifact = joblib.load(path)
    if not isinstance(artifact, LightGBMArtifact):
        raise ValueError(f"Unsupported model artifact type: {type(artifact).__name__}")
    return LightGBMPredictor(artifact)
