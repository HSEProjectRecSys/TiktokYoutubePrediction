import pandas as pd

from tiktok_youtube_prediction.services.lightgbm_model import LightGBMArtifact


def test_lightgbm_artifact_predicts_with_unseen_category() -> None:
    features = pd.DataFrame(
        {
            "duration_ms": [1000, 2000, 3000, 4000, 5000, 6000],
            "region": ["US", "US", "CA", "CA", "US", "CA"],
            "description_text": [
                "video example",
                "video sample",
                "example clip",
                "sample clip",
                "video example",
                "example clip",
            ],
        }
    )
    target = pd.Series([100, 200, 300, 400, 500, 600])

    artifact = LightGBMArtifact.fit(
        features,
        target,
        tabular_columns=["duration_ms", "region"],
        text_fields=["description_text"],
    )

    prediction = artifact.predict(
        {"duration_ms": 2500, "region": "unseen-region"},
        {"description_text": "new video example"},
    )

    assert prediction >= 0
