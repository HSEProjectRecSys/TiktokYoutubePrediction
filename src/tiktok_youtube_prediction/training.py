import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from tiktok_youtube_prediction.services.lightgbm_model import LightGBMArtifact
from tiktok_youtube_prediction.services.predictor import MODEL_VERSION


def train(data_dir: Path, artifact_path: Path) -> None:
    tabular = pd.read_parquet(data_dir / "shofo_tabular.parquet")
    text = pd.read_parquet(data_dir / "shofo_text.parquet")
    target = tabular.pop("play_count")
    features = tabular.join(text, validate="one_to_one")
    tabular_columns = tabular.columns.tolist()
    text_fields = text.columns.tolist()

    train_features, test_features, train_target, test_target = train_test_split(
        features, target, random_state=42
    )
    evaluation_model = LightGBMArtifact.fit(
        train_features,
        train_target,
        tabular_columns,
        text_fields,
    )
    predictions = evaluation_model.predict_frame(test_features)
    print(f"{MODEL_VERSION} validation metrics")
    print(f"RMSE: {mean_squared_error(test_target, predictions) ** 0.5:.2f}")
    print(f"MAE: {mean_absolute_error(test_target, predictions):.2f}")
    print(f"R2: {r2_score(test_target, predictions):.4f}")

    production_model = LightGBMArtifact.fit(
        features,
        target,
        tabular_columns,
        text_fields,
    )
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(production_model, artifact_path)
    print(f"Saved model artifact to {artifact_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and save the Shofo LightGBM+TF-IDF model."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing shofo_tabular.parquet and shofo_text.parquet.",
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        default=Path("artifacts/lightgbm_tfidf.joblib"),
        help="Output path for the trained model artifact.",
    )
    arguments = parser.parse_args()
    train(arguments.data_dir, arguments.artifact)


if __name__ == "__main__":
    main()
