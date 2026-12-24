from collections.abc import Mapping
from typing import Self

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer


class LightGBMArtifact:
    def __init__(
        self,
        model: LGBMRegressor,
        tabular_columns: list[str],
        categorical_categories: dict[str, list[object]],
        text_fields: list[str],
        text_vectorizers: dict[str, TfidfVectorizer],
    ) -> None:
        self.model = model
        self.tabular_columns = tabular_columns
        self.categorical_categories = categorical_categories
        self.text_fields = text_fields
        self.text_vectorizers = text_vectorizers

    @classmethod
    def fit(
        cls,
        features: pd.DataFrame,
        target: pd.Series,
        tabular_columns: list[str],
        text_fields: list[str],
    ) -> Self:
        tabular_features = features.loc[:, tabular_columns]
        categorical_columns = tabular_features.select_dtypes(exclude="number").columns.tolist()
        categorical_categories = {
            column: pd.Categorical(tabular_features[column]).categories.tolist()
            for column in categorical_columns
        }
        text_vectorizers: dict[str, TfidfVectorizer] = {}
        for field in text_fields:
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=3,
                max_features=30_000,
                sublinear_tf=True,
            )
            vectorizer.fit(features[field].fillna("").astype(str))
            text_vectorizers[field] = vectorizer

        model = LGBMRegressor(
            objective="regression",
            n_estimators=1000,
            learning_rate=0.05,
            random_state=42,
            verbosity=-1,
            num_leaves=15,
            min_child_samples=20,
            colsample_bytree=0.75,
        )
        artifact = cls(
            model=model,
            tabular_columns=tabular_columns,
            categorical_categories=categorical_categories,
            text_fields=text_fields,
            text_vectorizers=text_vectorizers,
        )
        matrix = artifact._feature_matrix(features)
        categorical_indices = [
            tabular_columns.index(column) for column in categorical_columns
        ]
        model.fit(matrix, target, categorical_feature=categorical_indices)
        return artifact

    def predict_frame(self, features: pd.DataFrame) -> np.ndarray:
        return np.asarray(
            self.model.predict(self._feature_matrix(features)),
            dtype=np.float64,
        )

    def predict(
        self,
        tabular: Mapping[str, object],
        text: Mapping[str, object],
    ) -> float:
        row = dict(tabular) | dict(text)
        prediction = self.predict_frame(pd.DataFrame([row]))
        if len(prediction) != 1:
            raise ValueError("The LightGBM model must return exactly one prediction")
        return max(0.0, float(prediction[0]))

    def _feature_matrix(self, features: pd.DataFrame) -> csr_matrix:
        table = features.loc[:, self.tabular_columns].copy()
        for column, categories in self.categorical_categories.items():
            table[column] = pd.Categorical(
                table[column],
                categories=categories,
            ).codes
        tabular_matrix = csr_matrix(table.to_numpy(dtype=np.float32))
        text_blocks = [
            self.text_vectorizers[field].transform(
                features[field].fillna("").astype(str)
            )
            for field in self.text_fields
        ]
        return hstack(
            [tabular_matrix, *text_blocks],
            format="csr",
            dtype=np.float32,
        )
