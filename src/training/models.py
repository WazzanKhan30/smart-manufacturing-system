"""Model factories for the failure-classification comparison."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.loader import CATEGORICAL_COLUMNS, SENSOR_COLUMNS

RANDOM_STATE = 42
N_JOBS = 2  # keep the 8 GB laptop responsive


def make_preprocessor(scale: bool) -> ColumnTransformer:
    """Scale (optional) the sensors and one-hot encode Type."""
    numeric = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [
            ("num", numeric, SENSOR_COLUMNS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             CATEGORICAL_COLUMNS),
        ]
    )


class ModelBundle:
    """Preprocessor + estimator with a tiny, explicit interface."""

    def __init__(self, name: str, preprocessor, estimator):
        self.name = name
        self.preprocessor = preprocessor
        self.estimator = estimator

    def fit(self, X, y) -> "ModelBundle":
        Xt = self.preprocessor.fit_transform(X)
        self.estimator.fit(Xt, y)
        return self

    def predict_proba_pos(self, X):
        """Probability-like score for the failure class (label 1)."""
        Xt = self.preprocessor.transform(X)
        return self.estimator.predict_proba(Xt)[:, 1]


def make_logreg() -> ModelBundle:
    est = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
    )
    return ModelBundle("logistic_regression", make_preprocessor(scale=True), est)


def make_random_forest() -> ModelBundle:
    est = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        n_jobs=N_JOBS,
        random_state=RANDOM_STATE,
    )
    return ModelBundle("random_forest", make_preprocessor(scale=False), est)


def make_lightgbm() -> ModelBundle:
    from lightgbm import LGBMClassifier

    est = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        n_jobs=N_JOBS,
        random_state=RANDOM_STATE,
        verbose=-1,
    )
    return ModelBundle("lightgbm", make_preprocessor(scale=False), est)


def make_catboost() -> ModelBundle:
    from catboost import CatBoostClassifier

    est = CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.05,
        auto_class_weights="Balanced",
        thread_count=N_JOBS,
        random_seed=RANDOM_STATE,
        verbose=0,
        allow_writing_files=False,
    )
    return ModelBundle("catboost", make_preprocessor(scale=False), est)


MODEL_FACTORIES = {
    "logistic_regression": make_logreg,
    "random_forest": make_random_forest,
    "lightgbm": make_lightgbm,
    "catboost": make_catboost,
}