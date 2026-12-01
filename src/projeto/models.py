"""Model settings extracted from etapa1.ipynb v4."""

from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from projeto.features import build_preprocessor

PARAM_GRID = {
    "classifier__max_depth": [7, 9, 11],
    "classifier__min_samples_leaf": [1, 5, 10, 20],
}


def build_xgboost(seed: int = 42) -> Pipeline:
    preprocessor = build_preprocessor()
    preprocessor.set_params(columns__sparse_threshold=0.0)

    classifier = XGBClassifier(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.1,
        tree_method="hist",
        random_state=seed,
        n_jobs=2,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

def build_model(seed: int = 42) -> Pipeline:
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", DecisionTreeClassifier(max_depth=7, random_state=seed)),
    ])
