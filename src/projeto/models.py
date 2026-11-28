"""Model settings extracted from etapa1.ipynb v4."""

from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from projeto.features import build_preprocessor

PARAM_GRID = {
    "classifier__max_depth": [7, 9, 11],
    "classifier__min_samples_leaf": [1, 5, 10, 20],
}


def build_model(seed: int = 42) -> Pipeline:
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", DecisionTreeClassifier(max_depth=7, random_state=seed)),
    ])
