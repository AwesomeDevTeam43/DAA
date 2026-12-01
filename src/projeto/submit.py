"""Refit a selected configuration and validate its competition CSV."""

import json
from pathlib import Path
import pickle

import pandas as pd
from sklearn.base import clone

from projeto.data import CLASSES, TARGET, data_fingerprint, load_data
from projeto.features import RECIPE
from projeto.grouped import GROUPED_RECIPE


def validate_submission(submission: pd.DataFrame, sample: pd.DataFrame) -> None:
    if submission.columns.tolist() != ["RowId", TARGET]:
        raise ValueError("Submission must contain exactly RowId and AGE_RANGE, in that order.")
    if len(submission) != len(sample) or not submission["RowId"].equals(sample["RowId"]):
        raise ValueError("Submission IDs and order must match the sample.")
    if submission[TARGET].isna().any() or not submission[TARGET].isin(CLASSES).all():
        raise ValueError("Predictions must be nonmissing class codes 0 through 15.")


def create_submission(data_dir: Path, run_dir: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if config["recipe"] not in (RECIPE, GROUPED_RECIPE) or config["data_fingerprint"] != data_fingerprint(data_dir):
        raise ValueError("Run recipe or raw data differ from the selected experiment.")

    train, test = load_data(data_dir)
    # tiro o escalão etário das entradas para o modelo não receber a resposta durante o treino
    X = train.drop(columns=TARGET)
    y = train[TARGET]

    if X.columns.tolist() != config["feature_columns"]:
        raise ValueError("Feature order differs from the saved experiment.")

    # abro apenas modelos guardados em execuções locais de confiança
    with (run_dir / "model.pkl").open("rb") as file:
        model = clone(pickle.load(file))
    model.fit(X, y)
    predictions = model.predict(test).astype(int)

    # copio os rowid do exemplo para manter a ordem pedida pelo kaggle
    sample = pd.read_csv(data_dir / "example_submission_10.csv")
    if sample.columns.tolist() != ["RowId", TARGET] or len(sample) != len(test):
        raise ValueError("Sample submission schema or row count is inconsistent with test data.")

    submission = sample.copy()
    submission[TARGET] = predictions
    validate_submission(submission, sample)
    output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output, index=False, mode="x")
