"""Raw survey inputs and checks shared by notebooks and commands."""

from pathlib import Path
import hashlib

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"
TARGET = "AGE_RANGE"
CLASSES = list(range(16))


def load_data(data_dir: Path = DEFAULT_DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(data_dir / "dataset_train.csv", low_memory=False)
    test = pd.read_csv(data_dir / "dataset_test_X.csv", low_memory=False)
    if TARGET not in train or TARGET in test:
        raise ValueError("Expected AGE_RANGE only in labelled training data.")
    if train[TARGET].isna().any() or not train[TARGET].isin(CLASSES).all():
        raise ValueError("Training labels must be integer class codes 0 through 15.")
    expected = train.drop(columns=TARGET).columns
    if set(expected) != set(test.columns):
        raise ValueError("Training and test feature columns differ.")
    return train, test.loc[:, expected]


def data_fingerprint(data_dir: Path) -> str:
    """Identify the exact raw files and their row order for reproducibility."""
    digest = hashlib.sha256()
    for name in ("dataset_train.csv", "dataset_test_X.csv", "example_submission_10.csv"):
        digest.update(name.encode())
        with (data_dir / name).open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()
