"""The notebook v4 recipe; learned preprocessing is fitted inside the pipeline."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

DROP_COLUMNS = ["PID", "HHID", "PROXY", "COUNTRY", "IN13", "AC1A", "REFYEAR", "REFMONTH"]
RECIPE = "decision_tree_v4"


def duration_minutes(values: pd.Series) -> pd.Series:
    """Preserve v4 HHMM conversion, coercing nonnumeric answers to NaN."""
    numeric = pd.to_numeric(values, errors="coerce")
    return (numeric // 100) * 60 + numeric % 100


def prepare_features(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.drop(columns=DROP_COLUMNS).copy()
    for column in ("BM1", "BM2"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    zero_activity = frame["PE6"].eq("0.0") & frame["PE7"].eq("Não aplicável")
    for column in ("PE7", "PE9"):
        frame[column] = duration_minutes(frame[column])
    frame.loc[zero_activity, "PE7"] = 0
    return frame


def build_preprocessor() -> Pipeline:
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Em falta")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    columns = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", add_indicator=True),
         make_column_selector(dtype_include=np.number)),
        ("categorical", categorical,
         make_column_selector(dtype_include=["object", "category", "string"])),
    ])
    return Pipeline([
        ("features", FunctionTransformer(prepare_features)),
        ("columns", columns),
    ])
