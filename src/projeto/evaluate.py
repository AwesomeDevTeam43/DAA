"""Evaluation helpers; this migration retains v4's stratified 80/20 holdout."""

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, mean_absolute_error

from projeto.data import CLASSES


def scores(actual, predicted) -> dict:
    return {
        "macro_f1": float(f1_score(actual, predicted, labels=CLASSES, average="macro", zero_division=0)),
        "mae_bands": float(mean_absolute_error(actual, predicted)),
    }


def save_evaluation(model, X_train, X_val, y_train, y_val, run_dir) -> dict:
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    metrics = {"train": scores(y_train, train_pred), "validation": scores(y_val, val_pred)}
    report = classification_report(y_val, val_pred, labels=CLASSES, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(run_dir / "classification_report.csv")
    pd.DataFrame(confusion_matrix(y_val, val_pred, labels=CLASSES), index=CLASSES, columns=CLASSES).to_csv(run_dir / "confusion_matrix.csv", index_label="actual")
    predictions = pd.DataFrame({"source_row": X_val.index, "PID": X_val["PID"].to_numpy(),
                                "actual": y_val.to_numpy(), "predicted": val_pred})
    probabilities = model.predict_proba(X_val)
    for i, label in enumerate(model.classes_):
        predictions[f"probability_{label}"] = probabilities[:, i]
    predictions.to_csv(run_dir / "validation_predictions.csv", index=False)
    return metrics
