"""Run repeatable training without executing notebook cells."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import platform

import pandas as pd
import sklearn
from sklearn.model_selection import GridSearchCV, train_test_split
from xgboost import __version__ as xgboost_version

from projeto.data import DEFAULT_DATA_DIR, PROJECT_ROOT, TARGET, data_fingerprint, load_data
from projeto.evaluate import save_evaluation
from projeto.features import RECIPE
from projeto.grouped import GROUPED_RECIPE, GroupedXGBoostClassifier
from projeto.models import PARAM_GRID, build_model


def train_model(data_dir: Path, run_dir: Path, *, tune: bool = False, grouped: bool = False,
                seed: int = 42, jobs: int = 2) -> dict:
    if tune and grouped:
        raise ValueError("The tuning grid applies to the decision tree.")
    train, _ = load_data(data_dir)
    X, y = train.drop(columns=TARGET), train[TARGET]
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    # Refuse an existing path so previous results are never silently replaced.
    run_dir.mkdir(parents=True, exist_ok=False)
    model = GroupedXGBoostClassifier(random_state=seed) if grouped else build_model(seed)
    if tune:
        search = GridSearchCV(model, PARAM_GRID, scoring="f1_macro", cv=5, n_jobs=jobs, error_score="raise")
        search.fit(X_train, y_train)
        model = search.best_estimator_
        pd.DataFrame(search.cv_results_).to_csv(run_dir / "search_results.csv", index=False)
    else:
        model.fit(X_train, y_train)
    metrics = save_evaluation(model, X_train, X_val, y_train, y_val, run_dir)
    config = {
        "recipe": GROUPED_RECIPE if grouped else RECIPE, "seed": seed, "validation_size": 0.2,
        "tuned": tune, "inner_cv": 5 if tune else None,
        "data_fingerprint": data_fingerprint(data_dir),
        "feature_columns": X.columns.tolist(),
        "classifier_parameters": model.get_params() if grouped else model.named_steps["classifier"].get_params(),
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "sklearn": sklearn.__version__},
    }
    if grouped:
        config["versions"]["xgboost"] = xgboost_version
    if tune:
        config["best_parameters"] = search.best_params_
        config["inner_cv_macro_f1"] = float(search.best_score_)
    for name, value in (("config", config), ("metrics", metrics)):
        (run_dir / f"{name}.json").write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    split = pd.DataFrame({"source_row": X.index, "partition": "train"})
    split.loc[X_val.index, "partition"] = "validation"
    split.to_csv(run_dir / "split.csv", index=False)
    # This model remains fitted on the training split; submit refits a clone.
    with (run_dir / "model.pkl").open("wb") as file:
        pickle.dump(model, file)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Survey experiments and competition submissions")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Evaluate a model and save the run")
    training.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    training.add_argument("--run-dir", type=Path)
    training_mode = training.add_mutually_exclusive_group()
    training_mode.add_argument("--tune", action="store_true", help="Run the decision tree's five-fold grid search")
    training_mode.add_argument("--grouped", action="store_true", help="Train the grouped XGBoost model")
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--jobs", type=int, default=2)
    submission = commands.add_parser("submit", help="Train on all labelled rows and save a competition CSV")
    submission.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    submission.add_argument("--run-dir", type=Path, required=True, help="Use a saved training run")
    submission.add_argument("--output", type=Path, required=True, help="CSV path")
    args = parser.parse_args()
    if args.command == "submit":
        from projeto.submit import create_submission
        create_submission(args.data_dir, args.run_dir, args.output)
        print(f"Submission saved: {args.output.resolve()}")
    else:
        prefix = "grouped" if args.grouped else "tree"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        run_dir = args.run_dir or PROJECT_ROOT / "runs" / f"{prefix}_{stamp}"
        metrics = train_model(args.data_dir, run_dir, tune=args.tune, grouped=args.grouped,
                              seed=args.seed, jobs=args.jobs)
        print(json.dumps(metrics, indent=2))
        print(f"Run saved: {run_dir.resolve()}")


if __name__ == "__main__":
    main()
