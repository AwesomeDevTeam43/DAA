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

from projeto.data import DEFAULT_DATA_DIR, PROJECT_ROOT, TARGET, data_fingerprint, load_data
from projeto.evaluate import save_evaluation
from projeto.features import RECIPE
from projeto.models import PARAM_GRID, build_model


def train_model(data_dir: Path, run_dir: Path, *, tune: bool = False, seed: int = 42, jobs: int = 2) -> dict:
    train, _ = load_data(data_dir)
    X, y = train.drop(columns=TARGET), train[TARGET]
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    # Refuse an existing path so previous results are never silently replaced.
    run_dir.mkdir(parents=True, exist_ok=False)
    model = build_model(seed)
    if tune:
        search = GridSearchCV(model, PARAM_GRID, scoring="f1_macro", cv=5, n_jobs=jobs, error_score="raise")
        search.fit(X_train, y_train)
        model = search.best_estimator_
        pd.DataFrame(search.cv_results_).to_csv(run_dir / "search_results.csv", index=False)
    else:
        model.fit(X_train, y_train)
    metrics = save_evaluation(model, X_train, X_val, y_train, y_val, run_dir)
    config = {
        "recipe": RECIPE, "seed": seed, "validation_size": 0.2,
        "tuned": tune, "inner_cv": 5 if tune else None,
        "data_fingerprint": data_fingerprint(data_dir),
        "feature_columns": X.columns.tolist(),
        "classifier_parameters": model.named_steps["classifier"].get_params(),
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "sklearn": sklearn.__version__},
    }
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
    training = commands.add_parser("train", help="Evaluate the v4 decision-tree recipe")
    training.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    training.add_argument("--run-dir", type=Path)
    training.add_argument("--tune", action="store_true", help="Run the notebook's 12-configuration, five-fold grid search")
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--jobs", type=int, default=2)
    submission = commands.add_parser("submit", help="Refit a trusted local run on all labelled rows")
    submission.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    submission.add_argument("--run-dir", type=Path, required=True)
    submission.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "submit":
        from projeto.submit import create_submission
        create_submission(args.data_dir, args.run_dir, args.output)
        print(f"Submission saved: {args.output.resolve()}")
    else:
        run_dir = args.run_dir or PROJECT_ROOT / "runs" / datetime.now(timezone.utc).strftime("tree_%Y%m%dT%H%M%S_%fZ")
        metrics = train_model(args.data_dir, run_dir, tune=args.tune, seed=args.seed, jobs=args.jobs)
        print(json.dumps(metrics, indent=2))
        print(f"Run saved: {run_dir.resolve()}")


if __name__ == "__main__":
    main()
