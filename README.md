# Projeto de Dados e Aprendizagem Automática

Trabalho desenvolvido por:

- Gonçalo Oliveira Araújo // 63968
- João Manuel Freitas Ribeiro // 63980
- Tiago Miguel Dias Miranda // 64034

See the [experiment plan](EXPERIMENT_PLAN.md) for research ideas and the [implementation plan](IMPLEMENTATION_PLAN.md) for the stored course review and project roadmap.

# Environment setup

```
uv sync
```

# Activate environment (optional when using uv run)
**Windows**
```
.venv/Scripts/Activate.ps1
```
**Linux**
```
source .venv/bin/activate
```

# Open Jupyter Lab

```
uv run jupyter lab
```

## Project organization

- `notebooks/etapa1.ipynb`: survey exploration, distributions, missingness, and high-cardinality fields. The complete original v4 notebook is retained in Git commit `307a8ae`.
- `notebooks/02_model_analysis.ipynb`: reads saved metrics, class reports, confusion matrices, validation predictions, and search results; select `RUN_DIR` in its first code cell.
- `src/projeto/data.py`: raw input loading and schema checks.
- `src/projeto/features.py`: the v4 column exclusions, numeric/duration parsing, median imputation, and categorical encoding.
- `src/projeto/models.py`: decision-tree defaults and tuning grid.
- `src/projeto/grouped.py`: grouped XGBoost preprocessing and classifier.
- `src/projeto/evaluate.py`: holdout metrics and prediction artifacts.
- `src/projeto/train.py`: command-line training and tuning.
- `src/projeto/submit.py`: full-data refit and validated submission generation.
- `runs/`: generated experiment artifacts, excluded from Git.
- `submission/`: competition CSVs. Existing submissions are preserved.

## Training

Run these commands from the project root after `uv sync`:

```bash
# Quick depth-7 baseline using the current v4 preprocessing
uv run projeto train --run-dir runs/tree_baseline

# Original v4 tuning: 12 configurations, five inner folds, macro F1
uv run projeto train --tune --jobs 2 --run-dir runs/tree_v4

# Grouped XGBoost
uv run projeto train --grouped --run-dir runs/grouped_v1
```

All three retain the notebook's stratified 80/20 split and seed 42. Learned preprocessing is fitted on the training rows. For the decision tree, `--tune` selects parameters within the training partition and evaluates the selected pipeline on the separate holdout. Saved holdout predictions cover the validation partition.

Each run saves `config.json`, `metrics.json`, `split.csv`, `classification_report.csv`, `confusion_matrix.csv`, `validation_predictions.csv`, and a fitted `model.pkl`. Tuned runs also save `search_results.csv`. The config records the raw-data fingerprint, feature order, seed, parameters, and environment versions. Use a new run directory for each experiment; existing directories are never overwritten. Omitting `--run-dir` creates a timestamped directory.

The decision tree uses the v4 preprocessing recipe. Grouped XGBoost uses the numeric conversions, BMI, and age cutoffs from the grouped notebook experiment.

## Generate a submission

```bash
uv run projeto submit --run-dir runs/tree_v4 --output submission/tree_v4.csv
uv run projeto submit --run-dir runs/grouped_v1 --output submission/submission_xgboost_grouped_v1.csv
```

The run directory identifies the model. The command clones the saved estimator, refits it on all labelled rows, preserves test row order, and checks columns, sample IDs, row count, missing predictions, and class codes 0–15. The raw files must match the selected run. It refuses to overwrite an existing CSV and does not upload to Kaggle. Load `model.pkl` only from trusted local runs because it is a Python pickle. Keep the source version with each experiment because the model and feature functions are loaded from the installed package.

The same CLI is available as `uv run python -m projeto ...`.
