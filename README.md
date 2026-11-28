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
```

Both retain the notebook's stratified 80/20 split and seed 42. Learned preprocessing is fitted within each training fold. `--tune` selects parameters on the training partition and evaluates the selected pipeline on the separate holdout. `inner_cv_macro_f1` and holdout F1 are different estimates. Five shared outer folds remain future work; saved holdout predictions are not full-dataset OOF predictions.

Each run saves `config.json`, `metrics.json`, `split.csv`, `classification_report.csv`, `confusion_matrix.csv`, `validation_predictions.csv`, and a fitted `model.pkl`. Tuned runs also save `search_results.csv`. The config records the raw-data fingerprint, feature order, seed, parameters, and environment versions. Use a new run directory for each experiment; existing directories are never overwritten. Omitting `--run-dir` creates a timestamped directory.

The v4 recipe is preserved for this refactor: no BMI, new response-state features, or model challengers have been added. The duration parser retains the original HHMM behavior; stricter validity rules should be tested as a separate experiment.

## Generate a submission

```bash
uv run projeto submit --run-dir runs/tree_v4 --output submission/tree_v4.csv
```

This clones the selected pipeline, refits it on all labelled rows, preserves test row order, and checks columns, sample IDs, row count, missing predictions, and class codes 0–15. The raw files must match the selected run. It refuses to overwrite an existing CSV and does not upload to Kaggle. Load `model.pkl` only from trusted local runs; it is a Python pickle. Keep the source version with each experiment, because feature functions are loaded from the installed package.

The same CLI is available as `uv run python -m projeto ...`.
