# Notebook and model-code separation plan

## Objective

Separate exploratory analysis from repeatable model training. Keep notebooks for understanding the survey and explaining saved experiment results. Put reusable data transformations, validation, training, and submission generation in the `projeto` Python package.

This plan implements the engineering work needed by `EXPERIMENT_PLAN.md`. That document remains the research roadmap; this document defines the implementation order and completion criteria.

## Implementation status — v4 code separation

After reviewing the pulled v4 changes (`307a8ae`), the training, tuning, evaluation and submission workflow was extracted into `src/projeto/`. The current `etapa1.ipynb` now contains EDA, including the newer high-cardinality analysis; its original mixed version remains in Git. `02_model_analysis.ipynb` reads saved experiment results. The CLI supports `train`, optional `--tune`, and `submit`; see README for commands.

This migration preserves the friend's v4 recipe and 80/20 stratified holdout, including its numeric conversions and 12-configuration grid search. It does **not** implement all the research phases below: five shared outer folds, XGBoost recipes, new feature engineering and other model families remain planned work. The reported Kaggle result is about 0.37, supplied by the team; this refactor does not claim a new competition score.

Verification reproduced the original depth-7 predictions and probabilities exactly on all 2,193 validation rows. The full grid search reproduced depth 9 / minimum leaf size 1, inner CV macro F1 0.39554236, and holdout macro F1 0.41504424. The depth-7 holdout result is 0.41749986. These are different model configurations; do not mistake the tuned model's slightly lower holdout score for a refactoring regression. The refactored notebook and saved-output analysis have separate responsibilities.

## Current state

- `notebooks/etapa1.ipynb` contains exploration, preprocessing, model fitting, tuning, evaluation, and submission generation.
- `src/projeto/data.py` and `src/projeto/train.py` are empty. The current package entry point prints a placeholder message.
- The experiment plan describes XGBoost recipes whose implementations are not present in the source package.
- The current notebook's saved outputs differ from the experiment plan: depth-7 holdout macro F1 is approximately 0.4168 and grid-search macro F1 is approximately 0.4008. These outputs have not been independently reproduced during this review.
- The current notebook retains `HH_ACT` and `HH_INACT`, contrary to the plan's description of dropping all numeric inputs.
- Encoding currently happens before the grid search's inner folds. The new implementation must fit preprocessing inside each fold.

## Proposed structure

```text
notebooks/
  etapa1.ipynb                 # Historical first iteration
  01_data_exploration.ipynb    # Survey distributions and data quality
  02_model_analysis.ipynb      # Saved validation results and errors
  03_profile_analysis.ipynb    # Age discrepancies and explanations

src/projeto/
  __init__.py
  data.py                     # Input loading and schema validation
  features.py                 # Feature recipes and preprocessing
  models.py                   # Model construction
  evaluate.py                 # Fold generation, metrics, OOF predictions
  train.py                    # Experiment CLI and orchestration
  submit.py                   # Full-data refit and submission checks

runs/
  <run_id>/
    config.json
    metrics.json
    fold_metrics.csv
    per_class.csv
    oof_predictions.csv
    model.joblib              # Optional, where supported

submission/                   # Validated competition CSV files
data/raw/                     # Original inputs, unchanged
```

Start with these modules. Introduce subpackages or a configuration framework only if the implementation grows enough to justify them.

## Responsibility boundaries

| Component | Owns |
| --- | --- |
| Exploration notebook | Class distributions, response states, cardinality, duplicates, survey routing, explanatory plots |
| Model-analysis notebook | Reading saved runs, model comparisons, confusion matrices, per-class errors, uncertainty summaries |
| Profile-analysis notebook | Reading out-of-fold predictions, investigating discrepancies, presenting selected explanations |
| `data.py` | Loading raw files, validating target and feature schemas, preserving identifiers and row order |
| `features.py` | Column selection, parsing, feature derivation, missing-value handling, fitted encoders and trimming |
| `models.py` | Named model constructors and explicit parameters |
| `evaluate.py` | Shared stratified folds, fold-local fitting, metrics, prediction assembly |
| `train.py` | CLI arguments, experiment selection, run metadata and artifact writing |
| `submit.py` | Refitting a chosen configuration and validating submission output |

Notebook prototypes are welcome. Once a transformation is used in a reported experiment, move its implementation into Python and import it. Avoid maintaining separate implementations in notebooks and scripts.

## Phase 1 — Establish and reproduce the baseline

1. Preserve `etapa1.ipynb` as the historical record, including existing local edits. Do not rewrite its outputs to match the experiment plan.
2. Implement input loading with explicit paths and checks for required columns, valid target codes `0` through `15`, and consistent train/test feature schemas.
3. Keep `PID`, `HHID`, and submission row IDs separate from model inputs. Preserve source row order and do not assume these identifiers are interchangeable.
4. Implement a named recipe matching the current notebook's column exclusions and encoding behavior. Preserve its treatment of numeric fields for baseline reproduction.
5. Implement the depth-7 decision tree with explicit random seeds.
6. Reproduce the notebook's stratified 80/20 split with seed 42. Investigate differences from saved outputs and record the configuration actually reproduced.
7. Update `EXPERIMENT_PLAN.md` to distinguish the earlier results from the reproduced current baseline. Do not silently replace results from different recipes.

**Done when:** a command runs the tree baseline without opening Jupyter, and its inputs, preprocessing, split, and scores are recorded.

## Phase 2 — Build shared evaluation and run artifacts

1. Create five shuffled stratified folds with a fixed seed. Save each labelled row's fold assignment and a fingerprint of the input data.
2. Fit a fresh preprocessing pipeline and model on each training fold. Validation rows must not influence encoders, imputers, learned feature selection, trimming thresholds, or class weights.
3. Record macro F1 with the explicit 16-class label set, mean absolute error in bands, and per-class precision, recall, F1, and support.
4. Save per-fold scores, their mean and standard deviation, and pooled out-of-fold metrics with clear names. Keep pooled F1 distinct from mean fold F1.
5. Save one out-of-fold prediction per labelled row: source row index, `PID`, fold, true class, predicted class, and probabilities for classes `0` through `15` in a fixed order.
6. Save resolved parameters, feature recipe, seeds, package versions, data fingerprint, and code revision when available. Record whether the working tree contains changes.
7. Use unique run directories and avoid overwriting completed experiments.
8. Make the `projeto` entry point run the experiment CLI and document commands in `README.md`.

Proposed command interface, to be implemented:

```bash
uv run projeto train --experiment tree_depth7 --folds 5 --seed 42
uv run projeto train --experiment boosted_baselines --folds 5 --seed 42
```

**Done when:** repeated runs with the same inputs and configuration use identical folds, and analysis can read all required results without retraining.

## Phase 3 — Recover and compare the XGBoost recipes

1. Recover any existing exploratory implementation from the team. If unavailable, reconstruct recipes from the experiment plan and document unresolved details rather than claiming exact reproduction.
2. Implement named recipes for raw categorical inputs, numeric/BMI inputs with trimming, and curated inputs.
3. Confirm survey units and encodings before implementing BMI, duration parsing, date recency, top-coded counts, and condition counts.
4. Preserve meaningful differences among blank values, `Sem resposta`, `NR`, and `Não aplicável`.
5. Learn near-constant column removal on each training fold. Keep a record of retained and removed columns.
6. Compare the tree and the three XGBoost recipes on the same five folds with explicit fixed model settings.
7. Test class weighting as a separate experiment after selecting a promising feature recipe. Compute weights from training-fold labels only.

**Done when:** every compared recipe has reproducible code, shared-fold metrics, and saved out-of-fold predictions. Select the next baseline using macro F1, variation across folds, and per-class behavior.

## Phase 4 — Create focused analysis notebooks

### `01_data_exploration.ipynb`

- Reuse the loader and retain useful analysis from `etapa1.ipynb`.
- Cover target balance, response-state frequencies, duplicates, constant columns, numeric values, categorical cardinality, and age-related routing.
- Explain findings in Markdown and distinguish survey nonresponse from structural inapplicability.
- Treat data-driven feature decisions as experiments that still require validation.

### `02_model_analysis.ipynb`

- Load saved runs and check that data fingerprints and fold assignments match before paired comparisons.
- Show fold scores, per-class scores, confusion matrices, and distributions of age-band errors.
- Inspect classes such as `1` and `12` using precision and recall alongside prediction counts.
- Use saved probabilities to inspect uncertain or widely dispersed predictions.

### `03_profile_analysis.ipynb`

- Use labelled respondents' out-of-fold predictions for discrepancy analysis.
- Distinguish predicted older and younger profiles and account for uncertainty.
- Review selected cases using feature explanations and survey context.
- Describe flags as unusual survey profiles, without making clinical claims.

**Done when:** each notebook runs from a fresh kernel using documented inputs, with reusable transformations imported from the package and no duplicated official training workflow.

## Phase 5 — Make submission generation explicit

1. Select a completed experiment configuration and refit its preprocessing and model on all labelled rows.
2. Apply the fitted pipeline to competition rows in their original order.
3. Populate the sample submission while preserving its `RowId` sequence.
4. Validate exact column names and order, row count, nonmissing predictions, and integer class codes in `0` through `15`.
5. Write a uniquely named CSV under `submission/` and record its source configuration.

Proposed command interface, to be implemented:

```bash
uv run projeto submit --run runs/<selected_run_id> --output submission/<name>.csv
```

**Done when:** a validated submission can be generated without manually executing notebook cells. Uploading to the competition remains a separate action.

## Phase 6 — Extend the research after the comparison works

1. Add a compact MLP as a course-aligned challenger on the shared folds. Fit scaling inside folds and use an internal training-side split for early stopping.
2. Consider CatBoost as another categorical challenger, separately from feature changes.
3. Add an SVM comparison, beginning with a linear model on sparse inputs and a bounded RBF experiment if feasible. PL10a T2 explicitly asks for an SVM on the group-work data. Test ordinal or hierarchical classification after the flat baseline is stable. Evaluate the original 16-class macro F1 and band error; choose hierarchy boundaries using training-side evidence.
4. Build a separate health/lifestyle feature recipe for profile analysis. Audit and exclude age-gated fields and direct age proxies that would undermine that interpretation.
5. Apply held-out permutation importance and selected SHAP explanations after model selection.
6. Explore clustering or autoencoders if they answer a specific remaining profile-analysis question.

Repeated use of the same folds can influence model selection. Keep the experiment history and, if extensive tuning follows, use nested validation or a reserved final evaluation to assess the selected workflow.

## Verification

- Check that preprocessing handles unseen categories and preserves feature alignment across training, validation, and test inputs.
- Verify complete, nonoverlapping out-of-fold coverage and fixed probability-column ordering.
- Add targeted checks for nontrivial parsers using representative real survey values once their formats are confirmed.
- Run a small end-to-end smoke experiment before the full five-fold comparison.
- Check submission alignment against the actual sample file rather than a hard-coded row count.
- Exclude bulky generated models and run artifacts from Git as appropriate; retain code, configurations, and compact comparison summaries needed to explain results.

## Recommended first implementation batch

Implement Phases 1 and 2 first: loading, the current tree recipe, shared folds, metrics, saved predictions, and the CLI. Then implement the XGBoost comparison in Phase 3 and use those saved runs to build the analysis notebooks. Add challengers only after that comparison is working.

## Course-material review — 28 November 2026

Reviewed the local assignment brief, theory PDFs, practical sheets, and selected notebook code (including notebooks inside the PL8/PL9 archives) under `~/Desktop/UM/DAA`. The supplied brief is version V0; check subsequent instructor announcements for changes to its schedule or requirements.

### Adjustments to research priorities

- PL6 explicitly asks for ensemble experiments on the group-work dataset. Include Random Forest as a bagging comparison alongside XGBoost, then consider probability averaging only if models make complementary validation errors.
- PL8 explicitly asks for PyTorch classification experiments on the group-work data. Treat a compact PyTorch MLP as a planned course deliverable, with controlled architecture/training comparisons, rather than an optional extra.
- PL9 asks for clustering and autoencoders on the practical-work dataset. Include a bounded profile-analysis study after supervised evaluation is stable. Exclude the target from unsupervised inputs; cluster IDs are arbitrary and must not be treated as age-class codes.
- PL7 supports both global feature importance and explanations of individual profiles. Use held-out permutation importance and selected SHAP analyses, including a survey-routing audit.
- Adapt the teaching notebooks rather than copying them directly: several are incomplete exercises, and their example preprocessing and evaluation need to be made fold-local and appropriate for 16-class macro F1.

### Deeper data analysis before model expansion

1. Build a feature dictionary: question meaning, block, nominal/ordinal/numeric/date type, unit, valid responses, nonresponse states, routing, and proposed transformation. Confirm mappings against the survey documentation.
2. Describe each age class using numerical medians and dispersion, categorical proportions, applicable-response denominators, and sample counts. Avoid interpreting inapplicability as poor health or as a zero measurement.
3. Audit response-state patterns by class and question block. A fresh data check confirmed that `PC1A` is inapplicable for every labelled respondent in classes 0–8 and none in classes 9–15.
4. Audit numeric-looking strings and structured answers. Examples in the raw inputs include `BM1='160.0'`, `BM2='70.0'`, `PE7='0130'`, and `PA1='201910'`; keep categorical alternatives such as `Nunca` distinguishable.
5. Compare train/test response frequencies, missingness, numeric ranges, and unseen categories without using test data to fit preprocessing. A fresh check found unseen test values in fields including `PE7` and `PE9`, reinforcing the need for robust parsing and unknown-category handling.
6. Review redundant question blocks and rare responses. Test pruning as an ablation; a globally rare answer may still matter for a small class.

### Two feature sets for two assignment goals

Keep a competition recipe using permitted predictive survey fields and a separately audited health/lifestyle recipe for profile interpretation. Compare socioeconomic additions separately to establish what drives discrepancies. Report errors in age bands until the actual class-to-age mapping is verified. Predicted age group is a statistical profile estimate, not a measured biological age.

### Near-term checkpoint

The supplied V0 brief schedules checkpoints for 30 November and 3 December 2026. Prepare a reproducible tree baseline, a data-quality summary, an age-class characterization, a routing example, and the next experiment table. The same brief specifies a 20-page report and reproducible project deliverables; save figures and concise experiment summaries as the work proceeds.

## Complete PDF review and course-to-project mapping

This section supersedes the scope of the earlier selective review. All PDFs physically present in `~/Desktop/UM/DAA/teo` and every nested class directory under `pls` were processed and their full native text read, together with supplementary text recovered by OCR from every page. Selected code screenshots were also inspected visually. OCR is imperfect for tiny code, mathematical notation, and plot labels; the original files remain the reference. This is a content review, not a claim that every example was executed or every diagram manually inspected.

Coverage: **9 theory PDFs / 231 pages**, **22 practical PDFs / 512 pages**, the **52-page guide**, and the **3-page assignment brief**: **33 PDFs / 798 pages**. The practical folders include `a1` through `a10`, with both SVM and RL materials in `a10`. See [the per-file coverage manifest](course_review/coverage.csv).

Also reviewed all source cells from **20 notebooks / 1,352 cells**, including the five PL8 notebooks and five PL9 notebooks inside ZIP files. Parsed all **18 supporting tables**, including archive members and the extensionless College table, and inspected the supplied autoencoder checkpoint's tensor shapes using a weights-only load. See [the supporting-file inventory](course_review/support_inventory.csv). The CartPole MP4 was inventoried but not played; it is not counted as reviewed instructional content. External URLs and remotely embedded notebook media were not fetched as part of this local-material review.

### Every theory PDF

| File under `teo/` | Pages | Content covered | Application to this project |
| --- | ---: | --- | --- |
| `Aula2a - DAA 2627.pdf` | 20 | ML versus data science; symbolic/nonsymbolic learning; supervised, unsupervised and reinforcement learning; classification/regression; SEMMA, CRISP-DM, project lifecycle | Structure the report around problem, data understanding, preparation, modelling, evaluation, and interpretation; distinguish the supervised competition and unsupervised profile studies |
| `Aula2b - DAA 2627.pdf` | 28 | Selection bias; quality, missingness, duplicates, noise/outliers; descriptive statistics; dependence and chi-square; joins; scaling; feature selection, PCA, encoding, binning and date engineering | Build a semantic feature dictionary, distinguish response states, use appropriate dependence measures, and validate every learned transformation inside folds |
| `Aula3 - DAA 2627_RL.pdf` | 23 | Despite the filename, linear and logistic regression; loss functions; least squares; batch/stochastic/mini-batch gradient descent; learning rates; multiclass classification; L1/L2 regularization; scaling | Add regularized multiclass logistic regression as an inexpensive reference; use regression only as a separate ordinal-error comparison |
| `Aula4 - DAA 2627_DT.pdf` | 20 | Classification/regression trees; Gini, entropy, information gain; continuous thresholds; leaf predictions; pre/post-pruning and cost complexity; ID3/C4.5/J48/CART/CHAID; strengths/weaknesses | Reproduce the tree, compare depth/leaf-size controls and a bounded pruning experiment; report the training/validation gap |
| `Aula5 - DAA 2627_Ensembles.pdf` | 15 | Hard/soft voting, averaging, bootstrap, Random Forest/OOB, AdaBoost, gradient boosting/XGBoost, stacking and blending; model diversity | Compare Random Forest and XGBoost; use aligned probabilities for soft voting; reserve stacking for correctly generated OOF inputs and independent outer evaluation |
| `Aula6 -DAA 2627_ANN.pdf` | 37 | Neurons, activations, feedforward MLPs, forward/backpropagation, architectures, initialization, batches/epochs, learning rates, regularization, dropout and learning-curve diagnosis | Use a small PyTorch MLP, consistent folds and seeds, internal early stopping, and plots of loss plus macro F1; diagnose failed training before enlarging the network |
| `Aula8-DAA 2627_Clustering.pdf` | 35 | Similarity metrics; feature selection/projection; PCA variants, LLE/Isomap/t-SNE; autoencoders; IQR, Isolation Forest, LOF, MCD; K-Means/medoids, hierarchical/spectral clustering, DBSCAN/OPTICS, affinity propagation, mean shift, BIRCH, mixtures | Choose a representation and distance appropriate to mixed survey answers; start with a small clustering/AE study, characterize clusters, and compare reconstruction anomalies with age discrepancies |
| `DAA 2627_SVM.pdf` | 32 | Capacity/generalization; separating hyperplanes, margins/support vectors, hinge loss, kernel trick; linear/RBF/polynomial/sigmoid kernels; C/gamma; multiclass and SVR | Include a scaled linear SVM and possibly an RBF challenger; use macro F1 and per-class errors; probability calibration is a separate requirement if used in a probability ensemble |
| `(8) - DAA 2627_RL.pdf` | 21 | Actual reinforcement learning: agents/environments, states/actions, discounted rewards, policies/value functions, exploration/exploitation, Q-tables, Q-learning/SARSA, numerical room-navigation example, deep Q networks | Explain why this static labelled survey does not supply an RL environment; keep RL outside the age-prediction workflow unless a separate justified decision problem is defined |

The naming distinction matters: the `Aula3 ... RL.pdf` file is about **regression**, while `(8) ... RL.pdf` is about **reinforcement learning**. Both were reviewed.

### Every practical class: slides, exercise sheets, and supplied notebooks

| Folder | PDF coverage | Content and exercises | Concrete project output |
| --- | --- | --- | --- |
| `a1` | `DAA_PL_1.pdf` (45 pp.) + `DAA_Ficha_1.pdf` (1 p.) | Numerical/categorical/ordinal types, mean/median/mode, variance/std, PMF/PDF, percentiles/IQR, covariance/correlation and causality, Conda/venv/WSL/Jupyter, Python 3.14 | Reproducible environment and feature dictionary; robust summaries matched to variable types. The slides allow the development environment of our choice, so retaining `uv` is reasonable |
| `a2` | `DAA_PL_2.pdf` (49 pp.) + `DAA_Ficha_2.pdf` (1 p.) | Titanic trees, holdout, confusion matrices, classification/regression metrics, cross-validation/LOO; exercise joins CallsData/ContractData and compares tree hyperparameters with macro F1 | One shared evaluation implementation; explicit macro F1, per-class scores and OOF confusion matrices. The exercise's 10-fold churn example is not a requirement to use 10 folds for this survey |
| `a3` | `DAA_PL_3.pdf` (40 pp.) + `DAA_Ficha_3.pdf` (2 pp.) | Wine EDA, feature context/expectation/comments, skew/kurtosis, grouping, quantile bins, histograms, boxplots, pair/scatter plots and correlations; sentiment and football-data exercises | EDA notebook organized by questions, survey blocks and age groups, with conclusions; no enormous pairplot over all 236 features |
| `a4` | `DAA_PL_4(1).pdf` (39 pp.) + `DAA_Ficha_4.pdf` (2 pp.) | USA housing regression, coefficients/residuals/MAE/MSE/RMSE, random noise features and LASSO; Titanic imputation/dummies/logistic solvers; e-commerce and advertising exercises | Regularized logistic baseline with fold-local preprocessing; keep regression-band errors separate from the official classification objective |
| `a5` | `DAA_PL_5(1).pdf` (55 pp.) + `DAA_Ficha_5.pdf` (1 p.) | Road-incident missingness/constants, replacement/label/one-hot/binary/backward-difference/factorization encodings, date features/recency; tree plotting/export, grid search, depth and `ccp_alpha` | Named, versioned feature recipes and controlled ablations; questionnaire-defined ordinal mappings; reproducible tuning and a small interpretable tree |
| `a6` | `DAA_PL_6(1).pdf` (26 pp.) + `DAA_Ficha_6.pdf` (1 p.) | Tree/logistic/RF references; voting, bagging, stratified shuffle splits, gradient boosting/XGBoost, stacking and comparative plots; T6 explicitly applies ensembles to group data | Shared-fold Random Forest/XGBoost comparison and, if useful, a documented soft-voting experiment |
| `a7` | `DAA_PL_7.pdf` (48 pp.) + `DAA_Ficha_7.pdf` (1 p.) | Median imputation and distribution changes; global/local and model-specific/agnostic importance; RF impurity/MDI, held-out permutation importance, SHAP local/global/dependence plots and PDPs; XGBoost exercise | Global importance by original question/block, routing audit, and local explanations of held-out profile discrepancies |
| `a8` | `DAA_PL_8(1).pdf` (62 pp.) + `DAA_Ficha_8.pdf` (1 p.) | PyTorch datasets/loaders/tensors, splits and class balance, 24/12-hidden-unit example, SGD, initialization, scaling, Adam, weighted cross entropy, five model variants and learning curves; T1 applies PyTorch to group data | Controlled MLP study: raw logits, 16 outputs, integer labels 0–15, preprocessing inside folds, minibatches, all-row evaluation, loss/F1 curves and training-side early stopping |
| `a9` | `DAA_PL_9.pdf` (63 pp.) + `DAA_Ficha_9.pdf` (2 pp.) | Blobs/Iris and College examples; K-Means/medoids, PAM, cluster alignment, ARI/AMI/homogeneity/completeness/V-measure/silhouette; DBSCAN k-distance/eps/core/noise; AE bottleneck, reconstruction, latent plots, representative decoding and anomalies; T5 applies clustering/AE to group data | A bounded unsupervised profile study using audited inputs, meaningful distances and held-out reconstruction errors; age is excluded from fitting and used afterwards to describe profiles |
| `a10` — SVM | `DAA_PL_10a.pdf` (39 pp.) + `DAA_Ficha_10a.pdf` (1 p.) | GenAudio/GTZAN, waveform/sample rate, STFT/spectrograms, rolloff/chroma/ZCR/centroid/MFCC feature extraction, SVC kernels/C/gamma, prediction and tuning; T2 applies SVM to group data | SVM challenger on survey features. Audio extraction demonstrates domain-aware representation; its audio-specific transformations do not belong in this survey pipeline |
| `a10` — RL | `DAA_PL_10b(1).pdf` (32 pp.) + `DAA_Ficha_10b.pdf` (1 p.) | CartPole states/actions/rewards, Gymnasium interaction, hard-coded policy, discretization, Q-learning/SARSA, episodes/discount/learning rate/epsilon and reward curves | Document why there is no corresponding sequential decision problem here. The sheet's tasks concern CartPole and do not ask for RL on the group survey |

The 52-page `Guia_Completo_DAA.pdf` was also read in full. It covers foundations through ensembles, includes the PL2 terminology correction, and distinguishes its own examples/extensions from instructor text. It references an older T0 context PDF that is not physically present in the supplied `teo` folder; it does not replace the later ANN, clustering or SVM materials. The three-page V0 assignment brief remains the source for the two assignment tasks, reproducibility, report/presentation and submission requirements.

### Corrections and adaptations identified during the complete review

1. **Lab tasks versus formal assignment requirements:** PL6 T6, PL8 T1, PL9 T5 and PL10a T2 explicitly reference group-work datasets. They justify including these studies in our course-aligned plan. The assignment brief does not explicitly require every algorithm in every slide; do not present the entire course catalogue as a mandatory model checklist.
2. **Metrics:** PL2 p.21 mislabels precision as sensitivity and recall as specificity. Use the equations correctly: sensitivity is recall; specificity measures true negatives. Compute ROC/AUC from scores or probabilities when appropriate, rather than copying the exercise's hard-label example. Macro F1 remains the selection metric here.
3. **Encoding:** nominal factorization creates arbitrary integer order; codebook-defined ordinal order is a different decision. Fit a single mapping on training data and handle unseen values consistently. Do not drop all categorical variables just because an introductory tree exercise does so.
4. **Tree pruning:** `max_depth` constrains growth; `ccp_alpha` controls cost-complexity pruning. Do not inherit the inconsistent pre/post-pruning labels in the theory slides.
5. **MLP loss and evaluation:** several examples apply softmax before `CrossEntropyLoss`; our training path should return raw logits and apply softmax for probability output. Some evaluation functions stop after the first batch: remove that shortcut for minibatch evaluation. Use `eval()` and inference/no-gradient evaluation, fixed stratified splits and complete prediction coverage. Do not subtract one from our already zero-based age labels.
6. **MLP comparisons:** the supplied M1–M5 results are single example runs with incomplete scaffolding and differing splits/configurations. They do not establish that normalization or Adam is generally worse. Compare one controlled change at a time and repeat promising neural configurations across seeds.
7. **Unsupervised targets:** do not include `AGE_RANGE` or a duplicate of it in clustering or AE inputs. The College exercise introduces a numeric copy of `Private`; both forms must be excluded if adapting that pattern. Preserve DBSCAN noise as `-1` rather than copying the example that relabels it as an ordinary class.
8. **AE example inconsistencies:** its prose describes 9 inputs and one-hot `Embarked`, but the supplied matrix and checkpoint have 7 inputs, including a single encoded `Embarked`. It also calls `Pclass` unseen in a later explanation even though `Pclass` is an input. Use actual tensors and preprocessing as evidence, not the architecture prose alone.
9. **AE evaluation:** the example monitors the competition-style test file as validation. For this project, reserve training-side validation for selection and held-out reconstruction scoring for anomaly analysis. Numeric scaling, categorical reconstruction and the influence of many one-hot columns need explicit choices; copying MSE over all expanded columns can overweight large question blocks.
10. **Interpretability:** RF Gini importance and MDI are the same family of impurity importance, not two independent confirmations. Group expanded columns by original question, use held-out permutation scored by macro F1, and acknowledge correlated questions. SHAP explains a chosen model output; it does not establish a health cause or a biological-age measurement.

### Revised execution order after reading the entire course collection

1. **Foundation:** feature dictionary, original age-band definitions, fixed stratified folds, reliable tree reproduction, run configuration and OOF artifacts.
2. **Data analysis:** class profiles with valid-response denominators and sample sizes; response-state/routing maps; numeric/string/date/unit audits; plausible versus erroneous extremes; train/test comparisons; targeted dependencies/interactions. Do not discard valid unusual respondents needed for the anomaly task.
3. **Score experiments:** tree and regularized logistic references; RF and the three XGBoost recipes; paired feature ablations; weighting; bounded tuning. Judge effects across folds and classes, not just the best holdout or public score.
4. **Course comparisons:** PyTorch MLP architecture/optimizer/weighting study and scaled SVM study on the same outer folds. Keep early stopping and tuning inside training data.
5. **Interpretation and profiles:** held-out permutation/SHAP, audited health/lifestyle features, optional socioeconomic additions, age-discrepancy uncertainty and case studies.
6. **Unsupervised extension:** clustering and AE profiles; compare cluster membership and reconstruction scores with supervised discrepancies. Use multiple bottleneck sizes if 2D compression destroys useful information; reserve 2D projections mainly for visualization.
7. **Optional scoring extensions:** probability averaging first; ordinal/hierarchical methods or stacking only after evidence supports the extra complexity. Feature engineering and categorical routing are more immediate priorities in the current project than implementing every algorithm taught.

The notebook/script structure already proposed above still fits this work. Add `profiles.py` for reusable discrepancy/unsupervised workflows when Phase 5/6 reaches implementation; notebooks should contain the questions, visualizations and conclusions, while Python owns fitted transformations, models, validation and saved results. Preserve `etapa1.ipynb` and existing local edits as history.
