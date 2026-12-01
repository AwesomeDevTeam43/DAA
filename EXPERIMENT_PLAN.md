# Age-band prediction experiment plan

## Repository status after the v4 refactor

The current EDA notebook is separated from training. The original v4 notebook is retained in Git commit `307a8ae`; its recipe now lives in `src/projeto/features.py` and `models.py`. Use the README's `projeto train` and `projeto submit` commands. `notebooks/02_model_analysis.ipynb` reads saved run artifacts.

The full v4 grid search was reproduced: depth 9, minimum leaf size 1, inner five-fold macro F1 **0.39554236**, and separate 20% holdout macro F1 **0.41504424**. The depth-7 reference using the same v4 preprocessing scores **0.41749986** on that holdout. The team reports Kaggle macro F1 around **0.37**. Earlier exploratory results below are historical comparisons with different recipes; the XGBoost experiments still need reproducible implementations. Shared five-fold outer evaluation remains planned, rather than an implemented feature of this migration.

The earlier descriptions below of empty source modules and the first notebook's dropped numeric inputs describe the historical project state, not the current v4 implementation. The full course review and implementation status are stored in `IMPLEMENTATION_PLAN.md`.

The project predicts one of 16 ordered `AGE_RANGE` classes from Portugal’s 2019 health survey. The competition uses macro F1 and expects the original class codes `0` through `15`. The assignment also asks us to characterize the age groups and investigate respondents whose health and lifestyle profiles differ substantially from what the model expects for their declared age.

The supplied files contain 10,962 labelled rows, 3,655 test rows, and 236 input columns. The smallest class, `1`, has 172 labelled examples. Five-fold validation gives that class roughly 34 examples per validation fold, so a few predictions can move its F1 considerably.

## First submission and exploratory results

The [first notebook](notebooks/etapa1.ipynb) trained a decision tree on one-hot encoded survey fields. The unrestricted tree reached 1.000 training macro F1 and 0.3325 validation macro F1, with 2,742 leaves. Limiting it to depth 7 improved validation macro F1 to 0.3951. The notebook’s five-fold grid search reported 0.3643, and the team reported a Kaggle score of approximately 0.36. The grid search used an encoder fitted before the inner folds, so future cross-validation should fit preprocessing inside each fold.

Both [V1](submission/submission_decision_tree_v1.csv) and [V2](submission/submission_decision_tree_v2.csv) match the sample submission’s row IDs. V2 assigns class `1` to 24 rows and class `12` to 613 rows. Those counts describe predictions. Validation precision and recall can show whether either class is systematically under- or overpredicted.

The exploratory comparisons below used the notebook’s stratified 80/20 split with seed 42.

| Model and inputs | Local macro F1 | Mean absolute error in bands |
| --- | ---: | ---: |
| Unrestricted decision tree, original inputs | 0.3325 | 1.1591 |
| Depth-7 decision tree, original inputs | 0.3951 | 0.9749 |
| Balanced logistic regression, original inputs | 0.3860 | 0.9544 |
| Categorical XGBoost, survey features as loaded | 0.4104 | 0.8673 |
| XGBoost with numeric parsing and response-status features | 0.4328 | 0.7975 |
| Same numeric recipe with BMI | 0.4353 | 0.7939 |
| Same numeric and BMI recipe with inverse square-root class weights | 0.4383 | 0.7934 |
| Same numeric and BMI recipe with near-constant columns trimmed | 0.4427 | 0.7720 |
| XGBoost with curated types, BMI, duration, date recency, and condition counts | **0.4469** | 0.8162 |
| XGBoost regression rounded to a valid class, numeric inputs and BMI | 0.3722 | **0.7642** |

The two classifier variants that used weighting or trimming each started from the unweighted numeric and BMI recipe. The categorical XGBoost baseline excluded `PID`, `HHID`, `COUNTRY`, and `PROXY`. The main holdout runs used 350 trees, depth 4, a learning rate of 0.06, row subsampling of 0.85, and column subsampling of 0.85.

A separate shuffled three-fold check with seed 91 used smaller models with 90 trees, depth 3, a learning rate of 0.12, and 64 histogram bins. Numeric parsing, BMI, and trimming improved macro F1 on all three folds. Mean F1 rose from **0.4212 to 0.4481**. This check covered the numeric and trimmed recipe. The curated recipe has a single-split result and still needs the same fold comparison. These experiments were exploratory local runs.

## Improve the survey inputs

- **Restore useful numeric inputs.** The first notebook dropped all numeric columns, including `HH_ACT` and `HH_INACT`. Keep meaningful counts. Parse `BM1` and `BM2` as height in centimetres and weight in kilograms, then derive BMI. Preserve the difference between exact household counts and top-coded answers such as `>=7`.
- **Parse structured values according to the questionnaire.** Convert a `PE7` value such as `0130` to 90 minutes. Convert complete `PA1` year and month values to months before the interview using `REFYEAR` and `REFMONTH`. Keep partial dates and nonresponse distinguishable. Use the survey codebook to confirm units and category order. [Eurostat questionnaire and coding manual](https://ec.europa.eu/eurostat/documents/3859598/10820524/KS-01-20-253-EN-N.pdf/2d66d5d7-b966-38ba-881a-a8f4b6d3f5e0)
- **Preserve response states.** Blank, `Sem resposta`, `NR`, and `Não aplicável` can have different meanings. For numeric fields, keep the number and the response state when both matter. `IN16` has useful dental-visit categories and its blank rate rises from 29% in class 0 to 83% in class 15. Check the questionnaire before interpreting that pattern.
- **Test trimming through validation.** `COUNTRY` and `PROXY` are constant, and `IN13` has seven applicable training answers. The exploratory trim removed columns with a single value in at least 98% of the training rows. Compare this threshold with removing whole question blocks and inspect per-class scores before keeping a drop rule.
- **Combine answers within respondents first.** Try chronic-condition counts alongside the number of questions answered, and activity summaries built from compatible fields. Compare each addition against the same baseline. Each `PID` and `HHID` is unique across the supplied files, with zero train/test overlap, so those keys provide no respondent or household matches. A regional aggregate join is a later option subject to competition rules. The external-data policy still needs verification.

## Training experiments

1. **Compare the boosted baselines on five fixed stratified folds.** Use the depth-7 tree, the raw categorical XGBoost baseline, the numeric/BMI/trim recipe, and the curated recipe. Select features and fit encoders within the training fold. Record mean and per-fold macro F1, per-class precision and recall, and mean absolute error in age bands. Retain out-of-fold probabilities and predictions for comparing confusion matrices on the same respondents. Try class weighting as a separate change after choosing a feature recipe.
2. **Test one challenger at a time.** CatBoost is a categorical boosting alternative. A compact MLP is a course-aligned comparison. An ordinal classifier can learn cumulative cutoffs such as whether `AGE_RANGE > 5` and recover a probability for each original class from the ordered cutoffs. Rounded regression had a smaller average band error than the raw classifier but a lower macro F1, motivating a comparison that tracks both metrics. [CatBoost paper](https://papers.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html) · [Ordinal classification paper](https://researchcommons.waikato.ac.nz/server/api/core/bitstreams/66ed9342-a2ca-4edb-b27b-962bb6eed025/content)
3. **Try grouped age bands through hierarchical classification.** Class merging, also called target coarsening, combines adjacent bands. Example groups are `0–3`, `4–7`, `8–11`, and `12–15`. Choose boundaries using the original band definitions and training-side confusion patterns. Train a broad-band classifier and then a specialist within each band. Score every fine class by multiplying its broad-band probability by its conditional probability within the band. For example, a 60% chance of band `4–7` and a 40% chance of class `6` within that band give class `6` an overall probability of 24%. Grouping gives the first stage more examples per class. The fine-stage specialist still has 172 examples of class `1` across all labelled data. Compare the hierarchy with flat XGBoost on the original 16-class macro F1. Broad-band scores can also show which errors stay within a life stage.

## Methods from PL7 onward

| Practical | Role in the project |
| --- | --- |
| PL7 · Interpretability | Use held-out permutation importance and SHAP to inspect reliance on health answers, socioeconomic features, and survey routing. Explain individual flagged profiles in the report. |
| PL8 · MLP | Start with one small hidden layer, scaled numeric inputs, and early stopping. The first notebook’s one-hot encoding already produced about 2,500 inputs. Compare the MLP and XGBoost on the same folds and by age class. |
| PL9 · Clustering and autoencoders | Explore recurring health and lifestyle profiles. A small autoencoder can flag unusual combinations of answers. Compare those flags with age-prediction discrepancies to understand what each method finds. |
| PL10a · SVM | Try a linear SVM on sparse one-hot features as a challenger. An RBF SVM is also feasible to test at this size and takes more training and tuning time. |
| PL10b · Reinforcement learning | This assignment provides labelled examples for supervised learning and has no sequence of actions and rewards. |

PL6 already covers boosting and XGBoost is a project dependency. PL2, PL3, and PL5 inform the validation, data preparation, and feature engineering work.

## Profile anomalies and survey routing

In the labelled data, `PC1A` is `Não aplicável` for every row in classes `0–8` and for zero rows in classes `9–15`. The same pattern appears in several `PC` and `HA` fields and in `IN15`. The survey manual documents age-based routing for the personal-care questions. Removing these blocks and `IN15` reduced the raw XGBoost holdout score from 0.4104 to 0.3811. [Eurostat questionnaire and routing guidance](https://ec.europa.eu/eurostat/documents/3859598/10820524/KS-01-20-253-EN-N.pdf/2d66d5d7-b966-38ba-881a-a8f4b6d3f5e0)

For the report, audit the health and lifestyle feature set for age-gated fields and other direct age proxies. Score each labelled respondent using a model trained without that respondent. Use the direction and size of the discrepancy in age bands, account for uncertain predictions, and use SHAP to review selected cases. Present the flags as unusual profiles relative to the survey population.

## Move repeatable training into Python

- [`src/projeto/data.py`](src/projeto/data.py) is the starting point for loading inputs and defining feature recipes. Each recipe should apply the same transformations to validation and competition rows, with learned preprocessing fitted on training rows.
- [`src/projeto/train.py`](src/projeto/train.py) is the starting point for running named experiments on shared folds. Save the fold assignment or its reproducible specification, model settings, scores, and out-of-fold predictions. A submission run can refit the selected recipe on all labelled rows and validate the output against the [sample submission](data/raw/example_submission_10.csv).
- Keep [`notebooks/etapa1.ipynb`](notebooks/etapa1.ipynb) as the first-submission record. Use an analysis notebook to read saved predictions for confusion matrices, per-class errors, and profile explanations.

The first implementation milestone is one repeatable command that runs the depth-7 baseline and both promising XGBoost recipes on identical folds. Add the MLP and hierarchical models once they can use that comparison.
