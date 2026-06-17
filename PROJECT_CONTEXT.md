# CreditScore Project Context

Last updated: 2026-06-17

This file is the persistent project memory. At the start of future sessions, read it first and keep it updated after meaningful changes, runs, scores, file layout changes, or modeling decisions.

## Goal

Hackathon task from `Zadacha/Zadacha.md`: build a binary credit scoring model that predicts client default probability from credit history records.

Primary metric: ROC-AUC.

Submission format: CSV with columns:

```csv
id,flag
```

`flag` must be a probability-like score for default class `1`.

## Data

All official data is stored in `Zadacha/data_from_org/`.

Files:

- `train_data.parquet`: train credit history records.
- `test_data.parquet`: test credit history records.
- `train_target.csv`: train target, columns `id`, `flag`.
- `sample_submission.csv`: required submission id order and example format.

Verified dataset facts:

- `train_data.parquet`: 18,317,016 rows, 2,100,000 unique ids, 61 columns.
- `test_data.parquet`: 7,845,701 rows, 900,000 unique ids, 61 columns.
- Train/test parquet schemas match exactly.
- All parquet columns are `int64`.
- No nulls in train/test parquet.
- Train ids fully match `train_target.csv`.
- Test ids fully match `sample_submission.csv`.
- Train/test ids do not overlap.
- Target distribution in `train_target.csv`:
  - class `0`: 2,025,491
  - class `1`: 74,509
  - positive rate: about 3.55%
- Records per id:
  - train mean: about 8.72
  - train median: 7
  - train q90: 18
  - train q99: 26
  - train max: 55
  - test max: 58

Important columns:

- `id`: application/client identifier. Higher id means later application date according to task text.
- `rn`: order of credit product in credit history. Higher rn means newer product.
- `pre_*`: binned numeric credit attributes.
- `is_zero_*`: binary flags.
- `enc_paym_0..enc_paym_24`: encoded monthly payment statuses.
- `enc_loans_*`: encoded categorical credit attributes.
- `pclose_flag`, `fclose_flag`: binary flags.

Most features are already low-cardinality bins/categories, so the baseline approach is id-level aggregation plus gradient boosting.

## Environment

Local Python environment:

- Virtual environment: `.venv/`
- Python: 3.12.10
- Jupyter kernel: `credit-score`, display name `CreditScore (.venv)`

Key installed packages verified:

- `numpy 2.4.6`
- `pandas 3.0.3`
- `polars 1.41.2`
- `pyarrow 24.0.0`
- `duckdb 1.5.4`
- `scikit-learn 1.9.0`
- `scipy 1.17.1`
- `catboost 1.2.10`
- `lightgbm 4.6.0`
- `xgboost 3.2.0`
- `optuna 4.9.0`
- `matplotlib 3.11.0`
- `seaborn 0.13.2`
- `plotly 6.8.0`
- `jupyterlab 4.5.8`

Activate environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Project Layout

Planned/current working layout:

- `PROJECT_CONTEXT.md`: this persistent project memory.
- `Zadacha/`: original task statement and data.
- `src/make_features.py`: builds id-level train/test feature tables.
- `src/train_baseline.py`: trains first LightGBM baseline and saves model/metadata.
- `src/predict.py`: creates a submission from saved model and test features.
- `features/`: generated parquet feature tables and feature metadata.
- `models/`: trained model bundles, validation predictions, metrics.
- `submissions/`: generated CSV submissions.
- `notebooks/`: optional EDA notebooks.

Generated artifacts can be recreated from scripts and may be large.

## Git Repository

Local git repository was initialized on 2026-06-17.

- Initial commit: `11ccddc` (`Initial credit scoring baseline`)
- Current default branch after `git init`: `master`
- Tracked content: source code, task statement, requirements, project context, git config files.
- Ignored content: `.venv/`, official raw data in `Zadacha/data_from_org/`, generated features, models, debug artifacts, and submissions.
- Remote repository: `git@github.com:iceman2146/AlphaCreditScore.git`
- `master` is configured to track `origin/master`.

## Baseline Plan

First reproducible baseline:

1. Build id-level features from parquet.
2. Join train features with `train_target.csv`.
3. Train LightGBM with stratified validation split.
4. Measure validation ROC-AUC.
5. Train/save the model bundle.
6. Predict test ids and write submission in `sample_submission.csv` order.

Feature approach:

- General per-id aggregations for each record-level column: min, max, mean, std, number of unique values.
- Latest credit record features using max `rn`.
- Frequency features for important low-cardinality delinquency, payment, categorical, and flag columns.
- Row-level derived payment-history features from `enc_paym_0..24`.
- Row-level derived overdue/utilization flags from existing `is_zero_*` columns.
- Recent-history aggregates over the last 3 and last 5 credit records for selected important columns.

Default model:

- `lightgbm.LGBMClassifier`
- CPU training
- Stratified holdout validation
- ROC-AUC as primary metric
- Early stopping

## Commands

Build full features:

```powershell
.\.venv\Scripts\python .\src\make_features.py
```

Build debug features on a row sample:

```powershell
.\.venv\Scripts\python .\src\make_features.py --debug-rows 200000 --out-dir features_debug
```

Train baseline:

```powershell
.\.venv\Scripts\python .\src\train_baseline.py
```

Train quick debug model:

```powershell
.\.venv\Scripts\python .\src\train_baseline.py --features-path features_debug\train_features.parquet --max-train-rows 200000 --n-estimators 300
```

Create submission:

```powershell
.\.venv\Scripts\python .\src\predict.py
```

Run LightGBM with time-based validation:

```powershell
.\.venv\Scripts\python .\src\train_baseline.py --model-name lgbm_time_baseline.joblib --validation-strategy time
```

Run CatBoost with time-based validation:

```powershell
.\.venv\Scripts\python .\src\train_catboost.py --model-name catboost_time_baseline_200.joblib --validation-strategy time --iterations 200 --early-stopping-rounds 40 --log-period 10
```

Build v2 features with aggressive recent-rn windows:

```powershell
.\.venv\Scripts\python .\src\make_features.py --out-dir features_v2
```

Blend validation predictions:

```powershell
.\.venv\Scripts\python .\src\blend_valid_predictions.py --name blend_lgbm_time_v2_catboost_time200 --prediction lgbm_v2=models\lgbm_time_v2_valid_predictions.parquet --prediction catboost_200=models\catboost_time_baseline_200_valid_predictions.parquet
```

## Current Results

Baseline v1 completed on 2026-06-17.

- Feature build:
  - command: `.\.venv\Scripts\python .\src\make_features.py`
  - train features: `features/train_features.parquet`
  - test features: `features/test_features.parquet`
  - train rows: 2,100,000
  - test rows: 900,000
  - feature columns: 793
  - train feature file size: about 948 MB
  - test feature file size: about 406 MB
  - elapsed: about 7.9 minutes total
- Model:
  - command: `.\.venv\Scripts\python .\src\train_baseline.py`
  - model path: `models/lgbm_baseline.joblib`
  - metrics path: `models/lgbm_baseline_metrics.json`
  - validation predictions: `models/lgbm_baseline_valid_predictions.parquet`
  - validation split: stratified holdout, 20%, seed 42
  - model: LightGBM GBDT, CPU
  - validation ROC-AUC: 0.7635174181966684
  - best iteration: 660
  - elapsed: about 13.3 minutes
- Submission:
  - command: `.\.venv\Scripts\python .\src\predict.py`
  - submission path: `submissions/lgbm_baseline.csv`
  - rows: 900,000
  - elapsed: about 49 seconds
- Platform result:
  - reported score: 76.076
  - interpreted ROC-AUC: 0.76076
  - local holdout ROC-AUC was 0.763517, so validation is close to public score

Time-validation and v2 feature experiments completed on 2026-06-17:

- Time split definition:
  - train: lower/earlier ids, `id` 0..2,399,858
  - valid: higher/later ids, `id` 2,399,859..2,999,999
  - train rows: 1,680,000
  - valid rows: 420,000
  - train positive rate: 0.036084
  - valid positive rate: 0.033067
- LightGBM v1 on 793 features:
  - command: `.\.venv\Scripts\python .\src\train_baseline.py --model-name lgbm_time_baseline.joblib --validation-strategy time`
  - metrics path: `models/lgbm_time_baseline_metrics.json`
  - validation ROC-AUC: 0.7388541979049752
  - best iteration: 706
  - elapsed: about 12.9 minutes
- CatBoost v1 on the same 793 features:
  - command: `.\.venv\Scripts\python .\src\train_catboost.py --model-name catboost_time_baseline_200.joblib --validation-strategy time --iterations 200 --early-stopping-rounds 40 --log-period 10`
  - metrics path: `models/catboost_time_baseline_200_metrics.json`
  - validation ROC-AUC: 0.7207018629619371
  - best iteration: 199
  - elapsed: about 7.0 minutes
  - note: weaker than LightGBM; 200 iterations still improving, but not close enough yet to help an ensemble
- V2 aggressive recent-rn features:
  - code change: `src/make_features.py` now uses `rn_from_last` and recent windows 1, 2, 3, 5, 10 for selected delinquency/utilization/payment-derived columns
  - output dir: `features_v2/`
  - train rows: 2,100,000
  - test rows: 900,000
  - feature columns: 1,192
  - train feature file size: about 1.38 GB
  - test feature file size: about 590 MB
  - elapsed: about 9.6 minutes total
- LightGBM v2 on 1,192 features:
  - command: `.\.venv\Scripts\python .\src\train_baseline.py --features-path features_v2\train_features.parquet --model-name lgbm_time_v2.joblib --validation-strategy time`
  - metrics path: `models/lgbm_time_v2_metrics.json`
  - validation ROC-AUC: 0.7401508045167478
  - best iteration: 727
  - elapsed: about 31.4 minutes
  - gain over LightGBM v1 time validation: about +0.00130 ROC-AUC
- LightGBM v2 + CatBoost v1 validation blend:
  - command: `.\.venv\Scripts\python .\src\blend_valid_predictions.py --name blend_lgbm_time_v2_catboost_time200 --prediction lgbm_v2=models\lgbm_time_v2_valid_predictions.parquet --prediction catboost_200=models\catboost_time_baseline_200_valid_predictions.parquet`
  - metrics path: `models/blend_lgbm_time_v2_catboost_time200_metrics.json`
  - best blend ROC-AUC: 0.7401508045167478
  - best weights: LightGBM v2 = 1.0, CatBoost = 0.0
  - conclusion: this CatBoost model does not improve the validation ensemble

Important modeling interpretation:

- Random stratified holdout was 0.7635 and public score for the first submission was 0.76076.
- Time-based validation is much harsher at about 0.739-0.740, probably because later ids have a lower positive rate and distribution drift.
- Use time validation for robustness checks and feature/model comparison, but final submission training still needs a deliberate strategy: either random holdout model as before, refit on all train with chosen iteration count, or a time-aware ensemble.
- Do not start Optuna before choosing this final training/submission strategy.

Known debug run:

- `features_debug/` was created from `--debug-rows 200000`.
- Debug LightGBM on partial ids reached ROC-AUC about 0.6995.
- Debug submission intentionally failed against full `sample_submission.csv` because debug features cover only a subset of test ids. This is expected and not an issue for the full pipeline.

Update this section after every serious future run:

- feature build date/time
- model parameters
- validation ROC-AUC
- model path
- submission path
- notes about runtime or issues

## Working Rules For Future Sessions

- Read this file before making project decisions.
- Keep original data in `Zadacha/data_from_org/` unchanged.
- Do not edit generated parquet/csv/model artifacts manually.
- Prefer reproducible scripts over one-off notebook-only logic.
- Use `polars` for large parquet aggregation.
- Use CPU baseline first; GPU is not part of the default path.
- Update this file whenever a new score, artifact, command, or important modeling decision appears.
