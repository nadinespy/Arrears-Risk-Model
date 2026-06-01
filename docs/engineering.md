# Engineering overview

A working guide to the codebase for an engineer or data scientist joining the project. Assumes basic ML familiarity (train/test, cross-validation, classification metrics) and focuses on what's *project-specific*: the structure of this repo, the abstractions it picks, the trade-offs behind those picks, and what's deliberately out of scope.

If you want a higher-level framing of intended use, fairness considerations, and monitoring guidance, read [`model_card.md`](model_card.md) first. If you want to actually run training or prediction, the [`README`](../README.md) has the commands.

## Contents

1. [Problem framing](#problem-framing)
2. [System overview](#system-overview)
3. [Repository tour](#repository-tour)
4. [Data flow and schemas](#data-flow-and-schemas)
5. [Modelling decisions](#modelling-decisions)
6. [Training pipeline](#training-pipeline)
7. [Prediction pipeline](#prediction-pipeline)
8. [Configuration](#configuration)
9. [Testing](#testing)
10. [Reproducibility](#reproducibility)
11. [Out of scope](#out-of-scope)
12. [Extending the codebase](#extending-the-codebase)
13. [Key decisions](#key-decisions)

## Problem framing

The council wants to prioritise outreach to households at elevated risk of falling into rent arrears. The model produces a ranked list; caseworkers review each ranked household and decide who to contact. The model never makes an autonomous decision.

This shapes everything downstream:

- **It's a ranking problem, not a hard classification problem.** Precision/recall matter at the top of the list; the absolute calibrated probability matters less than the relative ordering.
- **Batch inference, not real-time.** Scoring runs on a monthly cadence (in production). There is no HTTP API or low-latency requirement.
- **Human-in-the-loop.** Every score is reviewed; downstream errors are caught by caseworkers, not by automated guardrails. That makes fairness slicing and calibration monitoring more important than a single accuracy number.
- **The training data is a non-random sample.** It covers ~14% of Lewisham dwellings — specifically households already known to the council's benefits/housing system. Anything the model learns is conditional on that population; the model card spells out the selection-bias implications.

## System overview

The architecture diagram is in [`architecture.png`](architecture.png) (source: [`architecture.dot`](architecture.dot)). Read it together with this section.

![architecture diagram](architecture.png)

There are five stages, two of which are described but not implemented in this repo.

**Implemented:**

1. **Data sourcing** — the `household_data.xlsx` snapshot is exported by the council's data team out of their housing management database. The IMD25 file is a static MHCLG download. We document where they come from but the export pipeline itself sits upstream of this repo.

2. **Training pipeline** (`arrears-train`) — loads + validates the two input files via pandera, joins them on `lsoa21cd`, recodes binaries, splits stratified train/test, fits both models (LR + XGBoost) with grid search and stratified inner CV, evaluates on the held-out test set, then refits both winning pipelines on the full dataset for production scoring. Artefacts land in `models/{timestamp}/`.

3. **Inference pipeline** (`arrears-predict`) — loads the most recent pipeline from `models/`, validates the fresh input data against the unlabelled schema, asserts the input's feature columns match what the model expects, scores every row, applies the equity overlay, and writes a ranked CSV to `outputs/`.

**Described, not implemented:**

4. **Orchestration** — Airflow / Prefect / GH Actions cron triggering scheduled retraining and scoring. We use the standalone CLIs in this repo; the orchestrator wiring is sketched in the diagram but isn't here.

5. **Production layer** — model registry (MLflow / Vertex AI), drift + fairness monitoring (Evidently / PSI / KS sliced metrics), retraining triggers. The repo includes hooks for what these would consume (`metadata.json` per run, equity overlay flags in the output CSV) but no monitoring service.

This split is honest about scope: the repo is a productionised training + batch inference pipeline; the platform layer above it is documented but left to whatever the deploying team standardises on.

## Repository tour

```
.
├── src/arrears_risk_model/
│   ├── __init__.py        # version + package marker
│   ├── config.py          # pydantic Config + load_config; pydantic-settings YAML + env-var override
│   ├── schemas.py         # pandera schemas (raw + joined, each in labelled/unlabelled flavours)
│   ├── data.py            # load, IMD join, binary recoding, consistency check
│   ├── features.py        # ColumnTransformer factories for LR and XGB; engineered total_shortfall
│   ├── models.py          # full sklearn Pipeline factories; XGBClassifierAutoSPW (per-fit scale_pos_weight)
│   ├── evaluate.py        # pydantic-typed result objects + CV/held-out/calibration/fairness functions
│   ├── train.py           # arrears-train CLI: orchestrates the full training run
│   ├── predict.py         # arrears-predict CLI: scoring with equity overlay and feature-match guard
│   └── logging_config.py  # single configure_logging() call wired by both CLIs
├── tests/                 # pytest suite, ~110 tests, runs on 50-row synthetic fixtures
├── config/default.yaml    # all tunable settings; pydantic validates this on load
├── notebooks/             # EDA, k-prototypes clustering, modelling notebooks (import from src/)
├── data/README.md         # data provenance and licence (the data files themselves are gitignored)
├── docs/
│   ├── architecture.dot   # Graphviz source for the diagram
│   ├── architecture.png   # rendered diagram
│   ├── model_card.md      # intended use, metrics, fairness, monitoring
│   └── engineering.md     # this file
└── .github/workflows/ci.yml  # ruff + pytest on push and PR to main
```

**The dependency direction is one-way:**

```
config → schemas → data → features → models → evaluate → train, predict
```

`config` and `schemas` are leaves; nothing in them imports from elsewhere in the package. `train` and `predict` are the entry points; nothing imports from them. This makes individual modules easy to test in isolation.

One non-standard choice worth flagging: `evaluate.py` returns typed pydantic result objects, not bare floats or dicts. That's what makes `metadata.json` round-trippable and what lets `train.py` serialise results without ad-hoc glue.

## Data flow and schemas

Three input files arrive on disk in `data/` (gitignored — see `data/README.md` for provenance):

```
household_data.xlsx          17,831 rows, 21 columns — the training snapshot
File_1_IoD2025_*.xlsx        33,755 LSOAs — IMD deprivation ranks/deciles
lewisham_lsoa_to_ward_*.geojson   choropleth lookup (used in notebooks only)
```

The data path through the code is:

```
load_household_data(path)  ─┐
                            ├─→ verify_arrears_consistency
                            ├─→ join_imd  ─→ recode_binaries  ─→ schema.validate
load_imd(path)             ─┘
```

Each step has a single responsibility:

| Step | What it does | Failure mode it catches |
|---|---|---|
| `load_household_data` | Reads xlsx; validates via `RawHouseholdSchema` (or `RawHouseholdSchemaUnlabelled`) | Wrong dtype, unknown category, malformed LSOA code, missing/extra column |
| `load_imd` | Reads xlsx; validates via `RawIMDSchema` | IMD rank out of range, malformed code, missing LSOA |
| `verify_arrears_consistency` | Cross-checks `arrears_flag == 'Yes' iff arrears_amount > 0` | Logs warning on mismatch; doesn't raise (small inconsistencies are normal in council data) |
| `join_imd` | Left-join household + IMD on `lsoa21cd`, `validate="many_to_one"` | Row inflation, unmatched LSOAs (raises if any household has no IMD attach) |
| `recode_binaries` | Maps `Yes`/`No` → `1`/`0`, `Disabled`/`Not disabled` → `1`/`0` | Stray casing (`yes`), unknown labels |
| `JoinedSchema.validate` | Final boundary check on the assembled frame | Anything not caught upstream — last guard before feature engineering |

Pandera schemas use `strict=True`, meaning unknown columns and missing required columns both raise. This catches *both* schema drift (upstream rename of a column) and silent column drops, surfacing them at the loading boundary rather than 200 lines downstream in feature engineering.

### Labelled vs. unlabelled schemas

There are two schemas at each layer:

- `RawHouseholdSchema` / `JoinedSchema` — labelled, includes `arrears_flag` (target) and `arrears_amount`. Used for training and evaluation.
- `RawHouseholdSchemaUnlabelled` / `JoinedSchemaUnlabelled` — drops both target columns. Used for production scoring of fresh exports, which generally don't carry labels.

`prepare_dataset(..., require_target: bool = True)` picks the right schema. `train.py` uses the default (True); `predict.py` passes False.

When `require_target=False` and the input file happens to *still* carry the target columns (e.g. you're scoring against a snapshot you also trained on), `load_household_data` silently drops them before validating against the unlabelled schema. This keeps the schema strict (so other unexpected columns still raise) while letting predict accept either flavour of input.

## Modelling decisions

### Two models trained side-by-side

We train **logistic regression** and **XGBoost** in the same run. LR is the interpretable baseline (and the calibration sanity check); XGB is the primary scorer.

Both share preprocessing where they can; they differ only where the model's assumptions differ:

| Step | LR | XGBoost |
|---|---|---|
| Continuous features | Impute → StandardScaler | Impute only (XGBoost is scale-invariant) |
| Binary 0/1 features | Passthrough | Passthrough |
| Categorical | OneHotEncoder (`handle_unknown='ignore'`) | OrdinalEncoder |
| Ordinal | OrdinalEncoder → StandardScaler | OrdinalEncoder |
| Engineered `total_shortfall` | Computed inside the pipeline, then treated as continuous | Same |

The categorical encoding split is the only material difference. LR needs one-hot because it can't learn ordering from arbitrary category integers; XGBoost finds its own splits across an integer range.

### Feature engineering inside the sklearn Pipeline

`total_shortfall = lha_shortfall_weekly + ben_cap_amount` is built by a `FunctionTransformer` step inside the same `Pipeline` as the ColumnTransformer; the joblib captures both. Inference loads the joblib and calls `predict_proba` — there is no separate inference-time feature path that could drift out of sync with training.

### Imputation: median for all continuous features

`ben_cap_amount` is the only continuous column with any NaNs (1 row of 17,831 in the observed data). The pipeline uses **median imputation** for every continuous feature.

The reasoning: `ben_cap_amount` is "amount of benefit cap applied", with `0` as a populated value meaning *not capped*. So `0` already explicitly encodes the "no cap" state — a NaN there is missing data, not a structural absence. Median is the conservative fill for an unknown numeric value.

Configurable via `config.imputation.continuous_imputation_strategy` — supports `median` (default), `mean`, `zero`, or `constant` with a `fill_value`.

### XGBoost: per-fit `scale_pos_weight`

The positive class (in arrears) is ~25% of households; vanilla XGBoost would over-predict the majority class. `XGBClassifierAutoSPW` (in `models.py`) overrides `.fit()` to recompute `scale_pos_weight = n_neg / n_pos` from whatever `y` the estimator is being fit on — so each cross-validation fold derives its own value from its own training portion. No leakage from test rows into the imbalance correction.

### Equity overlay

After predict, the model's probability is adjusted by a small additive overlay:

```
composite_score = predicted_probability
                + equity.children.weight  (if household qualifies)
                + equity.disability.weight (if disability == 1)
```

Weights are 0.05 each, configured in `config/default.yaml`. The framing is explicit (see model card): this is a *transparent value-judgement uplift*, not a statistical adjustment or a fairness guarantee. The additive form means the score remains close to the underlying probability when no weights apply, so it stays roughly interpretable.

The trade-off: the composite score is meaningful only if the underlying probability is reasonably calibrated. Brier score is tracked at training time; if it gets bad the overlay becomes harder to defend.

## Training pipeline

This is what happens when you run `arrears-train` (or `python -m arrears_risk_model.train`).

```
$ arrears-train --config foo.yaml --model-dir /tmp/models
       │
       ▼
main()                                        (train.py)
       ├── argparse → args.config, args.model_dir
       ├── configure_logging()
       ├── config = load_config(args.config)
       ├── if args.model_dir: override paths.model_dir on the config
       └── run_training(config)
                 │
                 ▼
       run_training(config) -> Path
                 │
                 ▼
       prepare_dataset(household_path, imd_path)
             load → consistency check → join → recode → JoinedSchema validate
                 │
                 ▼
       x_df = dataset.drop(columns=[target]);  y = dataset[target]
                 │
                 ▼
       train_test_split(x_df, y, stratify=y, test_size, random_state)
                 │
            ┌────┴────┐
            ▼         ▼
       x_train,    x_test,
       y_train     y_test
                 │
       For each model_name in ("lr", "xgb"):
       ─────────────────────────────────────────────────
            ├── pipeline = make_lr_pipeline | make_xgb_pipeline
            │
            ├── if hyperparameter_search.enabled and grid is non-empty:
            │       fitted, cv_res = tune_and_cross_validate(...)
            │       (GridSearchCV: stratified inner CV; returns refit best_estimator_)
            │   else:
            │       cv_res = cross_validate_model(...)   # scores only
            │       pipeline.fit(x_train, y_train)       # caller does the final fit
            │       fitted = pipeline
            │
            ├── held_out_res    = evaluate_held_out(fitted, x_test, y_test, ...)
            ├── calibration_res = compute_calibration(fitted, x_test, y_test, ...)
            ├── fairness_res    = compute_fairness_metrics(fitted, x_test, y_test, ...)
            │
            └── fitted.fit(x_df, y)        # REFIT ON FULL DATASET for production
                                           # held_out_res above stays the honest estimate
       ─────────────────────────────────────────────────
                 │
                 ▼
       Save artefacts:
            ├── run_dir = paths.model_dir / {timestamp}
            ├── for each model: joblib.dump(fitted_pipeline, run_dir/<name>_pipeline.joblib)
            └── metadata.json: trained_at, n_train, n_test, n_production_fit, features,
                               target, config snapshot, library versions, CV +
                               held-out + calibration + fairness results
                 │
                 ▼
       return run_dir
```

### Refit on the full dataset

After held-out evaluation, the winning pipeline is refit on the full dataset (train + test); that fit is what `joblib.dump` writes. `metadata.json` keeps the two numbers separate: `n_train` is what held-out metrics were computed against, `n_production_fit` is what the saved pipeline was fit on. If you see them differ, that's the reason.

### Key invariants

- **Dataset is loaded once before splitting.** Stratified split, seeded by `config.training.random_state`.
- **Both models trained in the same loop.** Same split, same CV folds. Independent rows in `metadata.json["results"]`.
- **Held-out test set never participates in tuning or CV.** GridSearchCV's inner folds are taken from `x_train` only. Only `evaluate_held_out`, `compute_calibration`, and `compute_fairness_metrics` see `x_test`.
- **The final production refit *does* see the held-out test set.** This is intentional and separate from the eval — see above.
- **Per-fold `scale_pos_weight` (XGB only).** Recomputed in `XGBClassifierAutoSPW.fit()` from the `y` of the subset being fit on.

## Prediction pipeline

`arrears-predict` is intentionally thinner than train:

```
$ arrears-predict --input /data/2026-05-01.xlsx --model xgb
       │
       ▼
main()                                       (predict.py)
       ├── argparse → args.config, args.model, args.input, ...
       ├── configure_logging()
       ├── config = load_config(args.config); override paths from CLI flags
       └── run_prediction(config, model_name=args.model)
                 │
                 ▼
       run_prediction(config, model_name) -> Path
                 │
                 ├── load_latest_model(model_dir, model_name)
                 │      → returns (pipeline, metadata, run_dir)
                 │
                 ├── prepare_dataset(..., require_target=False)
                 │      → loads via the unlabelled schema; strips arrears_flag /
                 │        arrears_amount if present
                 │
                 ├── _verify_features_match(metadata, x_df)
                 │      → raises RuntimeError if input is missing any non-engineered
                 │        feature the trained model expects
                 │
                 ├── predicted_proba = pipeline.predict_proba(x_df)[:, 1]
                 │
                 ├── composite_score = apply_equity_overlay(predicted_proba, x_df, config)
                 │      → +equity.children.weight where household_type qualifies
                 │        (or fsm_eligible == 1 when include_fsm_eligible is true)
                 │      → +equity.disability.weight where disability == 1
                 │
                 ├── sort descending by composite_score; rank = index + 1
                 │
                 └── write outputs/{timestamp}_predictions.csv
                       columns: reference, predicted_proba, composite_score, rank
```

### The feature-match guard

`_verify_features_match` compares the input's columns against `metadata["features"]` (minus the engineered features, which are built inside the pipeline from raw inputs). If anything required is missing, predict raises with a clear message before scoring.

This catches the stale-model scenario: train v1 on features `[A, B, C]`, then months later the council's export renames `B` to `B2`. Without the guard, sklearn would either raise a less informative error at `predict_proba` time or — worse — silently align by some other mechanism and produce wrong scores. With the guard, predict refuses to score and tells you what's missing.

## Configuration

`config/default.yaml` holds every tunable setting. `pydantic-settings` validates it on load and adds:

- **Type safety.** A `random_state: int = Field(42)` field will reject a string in the YAML.
- **Range constraints.** Fields like `test_size: float = Field(0.2, gt=0, lt=1)` enforce the range.
- **Strict mode (`extra="forbid"`).** Typos in YAML keys (e.g. `trainingg:`) raise rather than silently ignoring the section.
- **Environment-variable overrides.** Any field is overridable at runtime via an `ARM_`-prefixed env var, using `__` as the nested delimiter:
   ```
   ARM_TRAINING__RANDOM_STATE=7         arrears-train
   ARM_MODELS__XGB__N_ESTIMATORS=250    arrears-train
   ARM_PATHS__MODEL_DIR=/tmp/runs       arrears-train
   ```

### Override precedence (highest first)

1. Explicit kwargs to `Config(...)`
2. `ARM_*` environment variables
3. YAML file

### `_IsolatedConfig` — a subtle correctness fix

`load_config()` with no argument reads `default.yaml` and applies `ARM_*` env overrides — straightforward pydantic-settings behaviour.

`load_config(custom_yaml_path)` is *not* straightforward, because pydantic-settings by default merges sources. If you supply a custom YAML that omits a required section, pydantic would silently fill in that section from `default.yaml` (and let `ARM_*` env vars override too) — concealing the omission. Failure mode: someone writes a `custom.yaml` for an experiment, forgets `columns.sensitive_features`, runs training, and unknowingly inherits the default sensitive features without realising.

`_IsolatedConfig` is a subclass that overrides `settings_customise_sources` to use *only* explicit init kwargs — no YAML source, no env vars. So `load_config(custom_path)` reflects exactly what's in `custom_path`, and a missing required field raises a `ValidationError`.

`tests/test_config.py` has regression tests for this: `test_custom_yaml_does_not_merge_with_default`, `test_custom_yaml_does_not_pick_up_env_vars`.

## Testing

110 tests live under `tests/`. The suite runs in ~40 seconds on a laptop.

**Fixtures are synthetic.** `tests/conftest.py` builds a 50-row household frame and a matching IMD frame from a seeded `numpy.random.Generator`. Real data isn't required — CI runs on a fresh GitHub runner that never sees `household_data.xlsx`. The fixture deliberately injects one NaN in `ben_cap_amount` to mirror the one observed in the real data, so any code that assumes no nulls fails the suite.

**Test layout:**

| File | What it covers |
|---|---|
| `test_config.py` | Pydantic validation, env-var override precedence, the `_IsolatedConfig` contract |
| `test_schemas.py` | Pandera strictness, labelled vs. unlabelled schemas |
| `test_data.py` | Loaders, IMD join, recoding, consistency check, `prepare_dataset` e2e (both labelled and unlabelled paths) |
| `test_features.py` | LR and XGB preprocessors fit/transform; engineered feature; unseen-category handling |
| `test_models.py` | Full pipeline fit/predict/serialise round-trip; per-fit `scale_pos_weight` |
| `test_evaluate.py` | All five evaluation functions on the synthetic fixture |
| `test_train.py` | End-to-end `run_training`; metadata content; refit-on-full assertions |
| `test_predict.py` | End-to-end `run_prediction`; equity overlay; feature-match guard; `--input` flag |

**Where coverage is thin:**

- No real-data integration test. The whole suite is on 50 synthetic rows; nothing exercises the full 17,831-row dataset.
- No fairness threshold testing. We compute fairness slices in `evaluate.py` but don't have tests that assert specific TPR/FPR gaps stay within tolerance.
- No drift simulation. There's no test that loads a "drifted" frame and checks the feature-match guard fires (it's covered by a unit test, not an end-to-end one).

## Reproducibility

Four mechanisms together make a run reproducible:

1. **Seeded train/test split.** `train_test_split(..., random_state=config.training.random_state)` — same seed, same split.
2. **Seeded estimators.** Both LR and XGB take `random_state` from config.
3. **Library versions in metadata.** `metadata.json` records the exact versions of `scikit-learn`, `xgboost`, `pandas`, and `numpy` at training time. If a future re-run produces different numbers, the version diff is the first thing to check.
4. **Full preprocessing in the joblib.** As noted earlier, the joblib captures the fitted preprocessor (imputers, scalers, encoders) along with the classifier — so prediction is deterministic given the same input.

`metadata.json` is the single audit artefact per run. Its top-level keys:

```
trained_at           ISO compact timestamp (also the run_dir name)
n_train, n_test      held-out evaluation split sizes
n_production_fit     row count the saved pipeline was fit on
features             list of feature names the pipeline expects
target               name of the target column at training time
config               full pydantic config, JSON-dumped
library_versions     dict of pinned versions at runtime
results              {lr, xgb} × {cv, held_out, calibration, fairness}
```

The model registry is the filesystem: each `models/{timestamp}/` directory is a self-contained record. `load_latest_model` in `predict.py` uses lexicographic sort over the timestamps to find the latest run.

## Out of scope

Things you'd add for a real production deployment, in rough priority order:

1. **Orchestration.** A scheduler (Airflow, Prefect, GitHub Actions cron) triggering monthly retraining and weekly scoring. The repo's CLIs (`arrears-train`, `arrears-predict`) are designed to drop into a scheduled job.
2. **Model registry with promotion.** MLflow or Vertex AI. Current state: filesystem directory per run. You'd want explicit `dev → staging → prod` stages, lineage from data to model to scored CSV, and rollback.
3. **Drift monitoring.** Evidently or a similar tool, computing PSI per feature and KS on the score distribution against a training baseline. The retrain-gate thresholds in the architecture diagram (PSI > 0.25 on ≥ 2 features; ROC-AUC drop > 0.05) need a service to compute them.
4. **Fairness monitoring.** The same sliced metrics we compute at training time, run on each batch's scores. Currently a notebook, not a service.
5. **Real-time inference.** If the use case ever shifts to scoring on demand (a caseworker submits a household and gets a score), a FastAPI wrapper around `predict_proba`. Probably a separate service so the batch CLI doesn't change.
6. **Feature store.** If multiple downstream models start using the same household features, a feature store would let them share definitions. Out of scope while there's only one model.
7. **Better data sourcing.** Currently we expect `household_data.xlsx` on disk. A real deployment would pull from the council's database directly (or from a cloud bucket the data team writes to).

The architecture diagram marks these explicitly with dashed edges so the boundary between "in this repo" and "described but not here" is visible at a glance.

## Extending the codebase

### Adding a new feature

1. Add the column to `data/household_data.xlsx` (or wherever the source lives) and update `data/README.md`.
2. Add the column to the appropriate schema in `schemas.py` — both the labelled and unlabelled variants, if it's not a target column.
3. Add the column to `config/default.yaml` under the right group (`continuous`, `binary`, `categorical`, `ordinal`, `engineered`).
4. Update `conftest.py` to include the column in `raw_household_df` so tests cover it.
5. Run `pytest`; the schema tests will tell you if anything else is off.

### Adding a new model

1. Add a `make_<name>_pipeline(config)` factory in `models.py`, mirroring `make_lr_pipeline` / `make_xgb_pipeline`.
2. Add hyperparameter knobs to `config.py` (a new `<name>Hyperparams` class) and wire them into the `Models` container.
3. Add `<name>_grid` to `HyperparameterSearch` if you want it tunable.
4. In `train.py`, add `("<name>", make_<name>_pipeline(config), config.hyperparameter_search.<name>_grid)` to the `model_specs` list.
5. Add an entry for the new model under `config/default.yaml -> models:` with default hyperparameters.

### Adding a new metric

1. Add a new pydantic result class in `evaluate.py` (e.g. `LiftResults(_ResultBase)`).
2. Write the computation function (e.g. `compute_lift(fitted, x_test, y_test, ...)` returning `LiftResults`).
3. Call it from the per-model loop in `train.py`; add it to `all_results[model_name]`.
4. Update `metadata.json` serialisation block to include the new field.

CI will catch obvious mistakes (failing types, ruff lint, broken tests) but won't catch semantic regressions in metric meaning — be explicit in docstrings about what the metric represents and how it's computed.

## Key decisions

Capturing the reasoning behind the choices that aren't obvious from the code. If you're tempted to reverse one, this is the prior art.

### Why two models, not one
LR is the interpretable baseline; XGB is the primary scorer. We carry both because we want LR's defensibility ("here's why this household ranks high") when stakeholders ask, even though XGB ranks better. The cost (one more pipeline trained per run, ~20% extra training time) is small enough that keeping it is cheap insurance.

### Why median imputation, not zero
`ben_cap_amount = 0` is already a populated value meaning "household not subject to cap". So a NaN there is *missing data*, not a structural zero. Median is the conservative fill. Only one row in 17,831 has NaN, so the numerical effect is negligible; the reasoning matters more than the value.

### Why pandera with `strict=True`
Catches schema drift at the loading boundary, not at feature engineering. A column rename upstream shows up as a clear `SchemaError` instead of an opaque `KeyError` 200 lines downstream.

### Why two schemas per layer (labelled + unlabelled)
Training needs the target column; production scoring usually doesn't have it. Two schemas mean both contracts are explicit, and the unlabelled one stays strict for other column drift.

### Why `_IsolatedConfig` for custom YAML
Default pydantic-settings merges sources, which silently fills in missing fields from `default.yaml`. For a custom YAML this is wrong — the operator wants exactly what they put in the file, with omissions raising. `_IsolatedConfig` enforces that.

### Why per-fit `scale_pos_weight` for XGB
Vanilla XGBoost would compute `scale_pos_weight` once on the full training set and reuse it across CV folds — a subtle leak when reporting CV scores. `XGBClassifierAutoSPW` recomputes it per fit so each fold derives its own from its own training portion.

### Why the equity overlay is additive, not embedded in the loss
Two reasons. First, transparency: the overlay is a policy choice, not a statistical adjustment. Keeping it outside the model means the council can audit and adjust the weights without retraining. Second, separation of concerns: the model estimates risk, the policy layer applies the value judgement. Combining them obscures both.
