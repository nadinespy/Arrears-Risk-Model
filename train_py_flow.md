# `train.py` — code flow

What happens when you run `arrears-train` (or `python -m arrears_risk_model.train`).

```
   $ arrears-train --config foo.yaml --model-dir /tmp/models
              │
              ▼
       main()                         (in train.py)
              │
              ├── argparse builds parser, parse_args() reads sys.argv
              │   → args.config, args.model_dir
              │
              ├── configure_logging()                  (sets stderr handler)
              │
              ├── config = load_config(args.config)    (Config object — all settings)
              │
              ├── if args.model_dir:
              │       config = config.model_copy(update={"paths": ...})
              │       (override paths.model_dir without editing YAML)
              │
              └── run_training(config)
                          │
                          ▼
                run_training(config) -> Path
                          │
              ┌───────────┴────────────────────────────────────────────┐
              │                                                        │
              ▼                                                        │
        paths = config.paths.resolved()  (relative → absolute)         │
              │                                                        │
              ▼                                                        │
        prepare_dataset(paths.household_data, paths.imd_data)          │
              │   │                                                    │
              │   ├── load_household_data → RawHouseholdSchema validate│
              │   ├── load_imd            → RawIMDSchema validate      │
              │   ├── verify_arrears_consistency (logs only)           │
              │   ├── join_imd            (left-join on lsoa21cd)      │
              │   └── recode_binaries     (Yes/No → 1/0)               │
              │       └── JoinedSchema validate                        │
              │                                                        │
              ▼                                                        │
        x_df = dataset.drop(columns=[target])                          │
        y    = dataset[target]                                         │
              │                                                        │
              ▼                                                        │
        train_test_split (stratified on y, test_size from config)      │
              │                                                        │
        ┌─────┴─────┐                                                  │
        │           │                                                  │
   x_train,y_train  x_test,y_test                                      │
                                                                       │
                                                                       │
        For each model_name in ("lr", "xgb"):                          │
        ────────────────────────────────────────────────────           │
              │                                                        │
              ├── pipeline = make_lr_pipeline(config) | make_xgb_pipeline(config)
              │              (sklearn Pipeline: preprocessor + classifier)
              │                                                        │
              ├── if hyperparameter_search.enabled and grid is non-empty:
              │       fitted, cv_res = tune_and_cross_validate(...)   │
              │       (GridSearchCV: stratified inner CV, refit best) │
              │       └── returns an already-fitted best_estimator    │
              │                                                        │
              │   else:                                                │
              │       cv_res = cross_validate_model(...)               │
              │       (sklearn cross_validate — fits/discards K clones)
              │       pipeline.fit(x_train, y_train)                   │
              │       (caller responsible for the final fit)           │
              │       fitted = pipeline                                │
              │                                                        │
              ├── evaluate_held_out(fitted, x_test, y_test, ...)       │
              │   → ROC-AUC, PR-AUC, F1, precision, recall (HeldOutResults)
              │                                                        │
              ├── compute_calibration(fitted, x_test, y_test, ...)     │
              │   → Brier score + reliability bins (CalibrationResults)│
              │                                                        │
              └── compute_fairness_metrics(fitted, x_test, y_test, ...)│
                  → per-slice TPR / FPR / precision / AUC (FairnessResults)
                                                                       │
        ────────────────────────────────────────────────────           │
                                                                       │
        Save artefacts                                                 │
              │                                                        │
              ├── timestamp = ISO compact UTC                          │
              ├── run_dir = paths.model_dir / timestamp                │
              ├── for each model:                                      │
              │     joblib.dump(fitted_pipeline, run_dir/<name>.joblib)│
              │                                                        │
              └── metadata.json: config snapshot + library versions    │
                                + all CV/held-out/calibration/fairness │
                                  results, JSON-serialised             │
                                                                       │
              ▼                                                        │
        return run_dir ◄───────────────────────────────────────────────┘
```

## Key decisions encoded in the flow

- **Dataset is loaded once** before splitting. The split is stratified on `y`.
- **Both models trained in the same loop** — same train/test split, same CV
  configuration. Their results are independent rows in `metadata.json`.
- **Two-branch evaluation path** (tuning vs no-tuning). With tuning, GridSearchCV
  returns an already-fitted estimator. Without, you have to call `.fit()` yourself
  on the full training set before evaluating on the held-out set. This is the
  asymmetry that justifies the explicit `pipeline.fit(...)` line in the `else`
  branch.
- **Held-out test set never participates in tuning or fitting** — only in the
  three evaluators at the end of the per-model block.
- **Per-fold scale_pos_weight (XGB only)**. Recomputed inside
  `XGBClassifierAutoSPW.fit()` from the `y` of whatever subset the cloned
  estimator is being fit on, so each CV fold gets its own value with no leak.
