"""Configuration for the arrears risk model.

Loaded from ``config/default.yaml`` by default. Environment variables
prefixed with ``ARM_`` override YAML values.

**Env-var naming rule.** Take the dotted path of a field in the config
tree, uppercase it, and join nested levels with double underscores
(``__``). The result is the env var that overrides that field.

Examples::

    config.training.random_state           ARM_TRAINING__RANDOM_STATE=7
    config.training.test_size              ARM_TRAINING__TEST_SIZE=0.25
    config.models.xgb.n_estimators         ARM_MODELS__XGB__N_ESTIMATORS=250
    config.models.lr.C                     ARM_MODELS__LR__C=0.5
    config.equity.children.weight          ARM_EQUITY__CHILDREN__WEIGHT=0.1
    config.paths.model_dir                 ARM_PATHS__MODEL_DIR=/tmp/models

The override precedence (highest to lowest) is: explicit kwargs to
``Config(...)``, then ``ARM_*`` environment variables, then YAML.

The split between YAML and pydantic exists so the file stays easy to
edit by hand, while pydantic adds typed validation, IDE autocomplete
in callers, and clear errors when YAML is malformed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

# Anchor for resolving relative paths in YAML. config.py lives at
# src/arrears_risk_model/config.py, so parents[2] is the repo root.
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default.yaml"


class _StrictModel(BaseModel):
    """Base for nested config sections — rejects unknown keys to catch typos."""

    model_config = ConfigDict(extra="forbid")


class Paths(_StrictModel):
    """Filesystem locations. Override via ``ARM_PATHS__<FIELD>=...``.

    Relative paths in YAML are resolved against the repo root by
    :meth:`resolved` (called by callers that need absolute paths).
    """

    household_data: Path = Field(description="Raw household_data.xlsx (input)")
    imd_data: Path = Field(description="Raw IMD25 .xlsx (input)")
    lewisham_geojson: Path = Field(description="Lewisham LSOA→ward geojson (input)")
    model_dir: Path = Field(description="Where train.py writes serialised pipelines + metadata")
    output_dir: Path = Field(description="Where predict.py writes ranked priority lists")

    def resolved(self, root: Path = REPO_ROOT) -> Paths:
        """Return a copy with relative paths resolved against ``root``."""
        return Paths(
            **{
                name: (root / value if not value.is_absolute() else value)
                for name, value in self.model_dump().items()
            }
        )


class ColumnConfig(_StrictModel):
    """Column-level configuration for the modelling pipeline.

    Groups every column-related setting in one place: which columns are
    inputs (continuous/binary/categorical/ordinal/engineered), which is
    the target, which are excluded (IDs, leakage), and which are sliced
    for fairness reporting.

    Override via ``ARM_COLUMNS__<FIELD>=...``. List-valued fields take a
    JSON array as the env-var value, e.g.
    ``ARM_COLUMNS__CONTINUOUS='["monthly_rent","income_after_costs"]'``.
    """

    continuous: list[str] = Field(description="Numeric features used as-is (scaled in LR pipeline)")
    binary: list[str] = Field(description="Recoded 0/1 features")
    categorical: list[str] = Field(description="Nominal features (one-hot for LR, ordinal for XGB)")
    ordinal: list[str] = Field(description="Features with meaningful ordering, treated as numeric")
    engineered: list[str] = Field(description="Features built in features.py from raw inputs")
    target: str = Field(description="Name of the binary target column")
    excluded: list[str] = Field(description="Columns dropped before modelling (IDs, leakage)")
    sensitive_features: list[str] = Field(
        description="Pre-pipeline columns sliced for fairness metrics in evaluation"
    )

    @property
    def all_input_features(self) -> list[str]:
        """All features fed to the model (post-engineering, excluding target)."""
        return self.continuous + self.binary + self.categorical + self.ordinal + self.engineered


class Imputation(_StrictModel):
    """Imputation strategy for continuous features. Override via
    ``ARM_IMPUTATION__<FIELD>=...``.

    Applies to every column listed under ``columns.continuous`` (and to
    the engineered continuous features). In practice ``ben_cap_amount``
    is the only one with NaNs in the observed source data.
    """

    continuous_imputation_strategy: Literal["median", "mean", "constant", "zero"] = Field(
        "median",
        description="How to fill missing values in continuous columns",
    )
    continuous_imputation_fill_value: float | None = Field(
        None,
        description="Constant used when strategy='constant'; ignored otherwise",
    )


class LRHyperparams(_StrictModel):
    """Logistic regression knobs. Override via ``ARM_MODELS__LR__<FIELD>=...``.

    Field names mirror sklearn's ``LogisticRegression`` constructor (1.8+ API).
    ``penalty`` was removed in sklearn 1.8; use ``l1_ratio`` instead:
    0.0 = L2, 1.0 = L1, 0 < l1_ratio < 1 = ElasticNet.
    """

    C: float = Field(1.0, gt=0, description="Inverse regularisation strength (smaller = more reg.)")
    l1_ratio: float = Field(
        0.0, ge=0, le=1,
        description="Mixing parameter: 0 = L2, 1 = L1, in-between = ElasticNet",
    )
    solver: str = Field("lbfgs", description="sklearn solver; lbfgs supports L2 only")
    max_iter: int = Field(1000, gt=0, description="Maximum solver iterations")
    class_weight: str | None = Field(
        "balanced",
        description="'balanced' adjusts for ~25%/75% target imbalance; None = no reweight",
    )


class XGBHyperparams(_StrictModel):
    """XGBoost knobs. Override via ``ARM_MODELS__XGB__<FIELD>=...``.

    Field names mirror xgboost's ``XGBClassifier`` constructor.
    ``scale_pos_weight`` is handled by :class:`XGBClassifierAutoSPW` at
    fit time, so it does not appear here.
    """

    n_estimators: int = Field(100, gt=0, description="Number of boosting rounds")
    max_depth: int = Field(6, gt=0, description="Maximum tree depth")
    learning_rate: float = Field(0.1, gt=0, description="Shrinkage applied to each round")
    subsample: float = Field(1.0, gt=0, le=1.0, description="Row subsample ratio per tree")
    colsample_bytree: float = Field(
        1.0, gt=0, le=1.0, description="Column subsample ratio per tree"
    )
    eval_metric: str = Field("logloss", description="Booster eval metric")


class Models(_StrictModel):
    """Model-by-model hyperparameters. Override via ``ARM_MODELS__<MODEL>__<FIELD>=...``."""

    lr: LRHyperparams = LRHyperparams()
    xgb: XGBHyperparams = XGBHyperparams()


class Training(_StrictModel):
    """Train/test split + cross-validation. Override via ``ARM_TRAINING__<FIELD>=...``."""

    test_size: float = Field(
        0.2, gt=0, lt=1, description="Held-out fraction for final evaluation"
    )
    cv_n_splits: int = Field(5, ge=2, description="K for stratified k-fold cross-validation")
    cv_stratify: bool = Field(True, description="Whether to stratify CV folds by the target")
    random_state: int = Field(42, description="Seed for split, CV shuffle, and model RNGs")


class Evaluation(_StrictModel):
    """Evaluation settings. Override via ``ARM_EVALUATION__<FIELD>=...``.

    Currently holds the decision threshold used to convert predicted
    probabilities into 0/1 labels for F1, precision, recall, and the
    fairness slices' selection-rate / TPR / FPR. Calibration uses
    probabilities directly and is unaffected.
    """

    threshold: float = Field(
        0.5,
        ge=0.0, le=1.0,
        description="Probability cutoff for held-out and fairness metrics",
    )
    calibration_n_bins: int = Field(
        10, ge=2, description="Bins used by the reliability diagram"
    )


class HyperparameterSearch(_StrictModel):
    """Grid search settings. Override via ``ARM_HYPERPARAMETER_SEARCH__<FIELD>=...``.

    Grids use sklearn estimator-parameter names *without* the ``clf__`` prefix —
    the prefix is added by :func:`tune_and_cross_validate` when wrapping the grid for
    GridSearchCV. Example for LR::

        lr_grid:
          C: [0.1, 1.0, 10.0]

    becomes ``{"clf__C": [0.1, 1.0, 10.0]}`` internally.
    """

    enabled: bool = Field(
        True, description="Run grid search at training time. Set False to use config defaults"
    )
    scoring: Literal["roc_auc", "pr_auc", "f1"] = Field(
        "roc_auc",
        description="Primary metric used to pick the best configuration during refit",
    )
    n_jobs: int = Field(
        -1, description="Parallel workers across (folds, params); -1 uses all cores"
    )
    lr_grid: dict[str, list] = Field(
        default_factory=dict, description="Grid for LR (sklearn param names, no clf__ prefix)"
    )
    xgb_grid: dict[str, list] = Field(
        default_factory=dict, description="Grid for XGB (sklearn param names, no clf__ prefix)"
    )


class EquityChildren(_StrictModel):
    """Children uplift — both the weight and the criteria for who counts.

    A household qualifies if its ``household_type`` is in ``household_types``,
    or (when ``include_fsm_eligible`` is true) if ``fsm_eligible == 1``.
    """

    weight: float = Field(0.05, description="Uplift added to predicted_proba")
    household_types: list[str] = Field(
        default_factory=lambda: ["Lone parent", "Couple with children"],
        description="household_type values that qualify",
    )
    include_fsm_eligible: bool = Field(
        True,
        description="If true, fsm_eligible == 1 also qualifies the household",
    )


class EquityDisability(_StrictModel):
    """Disability uplift. Triggered whenever ``disability == 1``."""

    weight: float = Field(0.05, description="Uplift added to predicted_proba")


class Equity(_StrictModel):
    """Additive prioritisation overlay. Override via ``ARM_EQUITY__<...>=...``.

    Composite score = predicted_probability + sum of applicable weights.
    Deliberately small and auditable per the original Section 6.4 framing —
    not a fairness model, a transparent value-judgement uplift. See
    ``docs/model_card.md``.
    """

    children: EquityChildren = EquityChildren()
    disability: EquityDisability = EquityDisability()


class Config(BaseSettings):
    """Top-level configuration. Use `load_config()` to construct."""

    model_config = SettingsConfigDict(
        yaml_file=str(DEFAULT_CONFIG_PATH),
        env_prefix="ARM_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="forbid",
    )

    paths: Paths
    columns: ColumnConfig
    imputation: Imputation = Imputation()
    models: Models = Models()
    training: Training = Training()
    evaluation: Evaluation = Evaluation()
    hyperparameter_search: HyperparameterSearch = HyperparameterSearch()
    equity: Equity = Equity()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Precedence (highest first): explicit init kwargs, env vars, YAML.
        return (
            init_settings,
            env_settings,
            YamlConfigSettingsSource(settings_cls),
        )


class _IsolatedConfig(Config):
    """Validation-only sibling of :class:`Config`: no settings sources.

    ``Config`` inherits from ``BaseSettings`` and its ``settings_customise_sources``
    pulls from environment variables and the shipped YAML alongside any
    init-supplied values. That's right for the no-arg path, but it makes
    ``Config.model_validate(data)`` silently merge ``data`` with values
    from ``default.yaml`` and ``ARM_*`` env vars — concealing missing
    fields in a custom YAML.

    This subclass keeps every field declaration from ``Config`` but
    disables every source except the explicit init kwargs, so the
    validation reflects exactly what the caller supplied.
    """

    # ``yaml_file=None`` clears the inherited path so pydantic-settings
    # does not warn about an unused YAML source.
    model_config = SettingsConfigDict(
        yaml_file=None,
        env_prefix="ARM_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="forbid",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings,)


def load_config(yaml_path: Path | str | None = None) -> Config:
    """Load and validate configuration.

    With no argument, reads the shipped ``config/default.yaml`` and applies
    environment overrides (``ARM_*``).

    With ``yaml_path``, loads that file *in isolation* — no defaults from
    ``default.yaml``, no ``ARM_*`` env overrides — and validates against
    the full schema. A custom YAML missing any required section therefore
    fails fast with a pydantic ``ValidationError`` rather than silently
    inheriting whichever defaults happen to ship.
    """
    if yaml_path is None:
        return Config()

    yaml_path = Path(yaml_path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Config file not found: {yaml_path}")

    with open(yaml_path) as f:
        data = yaml.safe_load(f) or {}
    return _IsolatedConfig(**data)
