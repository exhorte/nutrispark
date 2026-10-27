"""Model pipelines and the experiment grid.

Every candidate is an ``imblearn.pipeline.Pipeline`` of ``StandardScaler -> [SMOTE] -> model``.
Because SMOTE sits *inside* the pipeline, it is fitted/applied only on the training portion
handed to ``fit`` and is skipped by ``predict``/``predict_proba``: validation, test and
production rows are never resampled.

Imbalance strategies (one lever at a time):

* ``none``           natural distribution, no weighting;
* ``class_weight``   cost-sensitive learning, no synthetic rows;
* ``smote``          SMOTE on the training portion, no weighting;
* ``smote_class_weight``  both at once. **Never part of the default grid**: it is an explicit,
  separately-labelled experiment (``--include-combined``) that reproduces the legacy notebook.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from . import config

MODELS = ("dummy", "logreg", "rf", "xgb")
STRATEGIES = ("none", "class_weight", "smote", "smote_class_weight")

MODEL_LABELS = {
    "dummy": "Dummy (prior)",
    "logreg": "Logistic Regression",
    "rf": "Random Forest",
    "xgb": "XGBoost",
}
STRATEGY_LABELS = {
    "none": "No rebalancing",
    "class_weight": "Class weights",
    "smote": "SMOTE",
    "smote_class_weight": "SMOTE + class weights (combined)",
}


class BalancedXGBClassifier(XGBClassifier):
    """XGBClassifier whose ``scale_pos_weight`` is set to ``n_negative / n_positive`` at fit time.

    The ratio must come from the rows actually passed to ``fit`` (a training fold), which a
    constructor argument computed up-front on the whole training set would not guarantee.
    """

    def fit(self, X, y, **kwargs):  # noqa: D401 - sklearn signature
        y_arr = np.asarray(y)
        n_pos = int((y_arr == 1).sum())
        n_neg = int(len(y_arr) - n_pos)
        self.set_params(scale_pos_weight=n_neg / max(n_pos, 1))
        return super().fit(X, y, **kwargs)


@dataclass(frozen=True)
class ExperimentConfig:
    model: str
    strategy: str
    group: str  # "baseline" | "strategy" | "combined"

    @property
    def id(self) -> str:
        return f"{self.model}__{self.strategy}"

    @property
    def label(self) -> str:
        return f"{MODEL_LABELS[self.model]} — {STRATEGY_LABELS[self.strategy]}"


def supported(model: str, strategy: str) -> bool:
    if model == "dummy":
        return strategy == "none"
    return model in MODELS and strategy in STRATEGIES


def _estimator(model: str, strategy: str, profile: config.Profile, seed: int):
    weighted = strategy in ("class_weight", "smote_class_weight")
    if model == "dummy":
        return DummyClassifier(strategy="prior")
    if model == "logreg":
        return LogisticRegression(
            class_weight="balanced" if weighted else None, random_state=seed, **config.LOGREG_PARAMS
        )
    if model == "rf":
        return RandomForestClassifier(
            n_estimators=profile.rf_trees,
            class_weight="balanced" if weighted else None,
            n_jobs=-1,
            random_state=seed,
        )
    if model == "xgb":
        cls = BalancedXGBClassifier if weighted else XGBClassifier
        return cls(
            n_estimators=profile.xgb_trees,
            learning_rate=config.XGB_LEARNING_RATE,
            max_depth=config.XGB_MAX_DEPTH,
            tree_method="hist",
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=seed,
        )
    raise ValueError(f"Unknown model '{model}'. Choose from {MODELS}.")


def build_pipeline(
    model: str,
    strategy: str = "none",
    *,
    profile: config.Profile | str = "full",
    random_state: int = config.RANDOM_STATE,
) -> Pipeline:
    """Build one candidate pipeline; raises ``ValueError`` for unsupported combinations."""
    if isinstance(profile, str):
        profile = config.PROFILES[profile]
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from {STRATEGIES}.")
    if not supported(model, strategy):
        raise ValueError(f"Strategy '{strategy}' is not applicable to model '{model}'.")
    steps: list[tuple[str, object]] = [("scaler", StandardScaler())]
    if strategy in ("smote", "smote_class_weight"):
        steps.append(
            (
                "smote",
                SMOTE(
                    sampling_strategy=config.SMOTE_SAMPLING_STRATEGY,
                    k_neighbors=config.SMOTE_K_NEIGHBORS,
                    random_state=random_state,
                ),
            )
        )
    steps.append(("model", _estimator(model, strategy, profile, random_state)))
    return Pipeline(steps)


def default_experiments(
    *, models: tuple[str, ...] = MODELS, include_combined: bool = False
) -> list[ExperimentConfig]:
    """The comparison grid: baselines plus every compatible (model, strategy) pair."""
    grid: list[ExperimentConfig] = []
    for model in models:
        if model not in MODELS:
            raise ValueError(f"Unknown model '{model}'. Choose from {MODELS}.")
        if model == "dummy":
            grid.append(ExperimentConfig("dummy", "none", "baseline"))
            continue
        for strategy in ("none", "class_weight", "smote"):
            grid.append(
                ExperimentConfig(model, strategy, "baseline" if strategy == "none" else "strategy")
            )
    if include_combined:
        for model in models:
            if model in ("logreg", "rf", "xgb"):
                grid.append(ExperimentConfig(model, "smote_class_weight", "combined"))
    return grid


def baseline_ids() -> list[str]:
    """Experiments always evaluated on the final test set for context (Dummy, simple, non-linear)."""
    return ["dummy__none", "logreg__none", "rf__none"]
