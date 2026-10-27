"""Pipelines, and the guarantees that make the comparison leak-free."""
import numpy as np
import pytest
from imblearn.over_sampling import SMOTE
from sklearn.base import clone

from fraudlens import config
from fraudlens.experiments import make_folds, run_cv, select_best, summarize
from fraudlens.pipelines import (
    BalancedXGBClassifier,
    ExperimentConfig,
    build_pipeline,
    default_experiments,
    supported,
)


# --- construction ------------------------------------------------------------------------
@pytest.mark.parametrize("model", ["logreg", "rf", "xgb"])
@pytest.mark.parametrize("strategy", ["none", "class_weight", "smote", "smote_class_weight"])
def test_every_supported_combination_builds_and_has_the_right_levers(model, strategy):
    pipe = build_pipeline(model, strategy, profile="smoke")
    names = [n for n, _ in pipe.steps]
    assert names[0] == "scaler" and names[-1] == "model"
    assert ("smote" in names) == strategy.startswith("smote")
    est = pipe.named_steps["model"]
    weighted = strategy.endswith("class_weight")
    if model in ("logreg", "rf"):
        assert (est.class_weight == "balanced") == weighted
    else:
        assert isinstance(est, BalancedXGBClassifier) == weighted


def test_dummy_supports_only_no_rebalancing():
    assert build_pipeline("dummy", "none").named_steps["model"].strategy == "prior"
    assert not supported("dummy", "smote")
    with pytest.raises(ValueError, match="not applicable"):
        build_pipeline("dummy", "smote")


def test_unknown_names_are_refused():
    with pytest.raises(ValueError):
        build_pipeline("svm", "none")
    with pytest.raises(ValueError):
        build_pipeline("rf", "undersample")
    with pytest.raises(ValueError):
        default_experiments(models=("rf", "nope"))


def test_default_grid_never_stacks_smote_and_weights():
    grid = default_experiments()
    assert {c.strategy for c in grid} == {"none", "class_weight", "smote"}
    assert len(grid) == 10  # dummy + 3 models x 3 strategies
    combined = default_experiments(include_combined=True)
    extra = [c for c in combined if c.strategy == "smote_class_weight"]
    assert extra and all(c.group == "combined" for c in extra)


def test_random_states_are_explicit_everywhere():
    pipe = build_pipeline("rf", "smote", profile="smoke", random_state=11)
    assert pipe.named_steps["smote"].random_state == 11
    assert pipe.named_steps["model"].random_state == 11


def test_balanced_xgb_sets_scale_pos_weight_from_the_rows_it_is_fitted_on():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4))
    y = np.zeros(400, dtype=int)
    y[:20] = 1
    X[:20] += 2
    m = clone(BalancedXGBClassifier(n_estimators=5, random_state=0)).fit(X, y)
    assert m.get_params()["scale_pos_weight"] == pytest.approx(380 / 20)
    m.fit(X[:200], y[:200])  # refit on a subset: the ratio follows the data
    assert m.get_params()["scale_pos_weight"] == pytest.approx(180 / 20)


# --- no resampling outside training ------------------------------------------------------
def test_smote_runs_in_fit_only_never_at_inference(split, monkeypatch):
    calls = []
    original = SMOTE.fit_resample

    def spy(self, X, y, **kw):
        calls.append(len(y))
        return original(self, X, y, **kw)

    monkeypatch.setattr(SMOTE, "fit_resample", spy)
    pipe = build_pipeline("logreg", "smote", profile="smoke").fit(split.X_train, split.y_train)
    assert calls == [len(split.y_train)]  # once, on exactly the rows handed to fit
    calls.clear()
    proba = pipe.predict_proba(split.X_test)
    pipe.predict(split.X_test)
    assert calls == []  # no resampling at inference
    assert proba.shape == (len(split.y_test), 2)  # one score per input row, none synthetic


def test_cv_resamples_only_inside_training_folds(split, monkeypatch):
    seen = []
    original = SMOTE.fit_resample

    def spy(self, X, y, **kw):
        seen.append(np.asarray(X)[:, 0].copy())  # scaled 'Time' column of the rows SMOTE received
        return original(self, X, y, **kw)

    monkeypatch.setattr(SMOTE, "fit_resample", spy)
    X, y = split.X_train, split.y_train
    folds = make_folds(y, 3, seed=1)
    cfg = ExperimentConfig("logreg", "smote", "strategy")
    res = run_cv(cfg, X, y, folds, profile="smoke", seed=1)
    assert [len(s) for s in seen] == [len(tr) for tr, _ in folds]  # SMOTE saw training rows only
    for (_, va), scores in zip(folds, [res.oof_scores[va] for _, va in folds], strict=False):
        assert len(scores) == len(va) and np.isfinite(scores).all()  # validation fold scored as-is
    assert np.isfinite(res.oof_scores).all()


def test_folds_are_stratified_seeded_and_cover_every_row_once(split):
    y = split.y_train
    a, b = make_folds(y, 4, 5), make_folds(y, 4, 5)
    for (tr1, va1), (_tr2, va2) in zip(a, b, strict=False):
        assert np.array_equal(va1, va2)
        assert set(tr1).isdisjoint(va1)
    all_val = np.concatenate([va for _, va in a])
    assert sorted(all_val) == list(range(len(y)))
    rates = [y.iloc[va].mean() for _, va in a]
    assert max(rates) - min(rates) < 0.01


def test_all_candidates_share_identical_folds(split):
    X, y = split.X_train, split.y_train
    folds = make_folds(y, 3, 2)
    r1 = run_cv(ExperimentConfig("logreg", "none", "baseline"), X, y, folds, profile="smoke", seed=2)
    r2 = run_cv(ExperimentConfig("dummy", "none", "baseline"), X, y, folds, profile="smoke", seed=2)
    assert r1.fold_metrics["n_pos"].tolist() == r2.fold_metrics["n_pos"].tolist()
    assert r1.fold_metrics["n_obs"].tolist() == r2.fold_metrics["n_obs"].tolist()


def test_cv_is_reproducible(split):
    X, y = split.X_train, split.y_train
    folds = make_folds(y, 3, 2)
    cfg = ExperimentConfig("rf", "smote", "strategy")
    a = run_cv(cfg, X, y, folds, profile="smoke", seed=2).oof_scores
    b = run_cv(cfg, X, y, folds, profile="smoke", seed=2).oof_scores
    assert np.array_equal(a, b)


def test_too_thin_validation_folds_are_refused(split):
    from fraudlens.data import DataValidationError

    with pytest.raises(DataValidationError, match="fewer than"):
        make_folds(split.y_train, 40, 1)  # ~2 frauds per fold


# --- summary and selection ---------------------------------------------------------------
def test_summary_and_selection_use_cross_validation_only(split):
    X, y = split.X_train, split.y_train
    folds = make_folds(y, 3, 3)
    results = [run_cv(c, X, y, folds, profile="smoke", seed=3)
               for c in default_experiments(models=("dummy", "logreg"))]
    import pandas as pd

    summary = summarize(pd.concat([r.fold_metrics for r in results], ignore_index=True))
    assert not any("test" in c for c in summary.columns)  # CV table never carries test columns
    assert summary["n_folds"].eq(3).all()
    row = summary.set_index("config_id").loc["logreg__none"]
    assert row["cv_tp_sum"] + row["cv_fn_sum"] == int(y.sum())  # pooled folds cover each fraud once
    best = select_best(summary)
    assert best["config_id"].startswith("logreg") and best["metric"] == "average_precision"


def test_selection_excludes_dummy_and_combined_by_default():
    import pandas as pd

    rows = [
        dict(config_id="dummy__none", model="dummy", strategy="none", group="baseline", cv_average_precision_mean=0.99,
             cv_average_precision_std=0.0),
        dict(config_id="rf__smote_class_weight", model="rf", strategy="smote_class_weight", group="combined",
             cv_average_precision_mean=0.95, cv_average_precision_std=0.01),
        dict(config_id="rf__none", model="rf", strategy="none", group="baseline", cv_average_precision_mean=0.80,
             cv_average_precision_std=0.02),
        dict(config_id="rf__smote", model="rf", strategy="smote", group="strategy", cv_average_precision_mean=0.79,
             cv_average_precision_std=0.02),
    ]
    sel = select_best(pd.DataFrame(rows))
    assert sel["config_id"] == "rf__none" and sel["runner_up"] == "rf__smote"
    assert sel["within_one_std"] is True
    allowed = select_best(pd.DataFrame(rows), allowed_groups=("baseline", "strategy", "combined"))
    assert allowed["config_id"] == "rf__smote_class_weight"


def test_config_exposes_seed_constants():
    assert config.RANDOM_STATE == 42 and 0 < config.TEST_SIZE < 0.5
