import numpy as np
import pandas as pd
import pytest

from credit_risk import (BaseModel, Calibrator, ConfigurationError, DataValidator, ModelFactory,
                         ModelNotFittedError, Preprocessor, RiskClassifier, Settings)
from credit_risk.audit import AuditLog
from credit_risk.models import GradientBoostingModel
from credit_risk.explain import Explainer


@pytest.fixture(scope="module")
def xy(raw_df):
    valid, _ = DataValidator().validate(raw_df)
    X = Preprocessor().fit_transform(valid)
    return X, valid["default"]


def test_base_model_is_abstract():
    with pytest.raises(TypeError):
        BaseModel()


def test_all_models_share_interface(xy):
    X, y = xy
    models = ModelFactory.create_all()
    assert len(models) == 4
    for name, model in models.items():
        assert isinstance(model, BaseModel)          # inheritance
        model.fit(X, y)
        p = model.predict_proba(X)                   # polymorphism: same call, different algorithm
        assert p.shape == (len(X),) and ((p >= 0) & (p <= 1)).all()
        imp = model.feature_importance()
        assert abs(imp.sum() - 1) < 1e-9 and list(imp.index) != []


def test_models_beat_random(xy):
    from sklearn.metrics import roc_auc_score
    X, y = xy
    for model in ModelFactory.create_all().values():
        assert roc_auc_score(y, model.fit(X, y).predict_proba(X)) > 0.7


def test_unfitted_model_raises(xy):
    X, _ = xy
    with pytest.raises(ModelNotFittedError):
        GradientBoostingModel().predict_proba(X)


def test_factory_unknown_name():
    with pytest.raises(ConfigurationError):
        ModelFactory.create("Neural net")


def test_tune_runs(xy):
    X, y = xy
    model = ModelFactory.create("Logistic regression").tune(X, y, n_iter=2, cv=2)
    assert model.best_params_ and model.is_fitted


# --------------------------------------------------------------- calibration
@pytest.mark.parametrize("method", ["isotonic", "platt"])
def test_calibration_reduces_brier(xy, method):
    from sklearn.metrics import brier_score_loss
    X, y = xy
    model = ModelFactory.create("Logistic regression").fit(X, y)  # class_weight inflates probabilities
    raw = model.predict_proba(X)
    cal = Calibrator(method).fit(raw, y).transform(raw)
    assert brier_score_loss(y, cal) < brier_score_loss(y, raw)


def test_calibrator_errors():
    with pytest.raises(ConfigurationError):
        Calibrator("magic")
    with pytest.raises(ModelNotFittedError):
        Calibrator().transform(np.array([0.1]))


# ------------------------------------------------------------ risk classifier
def test_classification_bands():
    clf = RiskClassifier(0.1, 0.3)
    cats = clf.classify([0.05, 0.1, 0.2, 0.3, 0.9])
    assert list(cats) == ["Low", "Medium", "Medium", "High", "High"]
    assert list(RiskClassifier.requires_review(cats)) == [False, True, True, True, True]


@pytest.mark.parametrize("t1,t2", [(0.3, 0.1), (0.0, 0.5), (0.2, 1.0), (0.2, 0.2)])
def test_invalid_thresholds_rejected(t1, t2):
    with pytest.raises(ConfigurationError):
        RiskClassifier(t1, t2)


def test_thresholds_cannot_be_set_inconsistently():
    clf = RiskClassifier()
    with pytest.raises(ConfigurationError):
        clf.set_thresholds(0.5, 0.4)
    assert (clf.t1, clf.t2) == (0.10, 0.30)  # unchanged after the failed update


def test_cost_curve_and_fit_thresholds():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    p = np.clip(y * 0.35 + rng.random(2000) * 0.5, 0, 1)
    clf, curve = RiskClassifier.fit_thresholds(y, p, Settings())
    assert 0 < clf.t1 < clf.t2 < 1
    assert {"threshold", "cost", "FN", "FP"} <= set(curve.columns)
    # a costlier miss should never raise the cost-optimal threshold
    cheap, _ = RiskClassifier.fit_thresholds(y, p, Settings(cost_fn=1.0))
    assert clf.t1 <= cheap.t1


def test_settings_validation():
    with pytest.raises(ConfigurationError):
        Settings(test_size=0.6, val_size=0.4)
    with pytest.raises(ConfigurationError):
        Settings(cost_fn=-1)


# --------------------------------------------------------------- explanation
def test_explainer_identifies_driver(xy):
    X, y = xy
    model = ModelFactory.create("Gradient boosting").fit(X, y)
    expl = Explainer(model.predict_proba, X.mean())
    risky = X[X["PAY_1"] == X["PAY_1"].max()].head(1)
    out = expl.explain(risky, top_n=3)
    assert len(out) == 3 and out.iloc[0]["feature"].startswith("Repayment status")
    assert out.iloc[0]["direction"] == "raises risk"


# ---------------------------------------------------------------------- audit
def test_audit_log_and_override_rule(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    log.record("x", n=1)
    log.record_decision("42", "High", "Approve", "")
    with pytest.raises(ValueError):
        log.record_decision("43", "High", "Override: approve", "  ")
    log.record_decision("43", "High", "Override: approve", "Collateral held")
    assert len(log) == 3
    assert len((tmp_path / "audit.jsonl").read_text().strip().splitlines()) == 3
