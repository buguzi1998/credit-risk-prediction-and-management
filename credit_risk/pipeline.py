"""End-to-end pipeline: load -> validate -> preprocess -> train -> calibrate -> evaluate -> score.

``CreditRiskPipeline`` is the facade the CLI and dashboard use. It owns one
instance of each collaborating class (composition) and hides how they are wired.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .audit import AuditLog
from .calibration import Calibrator
from .config import ID_COL, TARGET, Settings
from .evaluation import EvaluationResult, ModelEvaluator
from .exceptions import DataLoadError, InvalidDataError, ModelNotFittedError
from .explain import Explainer
from .loaders import LoaderFactory
from .models import BaseModel, ModelFactory
from .preprocessor import Preprocessor
from .risk import RiskClassifier
from .validator import DataValidator, ValidationReport

logger = logging.getLogger(__name__)


@dataclass
class PipelineResults:
    """Everything produced by a training run."""

    validation: ValidationReport
    split_sizes: Dict[str, int]
    evaluations: Dict[str, EvaluationResult]
    comparison: pd.DataFrame
    validation_pr_auc: Dict[str, float]
    best_model: str
    t1: float
    t2: float
    cost_curve: pd.DataFrame
    test_raw: pd.DataFrame
    test_scores: pd.DataFrame
    importance: pd.Series
    base_rate: float
    trained_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class CreditRiskPipeline:
    """Trains the models and then scores new borrowers."""

    def __init__(self, settings: Optional[Settings] = None, calibration_method: str = "isotonic",
                 tune: bool = False, model_names: Optional[list] = None,
                 audit: Optional[AuditLog] = None) -> None:
        self._settings = settings or Settings()
        self._calibration_method = calibration_method
        self._tune = tune
        self._model_names = model_names or ModelFactory.available()
        self._audit = audit or AuditLog()
        self._preprocessor = Preprocessor(self._settings)
        self._models: Dict[str, BaseModel] = {}
        self._calibrators: Dict[str, Calibrator] = {}
        self._classifier = RiskClassifier(self._settings.default_t1, self._settings.default_t2)
        self._explainer: Optional[Explainer] = None
        self._best_name: Optional[str] = None
        self.results: Optional[PipelineResults] = None
        self.last_validation: Optional[ValidationReport] = None

    # ------------------------------------------------------------------ props
    @property
    def audit(self) -> AuditLog:
        return self._audit

    @property
    def is_trained(self) -> bool:
        return self._best_name is not None

    @property
    def best_model_name(self) -> str:
        self._require_trained()
        return self._best_name

    @property
    def classifier(self) -> RiskClassifier:
        return self._classifier

    def _require_trained(self) -> None:
        if not self.is_trained:
            raise ModelNotFittedError("Pipeline has not been trained yet. Call run() first.")

    # --------------------------------------------------------------- training
    def run_from_file(self, path: Union[str, Path]) -> PipelineResults:
        """Load a CSV/Excel file and train on it."""
        return self.run(LoaderFactory.load(path))

    def run(self, raw: pd.DataFrame) -> PipelineResults:
        """Train, calibrate and evaluate every model on ``raw`` (must include the label)."""
        s = self._settings
        valid, report = DataValidator(require_target=True).validate(raw)
        if valid[TARGET].nunique() < 2:
            raise InvalidDataError("The data contains only one class; cannot train a default model.")

        train_val, test = train_test_split(valid, test_size=s.test_size, stratify=valid[TARGET],
                                           random_state=s.random_state)
        train, val = train_test_split(train_val, test_size=s.val_size / (1 - s.test_size),
                                      stratify=train_val[TARGET], random_state=s.random_state)

        # Fit preprocessing on TRAINING data only (no leakage)
        X_train = self._preprocessor.fit_transform(train)
        X_val, X_test = self._preprocessor.transform(val), self._preprocessor.transform(test)
        y_train, y_val, y_test = train[TARGET], val[TARGET].to_numpy(), test[TARGET].to_numpy()

        self._models, self._calibrators = {}, {}
        p_val: Dict[str, np.ndarray] = {}
        val_pr: Dict[str, float] = {}
        evaluator = ModelEvaluator(random_state=s.random_state)
        for name in self._model_names:
            model = ModelFactory.create(name, s.random_state)
            model.tune(X_train, y_train) if self._tune else model.fit(X_train, y_train)
            calibrator = Calibrator(self._calibration_method).fit(model.predict_proba(X_val), y_val)
            self._models[name], self._calibrators[name] = model, calibrator
            p_val[name] = calibrator.transform(model.predict_proba(X_val))
            val_pr[name] = evaluator.evaluate(name, y_val, p_val[name]).metrics["PR-AUC"]

        # Choose the model on VALIDATION data so the test set stays untouched until reporting
        self._best_name = max(val_pr, key=val_pr.get)
        self._classifier, cost_curve = RiskClassifier.fit_thresholds(y_val, p_val[self._best_name], s)

        evaluations: Dict[str, EvaluationResult] = {}
        for name in self._models:
            p_test = self._calibrators[name].transform(self._models[name].predict_proba(X_test))
            threshold = evaluator.best_f1_threshold(y_val, p_val[name])
            evaluations[name] = evaluator.evaluate(name, y_test, p_test, threshold)

        self._explainer = Explainer(self._score_matrix, X_train.mean())
        test_scores = self._build_scores(test, self._score_matrix(X_test), self._classifier)
        test_scores["actual_default"] = y_test

        self.results = PipelineResults(
            validation=report,
            split_sizes={"train": len(train), "validation": len(val), "test": len(test)},
            evaluations=evaluations, comparison=evaluator.compare(evaluations.values()),
            validation_pr_auc=val_pr, best_model=self._best_name,
            t1=self._classifier.t1, t2=self._classifier.t2, cost_curve=cost_curve,
            test_raw=test.reset_index(drop=True), test_scores=test_scores.reset_index(drop=True),
            importance=self._models[self._best_name].feature_importance(),
            base_rate=float(valid[TARGET].mean()))
        self._audit.record("training_run", rows=len(valid), best_model=self._best_name,
                           t1=self._classifier.t1, t2=self._classifier.t2)
        logger.info("Training finished. Best model: %s (validation PR-AUC %.3f)", self._best_name, val_pr[self._best_name])
        return self.results

    # ---------------------------------------------------------------- scoring
    def _score_matrix(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated PD from the selected model for a preprocessed matrix."""
        name = self._best_name
        return self._calibrators[name].transform(self._models[name].predict_proba(X))

    @staticmethod
    def _build_scores(records: pd.DataFrame, pd_values: np.ndarray, classifier: RiskClassifier) -> pd.DataFrame:
        out = pd.DataFrame(index=records.index)
        if ID_COL in records.columns:
            out[ID_COL] = records[ID_COL].astype(int)
        out["PD"] = pd_values
        out["risk_category"] = classifier.classify(pd_values)
        out["review_required"] = classifier.requires_review(out["risk_category"])
        for col in ("LIMIT_BAL", "EDUCATION"):  # context columns used by dashboard filters
            if col in records.columns:
                out[col] = Preprocessor.clean(records)[col] if col == "EDUCATION" else records[col]
        return out

    def score(self, raw: pd.DataFrame, classifier: Optional[RiskClassifier] = None) -> pd.DataFrame:
        """Score raw borrower records (label not required). Invalid rows are rejected and reported."""
        self._require_trained()
        valid, report = DataValidator(require_target=False).validate(raw)
        self.last_validation = report
        scores = self._build_scores(valid, self._score_matrix(self._preprocessor.transform(valid)),
                                    classifier or self._classifier)
        self._audit.record("batch_score", scored=len(scores), rejected=report.n_rejected)
        return scores.reset_index(drop=True)

    def score_one(self, applicant: Dict[str, Any], classifier: Optional[RiskClassifier] = None,
                  top_n: int = 6) -> Dict[str, Any]:
        """Score a single applicant and explain the result."""
        self._require_trained()
        valid, _ = DataValidator(require_target=False).validate(pd.DataFrame([applicant]))
        X = self._preprocessor.transform(valid)
        clf = classifier or self._classifier
        p = float(self._score_matrix(X)[0])
        category = str(clf.classify([p])[0])
        self._audit.record("applicant_score", pd=round(p, 4), category=category)
        return {"pd": p, "category": category,
                "review_required": bool(clf.requires_review([category])[0]),
                "explanation": self._explainer.explain(X, top_n)}

    # ------------------------------------------------------------ persistence
    def save(self, path: Union[str, Path]) -> Path:
        """Save the trained pipeline plus a small JSON metadata file (a simple model registry)."""
        self._require_trained()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        best = self.results.evaluations[self._best_name].metrics if self.results else {}
        meta = {"saved_at": datetime.now().isoformat(timespec="seconds"), "best_model": self._best_name,
                "thresholds": {"t1": self._classifier.t1, "t2": self._classifier.t2},
                "calibration": self._calibration_method,
                "test_metrics": {k: round(v, 4) for k, v in best.items()}}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        return path

    @staticmethod
    def load(path: Union[str, Path]) -> "CreditRiskPipeline":
        """Load a pipeline saved with ``save``."""
        if not Path(path).exists():
            raise DataLoadError(f"Saved model not found: {path}")
        obj = joblib.load(path)
        if not isinstance(obj, CreditRiskPipeline):
            raise DataLoadError("The file is not a saved CreditRiskPipeline.")
        return obj
