# Credit Risk Prediction and Management Tool

An object-oriented Python system that estimates a borrower's **probability of default (PD)**, calibrates it,
assigns a **Low / Medium / High** risk band, explains each score, and presents everything in an interactive
**Streamlit dashboard** with CSV/PDF reports and an audit trail.

*Course project: CSC8101 Object-Oriented Programming, Uganda Christian University.*

> **Human in the loop.** Risk categories support a credit officer's decision, they never replace it.
> Medium and High cases are routed to an officer, and overriding the model requires a recorded reason.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest                      # 45 tests
streamlit run app.py                  # dashboard (trains in about 30 s on first load)

# command line
python -m credit_risk.cli train --data data/default_of_credit_card_clients.xls
python -m credit_risk.cli score --input my_batch.csv --output scores.csv --pdf report.pdf
```

## Architecture

```mermaid
flowchart LR
    A[DataLoader<br/>CSVLoader / ExcelLoader] --> B[DataValidator]
    B --> C[Preprocessor]
    C --> D[BaseModel<br/>Logistic / Tree / Forest / Boosting]
    D --> E[Calibrator]
    E --> F[ModelEvaluator]
    E --> G[RiskClassifier]
    G --> H[Explainer]
    F & G & H --> P[CreditRiskPipeline<br/>facade]
    P --> UI[Streamlit DashboardApp]
    P --> R[ReportGenerator<br/>CSV / PDF]
    P --> L[AuditLog]
    P --> CLI[cli.py]
```

| Module | Class(es) | Responsibility |
|---|---|---|
| `loaders.py` | `DataLoader` (abstract), `CSVLoader`, `ExcelLoader`, `LoaderFactory` | Read data from files |
| `validator.py` | `DataValidator`, `ValidationReport` | Schema, type, range and duplicate checks; rejected rows are logged with a reason |
| `preprocessor.py` | `Preprocessor` | Clean codes, engineer features, impute, scale, encode (fitted on training data only) |
| `models.py` | `BaseModel` (abstract), `LogisticModel`, `DecisionTreeModel`, `RandomForestModel`, `GradientBoostingModel`, `ModelFactory` | Train and predict default probabilities |
| `calibration.py` | `Calibrator` | Isotonic or Platt calibration |
| `evaluation.py` | `ModelEvaluator`, `EvaluationResult` | ROC-AUC, PR-AUC, KS, Brier, precision, recall, F1, bootstrap CIs |
| `risk.py` | `RiskClassifier` | Configurable thresholds, cost-based threshold selection, review routing |
| `explain.py` | `Explainer` | Per-applicant factors raising or lowering risk |
| `audit.py` | `AuditLog` | Append-only record of scoring runs and officer decisions |
| `reporting.py`, `plots.py` | `ReportGenerator` | CSV and PDF reports, shared figures |
| `pipeline.py` | `CreditRiskPipeline`, `PipelineResults` | Wires everything together; train, score, save, load |
| `app.py` | `DashboardApp` | Streamlit interface |
| `exceptions.py` | `CreditRiskError` and subclasses | Domain-specific error handling |

## Where each OOP principle appears

| Principle | Where |
|---|---|
| **Abstraction** | `DataLoader` and `BaseModel` are abstract classes with `@abstractmethod` hooks (`_read`, `_build_estimator`, `_importance`); they cannot be instantiated |
| **Inheritance** | Four model classes extend `BaseModel`; two loaders extend `DataLoader`; every error extends `CreditRiskError` |
| **Polymorphism** | The pipeline calls `fit` / `predict_proba` / `feature_importance` on any model without knowing its type. `GradientBoostingModel` overrides `_fit_kwargs` to use sample weights, because that estimator has no `class_weight` option |
| **Encapsulation** | Fitted state is private (`Preprocessor._transformer`, `BaseModel._estimator`); `RiskClassifier` only changes thresholds through `set_thresholds`, which rejects inconsistent values; frozen `Settings` dataclass |
| **Design patterns** | Template method (`DataLoader.load`), factory (`LoaderFactory`, `ModelFactory`), facade (`CreditRiskPipeline`), composition throughout |

## Method in brief

1. 70% / 15% / 15% stratified split into training, validation and test sets.
2. Preprocessing is fitted on the training set only (no leakage). Sex, age and marital status are **not** used as predictors.
3. Class imbalance is handled with class weights (sample weights for gradient boosting); probabilities are then calibrated on the validation set.
4. The model and the risk thresholds are chosen on the **validation** set. The test set is used once, for reporting.
5. Thresholds: `t1` is the threshold with the lowest expected cost `C(t) = c_FN * FN + c_FP * FP` (a missed defaulter costs 5 times a wrongly flagged good borrower by default); `t2` is where at least 70% of flagged borrowers really default. Both are adjustable in the dashboard.

## Results on the bundled dataset (held-out test set, 4,500 clients)

| Model | ROC-AUC | PR-AUC | Brier | Recall | Precision |
|---|---|---|---|---|---|
| **Gradient boosting** (selected) | 0.786 | 0.549 | 0.134 | 0.535 | 0.562 |
| Random forest | 0.779 | 0.545 | 0.135 | 0.569 | 0.529 |
| Decision tree | 0.763 | 0.509 | 0.137 | 0.522 | 0.538 |
| Logistic regression (baseline) | 0.746 | 0.485 | 0.143 | 0.543 | 0.485 |

Suggested thresholds: `t1 = 0.17`, `t2 = 0.44`. Ensembles clearly beat the logistic baseline, and the
gradient boosting and random forest confidence intervals overlap, so those two are statistically close.
Precision and recall use each model's F1-optimal threshold.

## Data

`data/default_of_credit_card_clients.xls` is the *Default of Credit Card Clients* dataset (Yeh and Lien, 2009), 30,000
Taiwanese credit card clients, from the UCI Machine Learning Repository
(https://archive.ics.uci.edu/dataset/350). It is **public data**: results validate the method and do not
describe any Ugandan lender's portfolio. To use your own data, upload a CSV/Excel file with the same columns in
the dashboard (or pass it to the CLI).

## Project layout

```
credit_risk/   package (one module per responsibility)
tests/         pytest suite (45 tests: data layer, models, risk logic, pipeline, reports, CLI)
data/          bundled dataset
models/        saved models (git-ignored)
app.py         Streamlit dashboard
```

## Limitations

Public data from another market; no live bureau integration; no authentication (the audit log records
decisions but not user identity); the explanation method is a simple model-agnostic occlusion, not SHAP.
