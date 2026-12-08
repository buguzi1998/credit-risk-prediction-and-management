import pandas as pd
import pytest

from credit_risk import (CreditRiskPipeline, InvalidDataError, ModelNotFittedError, ReportGenerator,
                         RiskClassifier)
from credit_risk.cli import main
from tests.conftest import make_raw


def test_untrained_pipeline_raises(raw_df):
    with pytest.raises(ModelNotFittedError):
        CreditRiskPipeline().score(raw_df)


def test_training_results(trained_pipeline):
    r = trained_pipeline.results
    assert len(r.comparison) == 4
    assert sum(r.split_sizes.values()) == 1200
    assert r.split_sizes["test"] == pytest.approx(180, abs=2)
    assert r.best_model in r.evaluations
    assert 0 < r.t1 < r.t2 < 1
    assert r.evaluations[r.best_model].metrics["ROC-AUC"] > 0.75


def test_scoring_batch_and_unlabeled_input(trained_pipeline, raw_df):
    unlabeled = raw_df.drop(columns=["default payment next month"]).head(50)
    scores = trained_pipeline.score(unlabeled)
    assert len(scores) == 50
    assert set(scores["risk_category"].astype(str)) <= {"Low", "Medium", "High"}
    assert scores["PD"].between(0, 1).all()


def test_scoring_rejects_bad_rows_but_continues(trained_pipeline, raw_df):
    bad = raw_df.head(20).copy()
    bad.loc[0, "AGE"] = 3
    scores = trained_pipeline.score(bad)
    assert len(scores) == 19 and trained_pipeline.last_validation.n_rejected == 1


def test_custom_thresholds_change_categories(trained_pipeline, raw_df):
    strict = RiskClassifier(0.01, 0.02)
    lenient = RiskClassifier(0.95, 0.99)
    head = raw_df.head(100)
    assert (trained_pipeline.score(head, strict)["risk_category"].astype(str) == "High").mean() > \
           (trained_pipeline.score(head, lenient)["risk_category"].astype(str) == "High").mean()


def test_score_one_with_explanation(trained_pipeline, raw_df):
    applicant = raw_df.drop(columns=["ID", "default payment next month"]).iloc[0].to_dict()
    out = trained_pipeline.score_one(applicant)
    assert 0 <= out["pd"] <= 1 and out["category"] in {"Low", "Medium", "High"}
    assert len(out["explanation"]) == 6
    risky = dict(applicant, PAY_0=3, PAY_2=3)
    safe = dict(applicant, PAY_0=-1, PAY_2=-1)
    assert trained_pipeline.score_one(risky)["pd"] > trained_pipeline.score_one(safe)["pd"]


def test_single_class_training_data_rejected(raw_df):
    one_class = raw_df.copy()
    one_class["default payment next month"] = 0
    with pytest.raises(InvalidDataError):
        CreditRiskPipeline().run(one_class)


def test_save_and_load_roundtrip(trained_pipeline, raw_df, tmp_path):
    path = trained_pipeline.save(tmp_path / "m.joblib")
    assert path.with_suffix(".json").exists()
    loaded = CreditRiskPipeline.load(path)
    sample = raw_df.drop(columns=["default payment next month"]).head(10)
    pd.testing.assert_frame_equal(trained_pipeline.score(sample), loaded.score(sample))


def test_audit_trail_records_events(trained_pipeline, raw_df):
    before = len(trained_pipeline.audit)
    trained_pipeline.score(raw_df.head(5))
    assert len(trained_pipeline.audit) == before + 1


def test_reports(trained_pipeline, raw_df):
    scores = trained_pipeline.score(raw_df.head(100))
    csv = ReportGenerator.scores_csv(scores)
    assert csv.startswith(b"ID,PD,risk_category")
    pdf = ReportGenerator().summary_pdf(scores, "Test", 0.1, 0.3, trained_pipeline.results.comparison)
    assert pdf[:4] == b"%PDF"
    with pytest.raises(InvalidDataError):
        ReportGenerator.scores_csv(pd.DataFrame())


def test_cli_end_to_end(tmp_path):
    data = tmp_path / "d.csv"
    make_raw(600).to_csv(data, index=False)
    model = tmp_path / "m.joblib"
    assert main(["train", "--data", str(data), "--output", str(model)]) == 0
    out = tmp_path / "s.csv"
    pdf = tmp_path / "r.pdf"
    assert main(["score", "--model", str(model), "--input", str(data), "--output", str(out),
                 "--pdf", str(pdf)]) == 0
    assert out.exists() and pdf.read_bytes()[:4] == b"%PDF"


def test_cli_reports_errors_cleanly(tmp_path):
    assert main(["train", "--data", str(tmp_path / "missing.csv")]) == 1
