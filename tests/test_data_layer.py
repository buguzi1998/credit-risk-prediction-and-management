import pandas as pd
import pytest

from credit_risk import (CSVLoader, DataLoadError, DataLoader, DataValidator, ExcelLoader,
                         InvalidDataError, LoaderFactory, Preprocessor, ModelNotFittedError)
from tests.conftest import make_raw


# ------------------------------------------------------------------ loaders
def test_loader_is_abstract():
    with pytest.raises(TypeError):
        DataLoader("x.csv")  # abstract class cannot be instantiated


def test_factory_picks_subclass_by_extension(tmp_path):
    assert isinstance(LoaderFactory.create("a.csv"), CSVLoader)
    assert isinstance(LoaderFactory.create("a.xls"), ExcelLoader)
    with pytest.raises(DataLoadError):
        LoaderFactory.create("a.txt")


def test_missing_file_raises_dataloaderror(tmp_path):
    with pytest.raises(DataLoadError):
        CSVLoader(tmp_path / "nope.csv").load()


def test_csv_roundtrip(tmp_path, raw_df):
    path = tmp_path / "d.csv"
    raw_df.to_csv(path, index=False)
    assert len(LoaderFactory.load(path)) == len(raw_df)


# ---------------------------------------------------------------- validator
def test_valid_data_passes(raw_df):
    valid, report = DataValidator().validate(raw_df)
    assert report.n_rejected == 0 and len(valid) == len(raw_df)
    assert "PAY_1" in valid.columns and "default" in valid.columns  # normalised names


def test_bad_rows_are_rejected_with_reasons(raw_df):
    bad = raw_df.copy()
    bad.loc[0, "AGE"] = 5
    bad.loc[1, "LIMIT_BAL"] = -10
    bad.loc[2, "PAY_AMT1"] = -1
    bad.loc[3, "ID"] = bad.loc[4, "ID"]  # duplicate id
    valid, report = DataValidator().validate(bad)
    assert report.n_rejected == 4
    assert "AGE out of range" in report.reason_counts
    assert "duplicate ID" in report.reason_counts
    assert "reject_reason" in report.rejected.columns


def test_non_numeric_value_rejected(raw_df):
    bad = raw_df.copy()
    bad["LIMIT_BAL"] = bad["LIMIT_BAL"].astype(object)
    bad.loc[0, "LIMIT_BAL"] = "abc"
    _, report = DataValidator().validate(bad)
    assert report.n_rejected == 1


def test_missing_column_raises(raw_df):
    with pytest.raises(InvalidDataError, match="LIMIT_BAL"):
        DataValidator().validate(raw_df.drop(columns=["LIMIT_BAL"]))


def test_empty_and_all_invalid_raise(raw_df):
    with pytest.raises(InvalidDataError):
        DataValidator().validate(pd.DataFrame())
    bad = raw_df.copy()
    bad["AGE"] = 1
    with pytest.raises(InvalidDataError):
        DataValidator().validate(bad)


def test_target_optional_for_scoring(raw_df):
    unlabeled = raw_df.drop(columns=["default payment next month"])
    DataValidator(require_target=False).validate(unlabeled)
    with pytest.raises(InvalidDataError):
        DataValidator(require_target=True).validate(unlabeled)


# ------------------------------------------------------------- preprocessor
def test_preprocessor_requires_fit(raw_df):
    valid, _ = DataValidator().validate(raw_df)
    with pytest.raises(ModelNotFittedError):
        Preprocessor().transform(valid)


def test_preprocessing_output(raw_df):
    valid, _ = DataValidator().validate(raw_df)
    pre = Preprocessor()
    X = pre.fit_transform(valid)
    assert len(X) == len(valid) and not X.isna().any().any()
    for protected in ("SEX", "MARRIAGE", "AGE"):
        assert protected not in X.columns  # protected attributes are not predictors
    for engineered in Preprocessor.ENGINEERED:
        assert engineered in X.columns
    assert abs(X["LIMIT_BAL"].mean()) < 1e-6  # scaled


def test_clean_merges_undocumented_codes():
    df = make_raw(50)
    df["EDUCATION"] = 6
    df["MARRIAGE"] = 0
    valid, _ = DataValidator().validate(df)
    cleaned = Preprocessor.clean(valid)
    assert set(cleaned["EDUCATION"]) == {4} and set(cleaned["MARRIAGE"]) == {3}


def test_unseen_education_does_not_crash(raw_df):
    valid, _ = DataValidator().validate(raw_df)
    pre = Preprocessor().fit(valid)
    one = valid.head(1).copy()
    one["EDUCATION"] = 1
    assert pre.transform(one).shape[0] == 1
