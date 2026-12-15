import pandas as pd
import numpy as np
import pytest
from src.data import load_application, split_xy, TARGET, ID_COL
from src.features import build_preprocessor, flag_days_employed
from src.train import build_pipeline

DATA_PATH = "data/raw/application_train_dated"


@pytest.fixture(scope="module")
def df():
    return load_application(DATA_PATH)


def test_data_has_expected_shape_and_target(df):
    assert df.shape[1] == 122
    assert "TARGET" in df.columns

def test_target_has_expected_values(df):
    assert set(df["TARGET"].unique()) == {0, 1}

def test_no_nan_after_preprocessing(df):
    X, _ = split_xy(df)
    X_1000 = X.iloc[:1000]
    preprocessor = build_preprocessor(X_1000)
    out = preprocessor.fit_transform(X_1000)
    assert not np.isnan(out).any()

def test_predict_proba_has_expected_values(df):
    X, y = split_xy(df)
    X_2000 = X.iloc[:2000]
    y_2000 = y.iloc[:2000]
    X_next = X.iloc[2000:2500]

    model=build_pipeline(X_2000)
    model.fit(X_2000,y_2000)
    proba = model.predict_proba(X_next)
    assert len(proba) == 500
    assert np.min(proba) >= 0
    assert np.max(proba) <= 1
    assert np.allclose(proba.sum(axis=1), 1)

def test_target_and_id_not_in_X(df):
    X, _ = split_xy(df)
    assert TARGET not in X.columns
    assert ID_COL not in X.columns

def test_flag_days_employed():
    df = pd.DataFrame({"DAYS_EMPLOYED": [-100, 365243, -50]})
    out = flag_days_employed(df)
    # assert 1: u out["DAYS_EMPLOYED"] nema 365243
    assert 365243 not in out["DAYS_EMPLOYED"].tolist()
    # assert 2: out["DAYS_EMPLOYED_ANOM"] je [0, 1, 0]  (uporedi .tolist() sa listom)
    assert out["DAYS_EMPLOYED_ANOM"].tolist() == [0,1,0]
    # assert 3: df["DAYS_EMPLOYED"] i dalje sadrži 365243 (original nije menjan)
    assert 365243 in df["DAYS_EMPLOYED"].tolist()