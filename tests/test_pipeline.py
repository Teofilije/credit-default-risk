import numpy as np
import pytest
from src.data import load_application, split_xy, TARGET, ID_COL
from src.features import build_preprocessor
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