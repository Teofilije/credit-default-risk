from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import make_column_selector
import numpy as np


def build_preprocessor(X,add_indicator=False):
    """Numeric: median + scaler. Categorical: most_frequent + one-hot."""
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=add_indicator)),
        ("scaler", StandardScaler())
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipe, make_column_selector(dtype_include="number")),
        ("cat", cat_pipe, make_column_selector(dtype_exclude="number"))
    ])

    return preprocessor

def flag_days_employed(X):
    X = X.copy()
    X["DAYS_EMPLOYED_ANOM"] = (X["DAYS_EMPLOYED"]==365243).astype(int)
    X["DAYS_EMPLOYED"] = X["DAYS_EMPLOYED"].replace(365243,np.nan)
    return X