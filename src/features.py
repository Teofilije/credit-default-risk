from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import make_column_selector
import numpy as np



def build_preprocessor(X,add_indicator=False,log_amt=False):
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


    if log_amt:
            amt_pipe = Pipeline([
                ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("imputer", SimpleImputer(strategy="median", add_indicator=add_indicator)),
                ("scaler", StandardScaler()),
            ])
            transformers = [
                ("amt", amt_pipe, make_column_selector(pattern="^AMT_")),
                ("num", num_pipe, make_column_selector(pattern="^(?!AMT_)", dtype_include="number")),
                ("cat", cat_pipe, make_column_selector(dtype_exclude="number")),
            ]
    else:
            transformers = [
                ("num", num_pipe, make_column_selector(dtype_include="number")),
                ("cat", cat_pipe, make_column_selector(dtype_exclude="number")),
            ]

    preprocessor = ColumnTransformer(transformers)

    return preprocessor

def flag_days_employed(X):
    X = X.copy()
    X["DAYS_EMPLOYED_ANOM"] = (X["DAYS_EMPLOYED"]==365243).astype(int)
    X["DAYS_EMPLOYED"] = X["DAYS_EMPLOYED"].replace(365243,np.nan)
    return X