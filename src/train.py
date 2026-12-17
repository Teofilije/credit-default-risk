from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold

from src.data import load_application, split_xy
from src.features import build_preprocessor, flag_days_employed
from sklearn.preprocessing import FunctionTransformer


DATA_PATH = "data/raw/application_train_dated"

def build_pipeline(X, days_anom=True, add_indicator=True, log_amt=False, clf = None) -> Pipeline:
    """Optional DAYS_EMPLOYED flag + preprocessor + classifier (default: logistic regression)."""
    steps = []
    if days_anom:
        steps.append(("days_anom", FunctionTransformer(flag_days_employed)))
    steps.append(("preprocessor", build_preprocessor(X,add_indicator=add_indicator, log_amt=log_amt)))
    if clf is None:
        clf = LogisticRegression(max_iter=1000)
    steps.append(("clf", clf))
    

    model = Pipeline(steps)

    return model

def main():
    # 1
    df = load_application(DATA_PATH)
    X, y = split_xy(df)

    # 2
    X_train, X_test, y_train, y_test = train_test_split(X , y, test_size=0.20, random_state=42, stratify=y)

    # 3
    model = build_pipeline(X_train)

    # 4
    cv=StratifiedKFold(n_splits=5, random_state=42, shuffle=True)
    res_lr = cross_validate(model, 
                            X_train, 
                            y_train, 
                            cv=cv,
                            scoring = ["roc_auc","average_precision"],
                            return_train_score=True,
                            n_jobs=1)

    # 5
    for key in ["train_roc_auc", "test_roc_auc", "train_average_precision", "test_average_precision"]:
        s = res_lr[key]
        print(f"{key}: {s.mean():.3f} ± {s.std():.3f}")

if __name__ == "__main__":
    main()

