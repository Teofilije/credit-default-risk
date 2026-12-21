import numpy as np
import os
import joblib
from lightgbm import LGBMClassifier

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score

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

def make_lgbm() -> LGBMClassifier:
    """LightGBM with parameters chosen in notebooks/03 (see README)."""
    return LGBMClassifier(
        n_estimators = 200, 
        learning_rate = 0.05, 
        num_leaves = 31,
        n_jobs = 1,
        random_state = 42,
        verbose = -1,
        min_child_samples=100
    )

def choose_threshold(y, proba, fn_cost=5, fp_cost=1) -> float:
    """Return the threshold that minimises fn_cost*FN + fp_cost*FP."""
    y = np.asarray(y)
    proba = np.asarray(proba)

    best_t = None

    best_cost = None

    for t in np.linspace(0.01, 0.99, 99):
        pred = proba >= t
        FN = ((pred == 0) & (y == 1)).sum()
        FP = ((pred == 1) & (y == 0)).sum()
        cost = fn_cost * FN + fp_cost * FP

        # ako je best_cost None (prvi prag) ILI je cost manji od best_cost:
        if (best_cost is None) or cost<best_cost:
            best_t=t
            best_cost = cost

    return float(best_t)

def main():
    # 1
    df = load_application(DATA_PATH)
    X, y = split_xy(df)

    # 2
    X_train, X_test, y_train, y_test = train_test_split(X , y, test_size=0.20, random_state=42, stratify=y)

    # 3
    model = build_pipeline(X_train, clf=make_lgbm())

    # 4
    cv=StratifiedKFold(n_splits=5, random_state=42, shuffle=True)
    oof = cross_val_predict(model, X_train, y_train, cv=cv,
                              method="predict_proba", n_jobs=1)[:, 1]
    print(roc_auc_score(y_train,oof), average_precision_score(y_train,oof))

    # 5
    threshold = choose_threshold(y_train, oof)
    print(f"Threshold: {threshold:.2f}")

    # 6
    model.fit(X_train, y_train)

    # 7: jedna evaluacija na X_test
    proba_test = model.predict_proba(X_test)[:, 1]
    pred_test = proba_test >= threshold
    print(f"ROC-AUC: {roc_auc_score(y_test,proba_test)}, PR-AUC: {average_precision_score(y_test,proba_test)}, Precision: {precision_score(y_test,pred_test)}, Recall: {recall_score(y_test,pred_test)}")

    # 8: čuvanje
    os.makedirs("models", exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold}, "models/model.joblib")
    print("Saved models/model.joblib")

if __name__ == "__main__":
    main()

