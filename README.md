# Credit Default Risk

Predicting whether a loan applicant will default, using the [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data) dataset (application table only).

Only **8.1%** of clients default, so the project focuses on metrics that work under class imbalance (ROC-AUC, PR-AUC) and on turning predicted probabilities into a business decision (a cost-based threshold).

**Final model:** LightGBM — test ROC-AUC **0.760**, PR-AUC **0.250** (vs 0.081 for a random model).

---

## Data & EDA

- 307,511 applications, 120 features (104 numeric, 16 categorical).
- Notebook: [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)

Key findings:

1. **Imbalanced target:** 8.1% defaults, so accuracy is misleading (always predicting "no default" gives 92%).
2. **Missing values carry signal:** 41 columns have more than 50% missing values (mostly building features). Clients with missing `COMMONAREA_AVG` default more often (8.6% vs 6.9%).
3. **`DAYS_EMPLOYED` anomaly:** 18% of rows have the placeholder value 365243 (≈1,000 years). Almost all are pensioners, and their default rate is lower (5.4% vs 8.7%).
4. **Age matters:** defaulters are on average 3.4 years younger.
5. **Education and income type:** the default rate falls with education level; working clients default more often than pensioners and state servants.

---

## Approach

- **Hold-out test set:** 20%, stratified, `random_state=42`. Used **once**, at the very end.
- **Validation:** 5-fold stratified cross-validation on the training set (246,008 rows).
- **Pipeline:** preprocessing and model live in one scikit-learn `Pipeline`, so nothing leaks from validation folds into training.

### Preprocessing (v2)

Each change was added one at a time and measured with the same CV folds. A change was kept only if PR-AUC improved by more than ~0.003 (the size of the CV noise).

| Change | Δ PR-AUC | Kept? | Why |
|---|---|---|---|
| `DAYS_EMPLOYED` 365243 → NaN + flag column | +0.001 | Yes | No measurable gain (pensioners are already captured by `NAME_INCOME_TYPE`), but the column now holds real values instead of an outlier. |
| Missing-value indicators (`add_indicator=True`) | +0.005 | Yes | Confirms the EDA finding that missingness itself is informative. |
| `log1p` for `AMT_*` columns | +0.002 | No | Within noise; scaling and regularisation already handle the outliers, and tree models do not need it. |

Numeric: median imputation + indicators + standard scaling. Categorical: most-frequent imputation + one-hot encoding.

---

## Results

### Cross-validation (5-fold, full training set)

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Dummy (always "no default") | 0.500 | 0.081 |
| Logistic Regression v1 | 0.744 ± 0.003 | 0.219 ± 0.005 |
| Logistic Regression v2 | 0.748 ± 0.003 | 0.225 ± 0.005 |
| **LightGBM** | **0.757 ± 0.002** | **0.239 ± 0.005** |

### Model comparison on a 50k stratified sample

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic Regression v2 | 0.744 ± 0.010 | 0.218 ± 0.012 |
| Random Forest (200 trees, depth 10) | 0.718 ± 0.014 | 0.203 ± 0.015 |
| LightGBM, default setup (`is_unbalance=True`, 500 trees) | 0.727 ± 0.011 | 0.207 ± 0.012 |
| + no class weights | 0.735 ± 0.011 | 0.219 ± 0.016 |
| + `min_child_samples=100` | 0.737 ± 0.012 | 0.219 ± 0.015 |
| + 200 trees instead of 500 | 0.744 ± 0.012 | 0.226 ± 0.017 |

Final LightGBM parameters: `n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=100`, no class weights.

### Hold-out test set (evaluated once)

| | CV / out-of-fold | Test |
|---|---|---|
| ROC-AUC | 0.757 | **0.760** |
| PR-AUC | 0.239 | **0.250** |
| Precision @ 0.16 | 0.248 | **0.256** |
| Recall @ 0.16 | 0.384 | **0.392** |

Test results are in line with cross-validation (slightly higher, within noise). The final model is trained on the full training set, while each CV model saw only 4/5 of it. Model selection did not overfit the validation folds.

---

## From probabilities to decisions

### Lift by decile (out-of-fold predictions)

| Decile (by predicted risk) | Default rate | Lift | Cumulative share of all defaults |
|---|---|---|---|
| 1 (top 10%) | 26.7% | 3.31 | 33.1% |
| 2 | 14.9% | 1.85 | 51.6% |
| 3 | 10.6% | 1.31 | 64.7% |
| … | | | |
| 10 (lowest 10%) | 1.2% | 0.15 | 100% |

The top 10% of clients by predicted risk default at 26.7%, 3.3 times the average rate. Reviewing the top 30% would catch 65% of all defaults.

### Cost-based threshold

We assume that a missed default (false negative) costs **5 times** more than rejecting a good client (false positive). A default means losing the loan principal, while a rejection only loses the interest margin.

Minimising `5·FN + FP` on out-of-fold predictions gives a threshold of **0.16**. Theory gives the same number: reject when `5p > 1 − p`, i.e. `p > 1/6 ≈ 0.17`. The match suggests the model's probabilities are well calibrated.

At this threshold the bank would reject about 12.5% of applicants and catch about 38% of defaults. The total cost is **~15% lower** than approving everyone. With a higher cost ratio (e.g. 10:1), the threshold would drop and recall would rise; the ratio is a business decision, not a property of the model.

### Feature importance (LightGBM, gain)

The three external credit scores (`EXT_SOURCE_3`, `EXT_SOURCE_2`, `EXT_SOURCE_1`) dominate. `EXT_SOURCE_1` is weaker, likely because it is missing for more than half of the clients. Next come age, loan amounts (`AMT_CREDIT`, `AMT_GOODS_PRICE`, `AMT_ANNUITY`) and employment length, consistent with the EDA.

`CODE_GENDER` is among the top 15 features. Using gender in credit scoring raises fairness and regulatory concerns, so in a real setting it should be removed or audited.

---

## What I learned

- **Bias vs variance on real data.** Logistic regression had almost identical train and validation scores (0.748 vs 0.744): high bias, the model is too simple. The first LightGBM had the opposite problem: train ROC-AUC 0.981 vs validation 0.735, i.e. high variance. The final model sits between the two.
- **Random Forest was the weakest model.** RF reduces variance, but the problem here was bias. With ~290 features after one-hot encoding, each split sees only a random subset, so the strong `EXT_SOURCE_*` features are often not available.
- **Class weights hurt ranking metrics.** `is_unbalance=True` made LightGBM overfit the minority class. ROC-AUC and PR-AUC only depend on the ranking of predictions, so weights are not needed. Without them, the probabilities also stayed calibrated, which made the cost-based threshold match the theoretical value.
- **The number of trees mattered most.** Reducing trees from 500 to 200 helped more than restricting individual trees.
- **Measure one change at a time** with fixed CV folds, and compare differences to the CV standard deviation before calling something an improvement.

---

## Next steps

- Features from other Home Credit tables (`bureau`, `previous_application`), which usually give the biggest gains on this dataset.
- Ratio features such as `AMT_CREDIT / AMT_GOODS_PRICE` (down payment) and `AMT_CREDIT / AMT_ANNUITY` (loan term).
- Hyperparameter tuning (`RandomizedSearchCV` or early stopping).
- Model explanations with SHAP.
- A FastAPI service and Docker image for the trained model.
- Removing or auditing `CODE_GENDER`.

---

## Project structure

```
credit-default-risk/
├── data/raw/                  # data (not in the repo)
├── models/                    # trained model (not in the repo)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline.ipynb
│   └── 03_preprocessor_v2.ipynb
├── src/
│   ├── data.py                # loading, X/y split
│   ├── features.py            # preprocessing
│   └── train.py               # pipeline, threshold, training script
├── tests/
│   └── test_pipeline.py
└── requirements.txt
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

# put the data in data/raw/ (see src/data.py for the expected file)

python -m src.train             # OOF threshold, final model, test metrics, saves models/model.joblib
python -m pytest                # 8 tests
```