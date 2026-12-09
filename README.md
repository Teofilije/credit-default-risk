# Credit Default Risk

Home Credit is a lender that serves clients with little or no credit history, who are often rejected by traditional banks. This project predicts the probability that a loan applicant will have payment difficulties, using only information available at the time of application. A good risk score helps the lender approve more reliable clients while limiting losses.

## Data

- **Source:** [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) (Kaggle), using a Parquet copy from [Hugging Face](https://huggingface.co/datasets/mohameddhameem/home-credit-default-risk)
- **Size:** 307,511 rows × 122 columns (main table `application_train`)
- **One row:** one loan application (ID `SK_ID_CURR`) with the information known when the client applied.
- **Target:** `TARGET` = 1 if the client had payment difficulties (late on at least one of the first installments); 8.1% of applications
- **Note:** the Hugging Face copy adds an `application_date` column, which is dropped because it is not part of the original data.

## EDA findings

Full analysis: [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)

1. **Class imbalance.** Only 8.1% of applications ended in payment difficulties. Accuracy would be misleading (always predicting "no default" gives 92%), so the model is evaluated with ROC-AUC and PR-AUC using stratified cross-validation.
2. **`DAYS_EMPLOYED` anomaly.** 55,374 rows (18%) have `DAYS_EMPLOYED` = 365243 (≈1,000 years). They are almost all pensioners plus the 22 unemployed clients, so the value is a placeholder for "not currently employed". Their default rate is lower (5.4% vs 8.7%), so before modelling the value will be replaced with NaN and kept as a binary flag.
3. **Age.** Clients who defaulted are on average 3.4 years younger (40.8 vs 44.2). Defaulters are over-represented among clients under ~40, especially in their 20s and early 30s, which makes age one of the more useful predictors.
4. **Missing values.** 41 of 122 columns have more than 50% missing values, mostly building/apartment features that come in three redundant variants (`_AVG`, `_MODE`, `_MEDI`). Missingness itself is informative: clients missing `COMMONAREA_AVG` default more often (8.6% vs 6.9%), so these columns should be imputed with a missing-value indicator rather than simply dropped.
5. **Categorical features.** Default rate decreases with education, from 10.9% (Lower secondary) to 5.4% (Higher education). Among large income groups, working clients have the highest rate (9.6%) and pensioners the lowest (5.4%). Men default more often than women (10.1% vs 7.0%). Rare categories (e.g. Maternity leave, n=5) give unreliable rates and should be grouped before modelling.

## Next steps

- Baseline: logistic regression in an sklearn `Pipeline` (imputation, scaling, one-hot encoding) evaluated with 5-fold stratified cross-validation.
- Move the code from notebooks into `src/` and add `pytest` tests, including a check that `TARGET` and `SK_ID_CURR` never enter the features.
- Feature engineering from the `bureau` table (previous credits at other institutions).
