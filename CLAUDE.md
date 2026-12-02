# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

Early-stage credit default risk modelling project based on the Home Credit Default Risk dataset. Currently contains only a data download script, an empty EDA notebook (`notebooks/01_eda.ipynb`), and an empty `tests/` directory. Not yet a git repository. Comments/print messages in code may be in Serbian (e.g. `"Gotovo"` = "Done").

## Environment

Windows, Python 3.12, virtualenv in `.venv/`.

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` is a `pip freeze` output saved as **UTF-16** (PowerShell redirection) — tools like `grep` treat it as binary; decode with `iconv -f UTF-16 -t UTF-8` if reading from bash. Key libs: pandas, pyarrow, numpy, scikit-learn, statsmodels, scipy, matplotlib, seaborn, jupyterlab, pytest, huggingface_hub, python-dotenv.

## Commands

- Download data: `python src/download_data.py` (run from repo root — it writes to the relative path `data/raw`)
- Notebooks: `jupyter lab`
- Tests: `pytest` (single test: `pytest tests/test_x.py::test_name`) — no tests exist yet

## Data

Downloaded from Hugging Face dataset `mohameddhameem/home-credit-default-risk`, only two tables (`data/` is gitignored):

- `data/raw/application_train_dated/train-00000-of-00001.parquet` — 307,511 rows × 123 cols. Main applicant table; target is `TARGET` (1 = default). Unlike the original Kaggle file it has an extra `application_date` column (useful for time-based train/test splits).
- `data/raw/bureau/train-00000-of-00001.parquet` — 1,716,428 rows × 17 cols. Prior credits from the credit bureau, many per applicant; key `SK_ID_BUREAU`.

Join key between tables is `SK_ID_CURR`; bureau must be aggregated per `SK_ID_CURR` before joining. `DAYS_*` columns are negative day offsets relative to the application.
