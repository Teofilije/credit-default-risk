import pandas as pd

TARGET = "TARGET"
ID_COL = "SK_ID_CURR"

def load_application(path: str) -> pd.DataFrame:
    """Load application_train and drop the extra application_date column."""
    df = pd.read_parquet(path)
    df = df.drop(columns=["application_date"]) 
    return df

def split_xy(df : pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return X (all columns except TARGET and SK_ID_CURR) and y (TARGET)."""
    X= df.drop(columns=[ID_COL, TARGET])
    y = df[TARGET]
    return X, y