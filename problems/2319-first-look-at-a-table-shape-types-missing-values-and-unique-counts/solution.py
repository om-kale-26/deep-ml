import pandas as pd

def first_look(df):
    shape = df.shape
    summary = pd.DataFrame({
        "column": list(df.columns),
        "dtype": df.dtypes.astype(str).tolist(),
        "missing": list(df.isna().sum()),
        "unique": list(df.nunique()),
    })
    return (shape, summary)