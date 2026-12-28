import pandas as pd


def solution(df):
    # 1. Drop columns with more than 50% missing values
    col_mask = df.isna().mean(axis=0) <= 0.5
    df = df.loc[:, col_mask].copy()

    # 2. Drop rows with more than 50% missing values (across remaining columns)
    row_mask = df.isna().mean(axis=1) <= 0.5
    df = df.loc[row_mask].copy()

    # 3. Fill remaining missing values
    for col in df.columns:
        if df[col].isna().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].mean())
            else:
                mode_vals = df[col].mode()
                if not mode_vals.empty:
                    df[col] = df[col].fillna(mode_vals.iloc[0])

    # 4. Reset index and return
    return df.reset_index(drop=True)