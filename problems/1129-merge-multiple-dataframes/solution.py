import pandas as pd


def solution(df1, df2, df3):
    merged = pd.merge(df1, df2, on="emp_id", how="inner")
    merged = pd.merge(merged, df3, on="emp_id", how="left")
    cols = ["emp_id", "name", "dept", "salary"]
    return merged[cols].reset_index(drop=True)