import pandas as pd


def solution(df):
    out = df.copy()
    out["group_avg"] = out.groupby("group")["value"].transform("mean")
    return out