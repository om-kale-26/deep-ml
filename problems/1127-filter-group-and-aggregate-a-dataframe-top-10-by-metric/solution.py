import pandas as pd


def solution(df):
    completed = df[df["status"] == "completed"]
    totals = completed.groupby("region")["amount"].sum()
    return totals.nlargest(10).reset_index()