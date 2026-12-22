import pandas as pd


def count_plans(df):
    """Return (counts per plan, share per plan, plan-by-channel count table)."""
    counts = df["plan"].value_counts()
    shares = df["plan"].value_counts(normalize=True)
    table = pd.crosstab(df["plan"], df["channel"])
    return counts, shares, table