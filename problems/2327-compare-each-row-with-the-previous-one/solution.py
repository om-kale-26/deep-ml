import pandas as pd


def add_previous_day(df):
    """Sort by store and date, then add
    prev_sales, change and pct_change within
    each store."""
    out = df.sort_values(["store", "date"], kind="mergesort").copy()

    out["prev_sales"] = out.groupby("store")["sales"].shift(1)
    out["change"] = out["sales"] - out["prev_sales"]
    out["pct_change"] = 100 * (out["sales"] - out["prev_sales"]) / out["prev_sales"]

    return out