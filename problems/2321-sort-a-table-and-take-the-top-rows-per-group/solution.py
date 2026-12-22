import pandas as pd


def top_products_per_store(df, n):
    """Return each store's n best-selling products, sorted as described."""
    sorted_df = df.sort_values(
        by=["store", "units", "product"],
        ascending=[True, False, True],
    )
    top_df = sorted_df.groupby("store", sort=False).head(n)
    return top_df[["store", "product", "units"]].copy()