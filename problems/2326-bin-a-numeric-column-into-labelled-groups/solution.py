import pandas as pd


def count_by_band(df, edges, labels):
    """Return one row per band with the number of ages in [lower edge, upper edge)."""
    bands = pd.cut(df["age"], bins=edges, labels=labels, right=False)
    counts = bands.value_counts(sort=False)
    return pd.DataFrame({
        "band": counts.index.astype(str),
        "count": counts.values,
    })