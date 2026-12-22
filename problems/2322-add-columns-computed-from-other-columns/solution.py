import numpy as np
import pandas as pd


def add_order_columns(df, country_names):
    """Return a copy of df with the columns total, size and country added."""
    out = df.copy()
    out["total"] = out["quantity"] * out["unit_price"]
    out["size"] = np.where(out["total"] >= 100, "large", "small")
    out["country"] = out["country_code"].map(country_names).fillna("Other")
    return out