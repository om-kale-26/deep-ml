import pandas as pd

def select_orders(df, countries, low, high):
    in_country = df["country"].isin(countries)
    in_range = df["amount"].between(low, high, inclusive="both")
    is_vip = df["vip"]
    mask = in_country & (in_range | is_vip)
    return df.loc[mask, ["order_id", "country", "amount"]].copy()