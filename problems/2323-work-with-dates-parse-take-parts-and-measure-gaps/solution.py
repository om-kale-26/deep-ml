import pandas as pd


def add_date_parts(df, start, end):
    result = df.copy()

    result["order_date"] = pd.to_datetime(result["order_date"])
    result["ship_date"] = pd.to_datetime(result["ship_date"])

    result["year"] = result["order_date"].dt.year
    result["month"] = result["order_date"].dt.month
    result["weekday"] = result["order_date"].dt.day_name()
    result["days_to_ship"] = (result["ship_date"] - result["order_date"]).dt.days

    start_dt = pd.to_datetime(start)
    end_dt = pd.to_datetime(end)
    mask = result["order_date"].between(start_dt, end_dt)

    return result.loc[mask].copy()