import pandas as pd


def monthly_totals(df):
    """Return month (YYYY-MM) and total for
    every month from the first to the last,
    zeros included."""
    work = df.copy()
    work["period"] = pd.to_datetime(work["date"]).dt.to_period("M")

    # Sum amounts for each month present in the data
    grouped = work.groupby("period")["amount"].sum()

    # Create a complete range of months from earliest to latest
    full_range = pd.period_range(
        start=work["period"].min(),
        end=work["period"].max(),
        freq="M",
    )

    # Reindex to include missing months with a total of 0
    totals = grouped.reindex(full_range, fill_value=0)

    return pd.DataFrame({
        "month": totals.index.astype(str),
        "total": totals.values,
    })