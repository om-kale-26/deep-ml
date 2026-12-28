import pandas as pd
import numpy as np


def solution(df, window):
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()
    work = work.sort_values("date").set_index("date")

    full_idx = pd.date_range(start=work.index.min(), end=work.index.max(), freq="D")
    daily = work.reindex(full_idx)

    daily["rolling_mean"] = (
        daily["value"]
        .rolling(f"{int(window)}D", min_periods=1)
        .mean()
    )

    out = daily.reset_index().rename(columns={"index": "date"})
    return out[["date", "value", "rolling_mean"]]