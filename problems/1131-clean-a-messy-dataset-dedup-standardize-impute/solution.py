import pandas as pd
from datetime import datetime


def _parse_date(val):
    s = str(val).strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S", "%d-%m-%Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return pd.to_datetime(s).strftime("%Y-%m-%d")


def solution(df):
    out = df.copy()

    # 1. Standardize name
    out["name"] = out["name"].astype(str).str.strip().str.title()

    # 2. Standardize date to YYYY-MM-DD without format="mixed"
    out["date"] = out["date"].map(_parse_date)

    # 3. Deduplicate (keep first) and reset index
    out = out.drop_duplicates(keep="first").reset_index(drop=True)

    # 4. Impute missing values using post-dedup mean
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    out["value"] = out["value"].fillna(out["value"].mean())

    return out