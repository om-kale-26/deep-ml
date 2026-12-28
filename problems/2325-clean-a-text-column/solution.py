import pandas as pd


def clean_products(df, keyword):
    parts = df['label'].str.split(":", n=1, expand = True)

    result = pd.DataFrame(
        {
            "sku": df["sku"],
            "category": parts[0].str.strip().str.lower(),
            "name": parts[1].str.replace("_", " ", regex=False).str.strip().str.title()
        }
    )

    mask = result["name"].str.contains(keyword, case=False, regex=False)
    return result.loc[mask].copy()


