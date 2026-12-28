import pandas as pd


def join_orders_to_customers(orders, customers):
    """Left join orders to customers on
    customer_id and add a True/False
    matched column."""
    merged = pd.merge(
        orders.copy(),
        customers.copy(),
        on="customer_id",
        how="left",
        indicator=True,
    )
    merged["matched"] = merged["_merge"] == "both"
    cols = ["order_id", "customer_id", "amount", "name", "matched"]
    return merged[cols]