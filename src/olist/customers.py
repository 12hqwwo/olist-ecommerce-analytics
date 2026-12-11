import numpy as np
import pandas as pd


def rfm_table(orders):
    snapshot = orders["order_purchase_timestamp"].max() + pd.Timedelta(days=1)

    rfm = orders.groupby("customer_unique_id").agg(
        last_purchase=("order_purchase_timestamp", "max"),
        frequency=("order_id", "nunique"),
        monetary=("payment_value", "sum"),
    )
    rfm["recency"] = (snapshot - rfm["last_purchase"]).dt.days

    rfm["r_score"] = pd.qcut(
        rfm["recency"], 5, labels=[5, 4, 3, 2, 1]
    ).astype(int)
    rfm["m_score"] = pd.qcut(
        rfm["monetary"], 5, labels=[1, 2, 3, 4, 5]
    ).astype(int)
    rfm["f_score"] = np.select(
        [rfm["frequency"] >= 3, rfm["frequency"] == 2], [5, 3], default=1
    )

    return rfm.drop(columns="last_purchase")


def segment_customers(rfm):
    recent = rfm["r_score"] >= 4
    old = rfm["r_score"] <= 2
    repeat = rfm["frequency"] >= 2
    valuable = rfm["m_score"] >= 4

    rules = {
        "Champions": recent & repeat & valuable,
        "Repeat Customers": repeat,
        "New High Value": recent & valuable,
        "New Customers": recent,
        "At Risk High Value": old & valuable,
        "Hibernating": old,
    }

    return rfm.assign(
        segment=np.select(
            list(rules.values()), list(rules.keys()), default="Need Attention"
        )
    )


def cohort_retention(orders):
    activity = orders[["customer_unique_id", "order_purchase_timestamp"]].copy()
    activity["month"] = activity["order_purchase_timestamp"].dt.to_period("M")
    activity["cohort"] = activity.groupby("customer_unique_id")[
        "month"
    ].transform("min")
    activity["offset"] = (activity["month"] - activity["cohort"]).apply(
        lambda difference: difference.n
    )

    counts = activity.pivot_table(
        index="cohort",
        columns="offset",
        values="customer_unique_id",
        aggfunc="nunique",
    )
    sizes = counts[0]
    retention = counts.div(sizes, axis=0)

    last_month = activity["month"].max()

    for cohort in retention.index:
        observable = (last_month - cohort).n
        columns = retention.columns
        retention.loc[cohort, columns <= observable] = retention.loc[
            cohort, columns <= observable
        ].fillna(0)

    return retention, sizes
