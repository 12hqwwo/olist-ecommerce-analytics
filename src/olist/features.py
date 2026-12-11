import numpy as np
import pandas as pd

HISTORY_KEYS = ["seller_id", "route", "customer_state"]

CATEGORICAL_FEATURES = ["customer_state", "seller_state", "category"]

NUMERIC_FEATURES = [
    "estimated_days",
    "distance_km",
    "km_per_promised_day",
    "same_state",
    "items",
    "sellers",
    "price",
    "freight_value",
    "weight_g",
    "volume_cm3",
    "purchase_hour",
    "purchase_dayofweek",
    "purchase_month",
    "seller_id_past_orders",
    "seller_id_past_late_rate",
    "seller_id_past_days",
    "route_past_orders",
    "route_past_late_rate",
    "route_past_days",
    "customer_state_past_late_rate",
    "customer_state_past_days",
    "recent_late_rate_14d",
    "recent_delivery_days_14d",
    "seller_orders_7d",
    "platform_orders_7d",
]


def past_outcomes(orders, key, value):
    known = (
        orders[[key, "order_delivered_customer_date", value]]
        .sort_values("order_delivered_customer_date")
        .copy()
    )

    grouped = known.groupby(key)[value]
    known["count"] = grouped.cumcount() + 1
    known["total"] = grouped.cumsum()

    purchases = (
        orders[[key, "order_purchase_timestamp"]]
        .assign(row=np.arange(len(orders)))
        .sort_values("order_purchase_timestamp")
    )

    matched = pd.merge_asof(
        purchases,
        known,
        left_on="order_purchase_timestamp",
        right_on="order_delivered_customer_date",
        by=key,
        allow_exact_matches=False,
    ).sort_values("row")

    history = matched[["count", "total"]].fillna(0)
    history.index = orders.index

    return history


def recent_average(orders, value, days):
    daily = (
        orders.groupby(orders["order_delivered_customer_date"].dt.normalize())[
            value
        ]
        .agg(["sum", "count"])
        .asfreq("D", fill_value=0)
        .rolling(days, min_periods=1)
        .sum()
    )

    average = (daily["sum"] / daily["count"]).shift(1)

    return orders["order_purchase_timestamp"].dt.normalize().map(average)


def recent_volume(orders, key, days):
    ordered = orders.sort_values([key, "order_purchase_timestamp"])

    counts = (
        ordered.assign(one=1)
        .groupby(key)
        .rolling(f"{days}D", on="order_purchase_timestamp", closed="left")["one"]
        .sum()
    )

    return pd.Series(counts.to_numpy(), index=ordered.index).fillna(0)


def build_delay_features(delivered):
    data = delivered.dropna(subset=["seller_id"]).copy()

    purchased = data["order_purchase_timestamp"]
    promised = data["order_estimated_delivery_date"]

    data["estimated_days"] = (promised - purchased).dt.days
    data["km_per_promised_day"] = data["distance_km"] / data[
        "estimated_days"
    ].clip(lower=1)
    data["same_state"] = (
        data["customer_state"] == data["seller_state"]
    ).astype(int)
    data["route"] = data["seller_state"] + "-" + data["customer_state"]
    data["purchase_hour"] = purchased.dt.hour
    data["purchase_dayofweek"] = purchased.dt.dayofweek
    data["purchase_month"] = purchased.dt.month

    for key in HISTORY_KEYS:
        late = past_outcomes(data, key, "is_late")
        duration = past_outcomes(data, key, "delivery_days")
        count = late["count"].replace(0, np.nan)

        data[f"{key}_past_orders"] = late["count"]
        data[f"{key}_past_late_rate"] = late["total"] / count
        data[f"{key}_past_days"] = duration["total"] / count

    data["recent_late_rate_14d"] = recent_average(data, "is_late", 14)
    data["recent_delivery_days_14d"] = recent_average(data, "delivery_days", 14)

    data["platform"] = "olist"
    data["seller_orders_7d"] = recent_volume(data, "seller_id", 7)
    data["platform_orders_7d"] = recent_volume(data, "platform", 7)

    return data.drop(columns="platform")
