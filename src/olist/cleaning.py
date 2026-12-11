import numpy as np
import pandas as pd

from olist.config import TIMESTAMP_COLUMNS, read_raw

SEQUENCE_RULES = [
    ("order_approved_at", "order_purchase_timestamp"),
    ("order_delivered_carrier_date", "order_approved_at"),
    ("order_delivered_customer_date", "order_delivered_carrier_date"),
]

BRAZIL_LATITUDE = (-34, 6)
BRAZIL_LONGITUDE = (-74, -34)

PRODUCT_SIZE_COLUMNS = [
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
]


def clean_orders(orders):
    orders = orders.drop_duplicates("order_id").copy()

    for column in TIMESTAMP_COLUMNS:
        orders[column] = pd.to_datetime(orders[column], errors="coerce")

    violations = {
        f"{later} < {earlier}": orders[later] < orders[earlier]
        for later, earlier in SEQUENCE_RULES
    }

    orders["has_timestamp_issue"] = pd.DataFrame(violations).any(axis=1)

    impossible = (
        orders["order_delivered_customer_date"]
        < orders["order_purchase_timestamp"]
    )
    orders.loc[impossible, "order_delivered_customer_date"] = pd.NaT

    report = pd.Series(
        {rule: int(mask.sum()) for rule, mask in violations.items()},
        name="rows",
    )

    return orders, report


def clean_products(products, translation):
    products = products.drop_duplicates("product_id").merge(
        translation, on="product_category_name", how="left"
    )

    products["category"] = (
        products["product_category_name_english"]
        .fillna(products["product_category_name"])
        .fillna("unknown")
    )

    sizes = products[PRODUCT_SIZE_COLUMNS]
    products[PRODUCT_SIZE_COLUMNS] = sizes.fillna(sizes.median())

    products["volume_cm3"] = (
        products["product_length_cm"]
        * products["product_height_cm"]
        * products["product_width_cm"]
    )

    return products[["product_id", "category", "product_weight_g", "volume_cm3"]]


def zip_coordinates(geolocation):
    inside = geolocation["geolocation_lat"].between(
        *BRAZIL_LATITUDE
    ) & geolocation["geolocation_lng"].between(*BRAZIL_LONGITUDE)

    return (
        geolocation[inside]
        .groupby("geolocation_zip_code_prefix")[
            ["geolocation_lat", "geolocation_lng"]
        ]
        .median()
    )


def haversine_km(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, [lat1, lng1, lat2, lng2])

    chord = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    )

    return 6371 * 2 * np.arcsin(np.sqrt(chord))


def order_items_summary(items, products):
    items = items.sort_values(["order_id", "order_item_id"]).merge(
        products, on="product_id", how="left"
    )

    return items.groupby("order_id", as_index=False).agg(
        items=("order_item_id", "size"),
        sellers=("seller_id", "nunique"),
        price=("price", "sum"),
        freight_value=("freight_value", "sum"),
        weight_g=("product_weight_g", "sum"),
        volume_cm3=("volume_cm3", "sum"),
        seller_id=("seller_id", "first"),
        category=("category", "first"),
    )


def latest_reviews(reviews):
    return (
        reviews.sort_values("review_answer_timestamp")
        .drop_duplicates("order_id", keep="last")
        .loc[:, ["order_id", "review_score", "review_comment_message"]]
    )


def build_order_table():
    orders, timestamp_report = clean_orders(read_raw("olist_orders_dataset"))

    products = clean_products(
        read_raw("olist_products_dataset"),
        read_raw("product_category_name_translation"),
    )

    items = order_items_summary(read_raw("olist_order_items_dataset"), products)

    payments = (
        read_raw("olist_order_payments_dataset")
        .groupby("order_id", as_index=False)["payment_value"]
        .sum()
    )

    coordinates = zip_coordinates(read_raw("olist_geolocation_dataset"))

    customers = read_raw("olist_customers_dataset").join(
        coordinates, on="customer_zip_code_prefix"
    )

    sellers = read_raw("olist_sellers_dataset").join(
        coordinates, on="seller_zip_code_prefix"
    )

    table = (
        orders.merge(customers, on="customer_id", how="left")
        .merge(items, on="order_id", how="left")
        .merge(
            sellers,
            on="seller_id",
            how="left",
            suffixes=("_customer", "_seller"),
        )
        .merge(payments, on="order_id", how="left")
        .merge(
            latest_reviews(read_raw("olist_order_reviews_dataset")),
            on="order_id",
            how="left",
        )
    )

    table["distance_km"] = haversine_km(
        table["geolocation_lat_customer"],
        table["geolocation_lng_customer"],
        table["geolocation_lat_seller"],
        table["geolocation_lng_seller"],
    )

    return table, timestamp_report


def add_delivery_outcome(orders):
    delivered = orders[
        orders["order_status"].eq("delivered")
        & orders["order_delivered_customer_date"].notna()
    ].copy()

    delivered_on = delivered["order_delivered_customer_date"].dt.normalize()
    promised_on = delivered["order_estimated_delivery_date"].dt.normalize()

    delivered["is_late"] = (delivered_on > promised_on).astype(int)

    delivered["delivery_days"] = (
        delivered["order_delivered_customer_date"]
        - delivered["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400

    return delivered
