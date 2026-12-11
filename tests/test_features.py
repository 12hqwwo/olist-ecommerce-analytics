import pandas as pd

from olist.features import past_outcomes


def make_orders():
    return pd.DataFrame(
        {
            "seller_id": ["a", "a", "a", "b"],
            "order_purchase_timestamp": pd.to_datetime(
                ["2018-01-01", "2018-01-05", "2018-01-20", "2018-01-20"]
            ),
            "order_delivered_customer_date": pd.to_datetime(
                ["2018-01-10", "2018-01-08", "2018-01-30", "2018-01-25"]
            ),
            "is_late": [1, 0, 1, 1],
        }
    )


def test_only_outcomes_known_before_purchase_are_used():
    history = past_outcomes(make_orders(), "seller_id", "is_late")

    assert history["count"].tolist() == [0, 0, 2, 0]
    assert history["total"].tolist() == [0, 0, 1, 0]


def test_row_order_is_preserved():
    shuffled = make_orders().sample(frac=1, random_state=1)

    history = past_outcomes(shuffled, "seller_id", "is_late")

    assert history.index.tolist() == shuffled.index.tolist()


def test_changing_future_outcome_does_not_change_features():
    orders = make_orders()
    changed = orders.copy()
    changed.loc[2, "is_late"] = 0

    pd.testing.assert_frame_equal(
        past_outcomes(orders, "seller_id", "is_late"),
        past_outcomes(changed, "seller_id", "is_late"),
    )
