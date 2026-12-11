from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURE_DIR = ROOT / "reports" / "figures"

SEED = 42

TIMESTAMP_COLUMNS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


def setup_style():
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams["figure.dpi"] = 100
    pd.set_option("display.precision", 3)


def save_figure(name):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / f"{name}.png", bbox_inches="tight")
    plt.show()


def read_raw(name):
    return pd.read_csv(RAW_DIR / f"{name}.csv")


def read_orders():
    return pd.read_csv(
        PROCESSED_DIR / "orders.csv.gz",
        parse_dates=TIMESTAMP_COLUMNS,
    )
