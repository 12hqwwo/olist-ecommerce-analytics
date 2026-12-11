# Olist E-commerce Analytics & Customer Insights

Analysis of 99,441 Brazilian e-commerce orders (2016-2018): delivery performance, customer reviews, segmentation and retention.

## Structure

```text
├── data/
│   ├── raw/          Olist CSV files
│   └── processed/    order-level table built by notebook 01
├── notebooks/        analysis, run in numeric order
├── src/olist/        reusable code
├── reports/figures/  exported charts
└── tests/            leakage tests
```

| Notebook | Content |
|---|---|
| `01_data_cleaning` | Merge tables, missing values, timestamp checks |
| `02_delivery_and_reviews_eda` | Delays by time and geography, effect on reviews |
| `03_rfm_and_cohort` | Rule-based RFM segments, monthly retention |
| `04_review_sentiment_tfidf` | TF-IDF classifiers on Portuguese reviews |
| `05_delivery_delay_xgboost` | Delay prediction, model comparison, backtest |

## Key results

- 6.77% of delivered orders are late. Mean review score drops from 4.29 to 2.10 at 4-7 days late.
- 97% of customers buy once. High-value one-time buyers hold 56% of revenue.
- Sentiment (TF-IDF + Logistic Regression): 0.898 accuracy, 0.891 macro F1.
- Delay prediction (XGBoost): ROC-AUC 0.817 on a random split, 0.636 in monthly walk-forward. Not production-ready.

## Run

Download the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) into `data/raw/`.

```bash
pip install -r requirements.txt
jupyter lab
```

```bash
pytest
```
