# Olist E-commerce Analytics & Customer Insights

End-to-end analysis of 99,441 Brazilian e-commerce orders (2016-2018), covering delivery performance, customer reviews, segmentation and retention.

**Academic team project** · Mar 2026 - May 2026 · Team of 4 · Role: Project Lead & Data Analyst

**Tools:** Python, pandas, NumPy, scikit-learn, XGBoost, NLTK, Matplotlib, Seaborn, Jupyter, pytest

## Business questions

1. How often are orders late, and where?
2. How much does a late delivery hurt the review score?
3. Which customers matter most, and do they come back?
4. Can review text be classified automatically?
5. Can a late delivery be predicted at purchase time?

## What was done

**Data preparation**
- Merged 9 raw tables into one order-level table of 99,441 orders.
- Handled missing product, location and review values.
- Flagged 1,382 orders with out-of-order timestamps.
- Computed seller-to-customer distance from zip code coordinates.

**Delivery and review analysis**
- Compared late rates by month, distance and customer state.
- Measured how review scores change with the length of the delay.

**Customer analytics**
- Built rule-based RFM segments.
- Measured monthly cohort retention.

**Review classification**
- Cleaned Portuguese text (stopwords, stemming, negations kept).
- Trained TF-IDF models: Naive Bayes, Linear SVM, Logistic Regression.

**Delay prediction**
- Engineered seller, route and state history from past deliveries only, to avoid data leakage.
- Compared Logistic Regression, Decision Tree, Random Forest and XGBoost.
- Evaluated with a random split, a time split and a monthly walk-forward backtest.

## Key findings

| Area | Finding |
|---|---|
| Delivery | 6.77% of delivered orders are late |
| Distance | Late rate rises from 4.5% (under 100 km) to 12.0% (over 2,000 km) |
| Reviews | Mean score drops from 4.29 (on time) to 2.10 (4-7 days late) |
| Customers | 97% buy only once |
| Revenue | High-value one-time buyers are 30% of customers and 56% of revenue |

![Review score by delay](reports/figures/review_score_by_delay.png)

![RFM segments](reports/figures/rfm_segments.png)

## Model results

**Review sentiment** (TF-IDF + Logistic Regression): 0.898 accuracy, 0.891 macro F1.

**Delivery delay** (XGBoost):

| Evaluation | ROC-AUC | PR-AUC | Late rate (PR-AUC baseline) |
|---|---|---|---|
| Random split | 0.817 | 0.323 | 0.068 |
| Monthly walk-forward | 0.636 | 0.118 | 0.068 |
| Time split (last 15%) | 0.521 | 0.047 | 0.043 |

Random Forest performs on par with XGBoost on the random split. Accuracy drops sharply on future data because the monthly late rate is unstable, so the model is not ready for production.

![Walk-forward backtest](reports/figures/delay_walk_forward.png)

## Recommendations

- Warn customers before an order is more than 3 days late.
- Encourage a second purchase from recent high-value buyers.
- Send win-back offers to older high-value buyers.
- Collect carrier capacity and holiday data to improve delay prediction.

## Project structure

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
| `03_rfm_and_cohort` | RFM segments, cohort retention |
| `04_review_sentiment_tfidf` | TF-IDF classifiers |
| `05_delivery_delay_xgboost` | Delay prediction, model comparison, backtest |

## How to run

Download the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) into `data/raw/`.

```bash
pip install -r requirements.txt
jupyter lab
```

```bash
pytest
```
