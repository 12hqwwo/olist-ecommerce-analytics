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

## Architecture

```mermaid
flowchart TD
    raw[("data/raw<br/>9 Olist CSV files")]
    clean["cleaning.py<br/>clean, merge, distance"]
    table[("data/processed<br/>orders.csv.gz, one row per order")]

    eda["02 Delivery and review analysis"]
    customers["customers.py<br/>03 RFM and cohort"]
    nlp["text.py<br/>04 TF-IDF sentiment"]
    features["features.py<br/>leakage-safe features"]
    models["modeling.py<br/>05 delay prediction"]

    figures[("reports/figures")]

    raw --> clean --> table
    table --> eda
    table --> customers
    table --> nlp
    table --> features --> models
    eda --> figures
    customers --> figures
    nlp --> figures
    models --> figures
```

Logic lives in `src/olist/`. Notebooks only call it and present results.

## Data processing

### Cleaning

| Problem | Handling |
|---|---|
| Events recorded out of order | 1,382 orders flagged, not dropped |
| Delivery date before purchase date | Date set to missing |
| Missing product category | English translation, then original name, then `unknown` |
| Missing product weight or size | Median value |
| Coordinates outside Brazil | Removed, then median taken per zip code |
| Several items or payments per order | Aggregated to one row, first seller and category kept |
| Several reviews per order | Latest answer kept |

A delivery is **late** when the delivery date is after the promised date. Time of day is ignored.

### Customer segmentation

- Recency and Monetary are scored 1-5 by quintile.
- Frequency is scored by actual count (1 order = 1, 2 = 3, 3+ = 5), because 97% of customers buy once.
- Segments are assigned by ordered rules on those values.
- Cohorts group customers by first purchase month. Months not yet observable stay empty.

### Review text

1. Lowercase and remove non-letters.
2. Unify negation spellings (`nao`, `não`).
3. Remove Portuguese stopwords but keep negations.
4. Stem with RSLP.
5. TF-IDF with unigrams and bigrams, up to 20,000 features.

Reviews with 4-5 stars are positive, 1-3 stars negative. Models are compared with 5-fold cross-validation, then tested on a 20% hold-out.

### Delay features

Only information available at purchase time is used.

| Group | Features |
|---|---|
| Order | items, sellers, price, freight, weight, volume, category |
| Geography | distance, states, same-state flag, distance per promised day |
| Time | promised days, hour, weekday, month |
| History | past orders, late rate and delivery days by seller, route and state |
| Current load | 14-day late rate and delivery days, 7-day order volume |

History counts a past order only if it was **delivered before** the new purchase. Tests in `tests/` check that changing a future outcome does not change any history value.

### Modelling

- Numeric features: median imputation and scaling.
- Categorical features: one-hot encoding, rare values grouped.
- Imbalance (6.8% late): class weights for Logistic Regression and tree models, tuned decision threshold for all models.
- Random and time splits: 70% train, 15% validation, 15% test. The threshold maximises F1 on validation.
- Walk-forward: retrain each month on completed deliveries, then predict that month.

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
