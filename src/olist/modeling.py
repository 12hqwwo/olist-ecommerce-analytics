import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from olist.config import SEED
from olist.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def time_split(data, valid_share=0.15, test_share=0.15):
    purchased = data["order_purchase_timestamp"]
    valid_start = purchased.quantile(1 - valid_share - test_share)
    test_start = purchased.quantile(1 - test_share)

    train = data[
        (purchased < valid_start)
        & (data["order_delivered_customer_date"] < valid_start)
    ]
    valid = data[(purchased >= valid_start) & (purchased < test_start)]
    test = data[purchased >= test_start]

    return train, valid, test


def random_split(data, valid_share=0.15, test_share=0.15):
    train, holdout = train_test_split(
        data,
        test_size=valid_share + test_share,
        stratify=data["is_late"],
        random_state=SEED,
    )
    valid, test = train_test_split(
        holdout,
        test_size=test_share / (valid_share + test_share),
        stratify=holdout["is_late"],
        random_state=SEED,
    )

    return train, valid, test


def preprocessor():
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = OneHotEncoder(handle_unknown="ignore", min_frequency=50)

    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )


def candidate_models():
    estimators = {
        "Baseline": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(
            C=0.1, max_iter=2000, class_weight="balanced"
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=200,
            class_weight="balanced",
            random_state=SEED,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=20,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=400,
            learning_rate=0.02,
            max_depth=4,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=10,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=SEED,
        ),
    }

    return {
        name: make_pipeline(preprocessor(), estimator)
        for name, estimator in estimators.items()
    }


def best_threshold(target, probability):
    precision, recall, thresholds = precision_recall_curve(target, probability)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)

    return thresholds[np.argmax(f1[:-1])]


def evaluate(target, probability, threshold):
    predicted = (probability >= threshold).astype(int)

    return {
        "PR-AUC": average_precision_score(target, probability),
        "ROC-AUC": roc_auc_score(target, probability),
        "Precision": precision_score(target, predicted, zero_division=0),
        "Recall": recall_score(target, predicted),
        "F1": f1_score(target, predicted),
    }


def compare_models(train, valid, test):
    fitted, thresholds, rows = {}, {}, []

    for name, model in candidate_models().items():
        model.fit(train[FEATURES], train["is_late"])
        fitted[name] = model

        for split, frame in [("valid", valid), ("test", test)]:
            probability = model.predict_proba(frame[FEATURES])[:, 1]

            if split == "valid":
                thresholds[name] = best_threshold(frame["is_late"], probability)

            scores = evaluate(frame["is_late"], probability, thresholds[name])
            rows.append({"model": name, "split": split, **scores})

    results = pd.DataFrame(rows).set_index(["split", "model"])

    return results, fitted, thresholds


def walk_forward(data, names, first_month, last_month):
    rows = []

    for start in pd.date_range(first_month, last_month, freq="MS"):
        purchased = data["order_purchase_timestamp"]
        train = data[data["order_delivered_customer_date"] < start]
        month = data[
            (purchased >= start)
            & (purchased < start + pd.offsets.MonthBegin(1))
        ]
        models = candidate_models()

        for name in names:
            models[name].fit(train[FEATURES], train["is_late"])
            probability = models[name].predict_proba(month[FEATURES])[:, 1]

            rows.append(
                {
                    "month": start.strftime("%Y-%m"),
                    "model": name,
                    "late_rate": month["is_late"].mean(),
                    "PR-AUC": average_precision_score(
                        month["is_late"], probability
                    ),
                    "ROC-AUC": roc_auc_score(month["is_late"], probability),
                }
            )

    return pd.DataFrame(rows)
