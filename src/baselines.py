from time import perf_counter
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from .data import NUMERIC, CATEGORICAL
from .evaluation import choose_threshold, classification_metrics


def preprocessing(columns):
    numeric = [c for c in NUMERIC if c in columns]

    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        (
                            "log",
                            FunctionTransformer(
                                np.log1p, feature_names_out="one-to-one"
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "encode",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                CATEGORICAL,
            ),
        ]
    )


def run_baselines(Xtr, ytr, Xva, yva, Xte, yte, seed):
    pre = preprocessing(Xtr.columns)
    start = perf_counter()
    tr = pre.fit_transform(Xtr)
    va = pre.transform(Xva)
    te = pre.transform(Xte)
    preprocessing_seconds = perf_counter() - start

    # Try a few settings for each baseline
    definitions = {
        "Logistic regression": [
            LogisticRegression(
                C=c, max_iter=2000, class_weight="balanced", random_state=seed
            )
            for c in [0.1, 1.0, 10.0]
        ],
        "kNN": [
            KNeighborsClassifier(n_neighbors=k, weights="distance", n_jobs=1)
            for k in [5, 15, 31]
        ],
        "Decision tree": [
            DecisionTreeClassifier(
                max_depth=d,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=seed,
            )
            for d in [3, 5, 8, 12]
        ],
        "Random forest": [
            RandomForestClassifier(
                n_estimators=200,
                max_depth=d,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=2,
            )
            for d in [12, None]
        ],
    }
    result = []
    models = {}
    predictions = {}

    # Choose settings on validation and then evaluate on test
    for name, options in definitions.items():
        best = None
        total_fit = 0.0
        for model in options:
            t = perf_counter()
            model.fit(tr, ytr)
            total_fit += perf_counter() - t
            pv = model.predict_proba(va)[:, 1]
            threshold, val_f1 = choose_threshold(yva, pv)
            if best is None or val_f1 > best[0] + 1e-12:
                best = (val_f1, model, threshold, pv)
        vf, model, threshold, pv = best
        t = perf_counter()
        pt = model.predict_proba(te)[:, 1]
        prediction_seconds = perf_counter() - t
        row = {
            "seed": seed,
            "method": name,
            "validation_f1": vf,
            "fit_search_seconds": total_fit,
            "predict_seconds": prediction_seconds,
            "milliseconds_per_query": prediction_seconds * 1000 / len(yte),
            "preprocessing_seconds": preprocessing_seconds,
            "params": str(model.get_params()),
            **classification_metrics(yte, pt, threshold),
        }
        result.append(row)
        models[name] = (model, pre)
        predictions[name] = pt

    result.append(
        {
            "seed": seed,
            "method": "Majority class",
            "validation_f1": 0.0,
            "fit_search_seconds": 0.0,
            "predict_seconds": 0.0,
            **classification_metrics(yte, np.zeros(len(yte)), 0.5),
        }
    )

    return result, models, predictions
