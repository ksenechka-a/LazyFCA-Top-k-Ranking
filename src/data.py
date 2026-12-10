from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
NUMERIC = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]
CATEGORICAL = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]


def load_data():
    df = pd.read_csv(ROOT / "data/raw/online_shoppers_intention.csv")
    y = df.pop("Revenue").astype(int).to_numpy()

    return df, y


def make_split(X, y, seed):
    # Group exact predictor duplicates even if their labels disagree
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    trval, te = next(
        StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups)
    )
    tr_local, va_local = next(
        StratifiedGroupKFold(4, shuffle=True, random_state=seed + 1000).split(
            X.iloc[trval], y[trval], groups[trval]
        )
    )
    tr, va = trval[tr_local], trval[va_local]

    assert not (
        set(groups[tr]) & set(groups[va])
        or set(groups[tr]) & set(groups[te])
        or set(groups[va]) & set(groups[te])
    )

    return tr, va, te


def eda(X, y):
    all_df = X.assign(Revenue=y)
    groups = pd.util.hash_pandas_object(X, index=False)
    summary = {
        "n_rows": len(X),
        "n_predictors": X.shape[1],
        "n_numeric": len(NUMERIC),
        "n_categorical": len(CATEGORICAL),
        "missing_values": int(X.isna().sum().sum()),
        "class_counts": {
            str(k): int(v) for k, v in pd.Series(y).value_counts().items()
        },
        "positive_rate": float(y.mean()),
        "exact_duplicate_rows": int(all_df.duplicated().sum()),
        "duplicate_predictor_rows": int(groups.duplicated().sum()),
        "contradictory_predictor_groups": int(
            pd.DataFrame({"group": groups, "y": y})
            .groupby("group")
            .y.nunique()
            .gt(1)
            .sum()
        ),
    }

    return summary
