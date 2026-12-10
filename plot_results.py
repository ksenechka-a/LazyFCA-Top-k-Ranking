from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import ROOT, load_data


def plot_eda():
    X, y = load_data()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))

    axes[0].bar(["No purchase", "Purchase"], np.bincount(y))
    axes[0].set_title("Target classes")

    for ax, column in zip(axes[1:], ["PageValues", "ProductRelated_Duration"]):
        ax.hist(np.log1p(X[column]), bins=35)
        ax.set_title(column)
        ax.set_xlabel("log(1 + value)")

    fig.tight_layout()
    fig.savefig(ROOT / "figures/eda.png", dpi=160)
    plt.close(fig)


def plot_model_comparison():
    results = pd.read_csv(ROOT / "results/all_method_results.csv")
    summary = results.groupby("method")["f1"].agg(["mean", "std"])

    methods = [
        "Lazy FCA vanilla precision k5",
        "Random top-k selected on validation",
        "Lazy FCA selected on validation",
        "Logistic regression",
        "kNN",
        "Decision tree",
        "Random forest",
    ]
    labels = [
        "Vanilla Lazy FCA",
        "Random top-k",
        "Selected Lazy FCA",
        "Logistic regression",
        "kNN",
        "Decision tree",
        "Random Forest",
    ]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(
        labels,
        summary.loc[methods, "mean"],
        xerr=summary.loc[methods, "std"],
        capsize=3,
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Test F1, mean and standard deviation")

    fig.tight_layout()
    fig.savefig(ROOT / "figures/model_comparison.png", dpi=160)
    plt.close(fig)


def plot_f1_vs_k():
    results = pd.read_csv(ROOT / "results/all_grid_results.csv")
    metrics = ["precision", "support", "lift", "locality", "hybrid", "random"]
    strategies = ["shared", "balanced_quota"]
    titles = ["Shared pool", "Per-class quotas"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)

    for ax, strategy, title in zip(axes, strategies, titles):
        for metric in metrics:
            subset = results[
                (results["strategy"] == strategy) & (results["ranking"] == metric)
            ]
            means = subset.groupby("k")["f1"].mean().reindex([1, 3, 5, 10])
            ax.plot(means.index, means.values, marker="o", label=metric)

        ax.set_title(title)
        ax.set_xlabel("Total candidates kept, k")
        ax.set_xticks([1, 3, 5, 10])
        ax.set_ylim(0, 0.8)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Mean test F1")
    axes[1].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(ROOT / "figures/f1_vs_k.png", dpi=180)
    plt.close(fig)


def save_example_tables():
    examples = json.loads((ROOT / "results/seed_42/explanations.json").read_text())
    queries = []
    candidates = []

    for example in examples:
        row = example["original_csv_row"]
        queries.append(
            {
                "csv_row": row,
                "actual": example["actual_class"],
                "predicted": example["predicted_class"],
                "positive_vote": example["positive_vote"],
                "threshold": example["threshold"],
                **example["query"],
            }
        )

        for rank, candidate in enumerate(example["candidates"], start=1):
            candidates.append(
                {
                    "query_row": row,
                    "rank": rank,
                    "class": candidate["class"],
                    "tp": candidate["tp"],
                    "fp": candidate["fp"],
                    "precision": candidate["precision"],
                    "support": candidate["support"],
                    "locality": candidate["locality"],
                    "score": candidate["score"],
                    "conditions": "; ".join(candidate["full_conditions"]),
                    "source_row": candidate["source_csv_row"],
                    "supporter_rows": str(candidate["supporter_csv_rows"]),
                    "opposer_rows": str(candidate["opposer_csv_rows"]),
                }
            )

    pd.DataFrame(queries).to_csv(ROOT / "results/example_queries.csv", index=False)
    pd.DataFrame(candidates).to_csv(
        ROOT / "results/example_candidates.csv", index=False
    )


if __name__ == "__main__":
    (ROOT / "figures").mkdir(exist_ok=True)

    plot_eda()
    plot_model_comparison()
    plot_f1_vs_k()
    save_example_tables()
