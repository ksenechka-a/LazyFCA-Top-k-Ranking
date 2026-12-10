import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import ROOT, load_data, make_split
from src.pattern_structure import MixedPatterns
from src.concept_lattice import build_pattern_lattice


def layout(concepts, edges):
    levels = {}
    for i, concept in enumerate(concepts):
        levels.setdefault(len(concept.extent), []).append(i)
    order = {level: list(ids) for level, ids in levels.items()}

    # Reorder each level by its neighbours to reduce crossings
    for iteration in range(16):
        levels_in_order = sorted(levels, reverse=iteration % 2 == 0)
        for level in levels_in_order:
            positions = {
                node: (j + 0.5) / len(ids)
                for ids in order.values()
                for j, node in enumerate(ids)
            }

            def barycentre(node):
                neighbours = [b if a == node else a for a, b in edges if node in (a, b)]
                return (
                    np.mean([positions[j] for j in neighbours])
                    if neighbours
                    else positions[node]
                )

            order[level].sort(key=lambda node: (barycentre(node), node))

    return {
        node: ((j + 0.5) / len(ids), level)
        for level, ids in order.items()
        for j, node in enumerate(ids)
    }


def run():
    X, y = load_data()
    train, _, _ = make_split(X, y, 42)
    ps = MixedPatterns().fit(X.iloc[train], y[train])
    saved = json.loads((ROOT / "results/seed_42/explanations.json").read_text())
    query = next(item for item in saved if item["original_csv_row"] == 228)

    # Use five actual sources of retained candidates, from both classes
    ranks = [7, 1, 8, 2, 9]
    candidates = [query["candidates"][rank - 1] for rank in ranks]
    positions = [item["source_training_position"] for item in candidates]
    rows = train[positions]
    assert len(set(rows)) == 5
    assert set(y[rows]) == {0, 1}

    numeric = ps.train_num[positions]
    categorical = ps.train_cat[positions]
    concepts, edges = build_pattern_lattice(numeric, categorical)
    result_dir = ROOT / "results"
    figure_dir = ROOT / "figures"
    result_dir.mkdir(exist_ok=True)
    figure_dir.mkdir(exist_ok=True)

    objects = X.iloc[rows].copy()
    objects.insert(0, "object", [f"o{i+1}" for i in range(5)])
    objects.insert(1, "csv_row", rows)
    objects.insert(2, "class", y[rows])
    objects.insert(3, "candidate_rank", ranks)
    objects.to_csv(result_dir / "lattice_objects.csv", index=False)

    records = []
    for i, concept in enumerate(concepts):
        intent = concept.intent
        conditions = (
            ps.describe(intent) if intent is not None else ["TOP: formal empty box"]
        )
        records.append(
            {
                "concept": f"C{i+1:02d}",
                "extent": " ".join(f"o{j+1}" for j in concept.extent) or "empty",
                "csv_rows": " ".join(str(int(rows[j])) for j in concept.extent),
                "extent_size": len(concept.extent),
                "intent": " AND ".join(conditions) or "unrestricted",
                "lower_bins": (
                    json.dumps(intent.lower) if intent is not None else "null"
                ),
                "upper_bins": (
                    json.dumps(intent.upper) if intent is not None else "null"
                ),
                "categories": json.dumps(intent.cats) if intent is not None else "null",
            }
        )
    pd.DataFrame(records).to_csv(result_dir / "lattice_concepts.csv", index=False)
    pd.DataFrame(
        [{"upper": f"C{a+1:02d}", "lower": f"C{b+1:02d}"} for a, b in edges]
    ).to_csv(result_dir / "lattice_edges.csv", index=False)

    # Check that every intersection is present and every pair has a unique join
    extent_sets = {frozenset(c.extent) for c in concepts}
    for a in extent_sets:
        for b in extent_sets:
            assert a & b in extent_sets
            upper_bounds = [c for c in extent_sets if a | b <= c]
            smallest = set.intersection(*(set(c) for c in upper_bounds))
            assert frozenset(smallest) in extent_sets
    summary = {
        "scope": "Exact lattice of a five-object restricted pattern structure, not the full dataset lattice",
        "training_seed": 42,
        "query_csv_row": 228,
        "source_candidate_ranks": ranks,
        "object_csv_rows": rows.tolist(),
        "features": list(X.columns),
        "preprocessing": "Existing training-fitted MixedPatterns; no fitting on the subset",
        "empty_extent": "Formal empty box TOP",
        "concepts": len(concepts),
        "hasse_edges": len(edges),
        "all_pairs_meet_and_join_checked": True,
    }
    (result_dir / "lattice_summary.json").write_text(json.dumps(summary, indent=2))

    xy = layout(concepts, edges)
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    for a, b in edges:
        ax.plot(
            [xy[a][0], xy[b][0]], [xy[a][1], xy[b][1]], color="0.57", lw=0.85, zorder=1
        )
    for i, concept in enumerate(concepts):
        extent = (
            "{" + " ".join(str(j + 1) for j in concept.extent) + "}"
            if concept.extent
            else "∅"
        )
        ax.text(
            *xy[i],
            f"C{i+1:02d}\n{extent}",
            ha="center",
            va="center",
            fontsize=10,
            bbox={
                "facecolor": "white",
                "edgecolor": "0.25",
                "linewidth": 0.6,
                "pad": 3,
            },
            zorder=2,
        )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.5, 5.55)
    ax.axis("off")
    fig.suptitle("Concept lattice", fontsize=17, y=0.98)
    fig.text(
        0.5,
        0.925,
        f"Five training sessions | 17 predictors | {len(concepts)} concepts",
        ha="center",
        fontsize=11,
    )
    fig.subplots_adjust(left=0.025, right=0.975, top=0.89, bottom=0.045)
    fig.savefig(figure_dir / "concept_lattice.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
