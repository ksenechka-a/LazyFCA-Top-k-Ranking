# Run the experiments on three train, validation and test splits
import os

for env in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]:
    os.environ.setdefault(env, "1")
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from src.data import ROOT, load_data, make_split, eda
from src.candidate_generation import LazyFCA
from src.baselines import run_baselines
from src.evaluation import classification_metrics, choose_threshold


def cfg_dict(cfg):
    return {"ranking": cfg[0], "strategy": cfg[1], "k": cfg[2]}


def dump(path, obj):
    Path(path).write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            default=lambda x: x.item() if hasattr(x, "item") else str(x),
        )
    )


def selected_indices(y, pred):
    choices = []

    for mask in [
        (y == 1) & (pred == 1),
        (y == 0) & (pred == 0),
        (y == 0) & (pred == 1),
        (y == 1) & (pred == 0),
    ]:
        matches = np.flatnonzero(mask)
        if len(matches):
            choices.append(int(matches[0]))

    for i in np.argsort(np.abs(pred - y)):
        if len(choices) >= 5:
            break
        if int(i) not in choices:
            choices.append(int(i))

    return choices[:5]


def run(seed):
    X, y = load_data()
    tr, va, te = make_split(X, y, seed)

    out = ROOT / "results" / f"seed_{seed}"
    out.mkdir(exist_ok=True)
    split = {
        name: {
            "n": len(idx),
            "positive": int(y[idx].sum()),
            "positive_rate": float(y[idx].mean()),
        }
        for name, idx in [("train", tr), ("validation", va), ("test", te)]
    }
    np.savez_compressed(out / "split_indices.npz", train=tr, validation=va, test=te)
    print(f"Seed {seed} split: {split}", flush=True)

    # Fit descriptions on training data
    model = LazyFCA(seed=seed).fit(X.iloc[tr], y[tr])
    val_probs, val_stats, _, val_times = model.predict_grid(X.iloc[va], verbose=True)
    choices = {}

    # Choose a threshold for each validation configuration
    for cfg, prob in val_probs.items():
        threshold, f1 = choose_threshold(y[va], prob)
        choices[cfg] = (threshold, f1)

    candidates = [c for c in choices if c[0] != "random"]
    chosen = max(candidates, key=lambda c: (choices[c][1], -c[2], c[1] == "shared"))
    # This file is written BEFORE any test labels are evaluated
    selection = {
        **cfg_dict(chosen),
        "threshold": choices[chosen][0],
        "validation_f1": choices[chosen][1],
        "selection_rule": "Maximum validation F1; ties prefer smaller k and shared pool.",
        "test_used_for_selection": False,
    }
    dump(out / "frozen_selection.json", selection)
    print("Validation choice:", selection, flush=True)

    # Evaluate the choices after validation
    test_probs, test_stats, saved, test_times = model.predict_grid(
        X.iloc[te], verbose=True
    )
    rows = []

    for cfg, prob in test_probs.items():
        threshold, vf = choices[cfg]
        rows.append(
            {
                "seed": seed,
                **cfg_dict(cfg),
                "validation_f1": vf,
                "retained_budget": cfg[2],
                "avg_retained": float(
                    np.mean([min(s["generated"], cfg[2]) for s in test_stats])
                ),
                **classification_metrics(y[te], prob, threshold),
            }
        )

    pd.DataFrame(rows).to_csv(out / "test_grid.csv", index=False)
    names = ["__".join(map(str, cfg)) for cfg in test_probs]
    np.savez_compressed(
        out / "predictions.npz",
        y_test=y[te],
        test_indices=te,
        **{name: test_probs[cfg] for name, cfg in zip(names, test_probs)},
    )
    best_prob = test_probs[chosen]
    best_threshold = choices[chosen][0]
    primary = {
        "seed": seed,
        "method": "Lazy FCA selected on validation",
        **selection,
        **classification_metrics(y[te], best_prob, best_threshold),
    }
    vanilla = ("precision", "shared", 5)
    vanilla_prob = test_probs[vanilla]
    vanilla_row = {
        "seed": seed,
        "method": "Lazy FCA vanilla precision k5",
        **cfg_dict(vanilla),
        "validation_f1": choices[vanilla][1],
        **classification_metrics(y[te], vanilla_prob, choices[vanilla][0]),
    }
    random_candidates = [cfg for cfg in choices if cfg[0] == "random"]
    random_best = max(random_candidates, key=lambda c: (choices[c][1], -c[2]))
    random_row = {
        "seed": seed,
        "method": "Random top-k selected on validation",
        **cfg_dict(random_best),
        "validation_f1": choices[random_best][1],
        **classification_metrics(
            y[te], test_probs[random_best], choices[random_best][0]
        ),
    }

    for row in [primary, vanilla_row, random_row]:
        row.update(
            {
                "fit_seconds": model.fit_seconds,
                **test_times,
                "avg_generated": float(np.mean([s["generated"] for s in test_stats])),
                "avg_retained": float(
                    np.mean([min(s["generated"], row["k"]) for s in test_stats])
                ),
            }
        )

    print("Running standard baselines...", flush=True)

    # Use the same data split for the baseline models
    baseline_rows, models, baseline_probs = run_baselines(
        X.iloc[tr], y[tr], X.iloc[va], y[va], X.iloc[te], y[te], seed
    )
    results = [primary, vanilla_row, random_row] + baseline_rows
    pd.DataFrame(results).to_csv(out / "method_comparison.csv", index=False)
    if seed == 42:
        # Five examples span correct positive/negative and available error types
        pred = (best_prob >= best_threshold).astype(int)
        explanations = []
        tree, pre = models["Decision tree"]
        Xt = pre.transform(X.iloc[te])
        paths = tree.decision_path(Xt)
        path_lengths = paths.getnnz(axis=1) - 1
        compact_counts = []
        full_counts = []

        for j in selected_indices(y[te], pred):
            detail = model.explain(X.iloc[te[[j]]], *chosen)
            assert abs(detail["positive_vote"] - best_prob[j]) < 1e-12
            detail.update(
                {
                    "test_position": j,
                    "original_csv_row": int(te[j]),
                    "actual_class": int(y[te[j]]),
                    "predicted_class": int(pred[j]),
                    "threshold": best_threshold,
                    "query": X.iloc[te[j]].to_dict(),
                    "decision_tree_path_conditions": int(path_lengths[j]),
                }
            )
            for c in detail["candidates"]:
                c["source_csv_row"] = int(tr[c["source_training_position"]])
                c["supporter_csv_rows"] = [
                    int(tr[p]) for p in c.pop("supporter_positions")
                ]
                c["opposer_csv_rows"] = [int(tr[p]) for p in c.pop("opposer_positions")]
                compact_counts.append(len(c["compact_training_equivalent_conditions"]))
                full_counts.append(len(c["full_conditions"]))
            explanations.append(detail)

        dump(out / "explanations.json", explanations)
        compact = {
            "seed": seed,
            "selected_k": chosen[2],
            "avg_generated": primary["avg_generated"],
            "avg_retained": primary["avg_retained"],
            "tree_mean_path_conditions_all_test": float(np.mean(path_lengths)),
            "tree_mean_path_conditions_examples": float(
                np.mean([e["decision_tree_path_conditions"] for e in explanations])
            ),
            "mean_full_conditions_per_selected_candidate_examples": float(
                np.mean(full_counts)
            ),
            "mean_compact_conditions_per_selected_candidate_examples": float(
                np.mean(compact_counts)
            ),
            "n_explanation_queries": len(explanations),
            "compression_scope": "Greedy deletion preserves training coverage; not a claim of logical equivalence on all future objects.",
        }
        dump(out / "compactness.json", compact)
    print(f"Seed {seed}: test F1 = {primary['f1']:.3f}", flush=True)

    return primary


def aggregate():
    folders = sorted((ROOT / "results").glob("seed_*"))
    comparisons = []
    grid = []

    for f in folders:
        if (f / "method_comparison.csv").exists():
            comparisons.append(pd.read_csv(f / "method_comparison.csv"))
        if (f / "test_grid.csv").exists():
            grid.append(pd.read_csv(f / "test_grid.csv"))

    if comparisons:
        df = pd.concat(comparisons, ignore_index=True)
        df.to_csv(ROOT / "results/all_method_results.csv", index=False)

    if grid:
        pd.concat(grid, ignore_index=True).to_csv(
            ROOT / "results/all_grid_results.csv", index=False
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 2026])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    (ROOT / "results").mkdir(exist_ok=True)
    X, y = load_data()
    print("EDA:", eda(X, y), flush=True)

    for seed in args.seeds:
        if (
            not args.force
            and (ROOT / f"results/seed_{seed}/method_comparison.csv").exists()
        ):
            print("Using completed seed", seed, flush=True)
            continue

        run(seed)

    aggregate()
