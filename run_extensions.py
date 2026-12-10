# Compare coverage counting and test a simple abstention rule
import os

for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(name, "1")
import json, time, platform
import numpy as np
import pandas as pd
from src.data import ROOT, load_data, make_split
from src.candidate_generation import LazyFCA
from src.evaluation import classification_metrics


def run():
    X, y = load_data()
    rows = []

    for seed in [42, 137, 2026]:
        path = ROOT / f"results/seed_{seed}"
        choice = json.loads((path / "frozen_selection.json").read_text())
        pred = np.load(path / "predictions.npz")
        key = f"{choice['ranking']}__{choice['strategy']}__{choice['k']}"
        vote = pred[key]
        actual = pred["y_test"]
        threshold = choice["threshold"]
        # A vote share, not a calibrated probability. Fixed before reading results
        keep = np.abs(vote - threshold) >= 0.05
        stats = classification_metrics(actual[keep], vote[keep], threshold)
        rows.append(
            {
                "seed": seed,
                "margin": 0.05,
                "threshold": threshold,
                "n_test": len(vote),
                "n_answered": int(keep.sum()),
                "n_abstained": int((~keep).sum()),
                "coverage": float(keep.mean()),
                "abstention_rate": float((~keep).mean()),
                "positive_coverage": float(keep[actual == 1].mean()),
                "negative_coverage": float(keep[actual == 0].mean()),
                **{"answered_" + k: v for k, v in stats.items() if k != "threshold"},
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/abstention.csv", index=False)
    tr, va, te = make_split(X, y, 42)
    start = time.perf_counter()
    model = LazyFCA(seed=42).fit(X.iloc[tr], y[tr])
    setup = time.perf_counter() - start
    # First 16 validation objects, deterministic sources; no test labels involved
    qn, qc = model.ps.transform(X.iloc[va[:16]])
    patterns = []
    sources = np.r_[model.class_indices[0][:32], model.class_indices[1][:32]]
    from src.descriptions import meet
    from src.pattern_structure import bool_bits

    for a, b in zip(qn, qc):
        for idx in sources:
            patterns.append(
                meet(a, b, model.ps.train_num[idx], model.ps.train_cat[idx])
            )

    patterns = list(dict.fromkeys(patterns))

    for p in patterns:
        assert model.ps._coverage(p) == bool_bits(model.ps.naive_coverage(p))

    fast = []
    slow = []

    for repeat in range(7):
        # Alternate order to reduce systematic warm-up effects; bypass the LRU cache
        order = [
            ("fast", lambda p: model.ps._coverage(p)),
            ("slow", lambda p: model.ps.naive_coverage(p)),
        ]
        if repeat % 2:
            order.reverse()
        for label, fun in order:
            start = time.perf_counter()
            for p in patterns:
                fun(p)
            (fast if label == "fast" else slow).append(time.perf_counter() - start)

    timing = {
        "seed": 42,
        "train_n": len(tr),
        "patterns": len(patterns),
        "repeats": 7,
        "same_coverage_for_every_pattern": True,
        "method": "Median of 7 passes, alternating order; uncached bitset intersection vs direct NumPy filtering.",
        "fast_seconds_median": float(np.median(fast)),
        "naive_seconds_median": float(np.median(slow)),
        "speedup": float(np.median(slow) / np.median(fast)),
        "model_setup_seconds": setup,
        "setup_note": "Full model fit, including masks and neighbor storage; benchmark excludes setup for both methods.",
        "fast_passes_seconds": fast,
        "naive_passes_seconds": slow,
        "platform": platform.platform(),
    }
    (ROOT / "results/coverage_benchmark.json").write_text(json.dumps(timing, indent=2))
    print(
        df[["seed", "coverage", "abstention_rate", "answered_f1"]].to_string(
            index=False
        )
    )
    print(json.dumps(timing, indent=2))


if __name__ == "__main__":
    run()
