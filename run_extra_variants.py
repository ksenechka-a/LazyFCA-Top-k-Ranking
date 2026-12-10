# Test precision times support and a limit on the number of conditions
import os

for name in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]:
    os.environ.setdefault(name, "1")
import json
import numpy as np
import pandas as pd
from src.data import ROOT, load_data, make_split
from src.candidate_generation import LazyFCA, STRATEGIES, KS
from src.evaluation import choose_threshold, classification_metrics


def predict_variants(model, X, choice):
    qn, qc = model.ps.transform(X)
    vectors = model.ps.neighbor_vectors(qn, qc)
    nearest = [
        model.class_indices[c][nn.kneighbors(vectors, return_distance=False)]
        for c, nn in enumerate(model.neighbors)
    ]
    configs = [(s, k) for s in STRATEGIES for k in KS]
    prob = {cfg: np.zeros(len(X)) for cfg in configs}
    limited = np.full(len(X), np.nan)
    plain = np.zeros(len(X))
    counts = []
    rng = np.random.default_rng(model.seed + 12345)

    for j in range(len(X)):
        ids = np.unique(
            np.r_[
                nearest[0][j],
                nearest[1][j],
                model.random_sources[0],
                model.random_sources[1],
            ]
        )
        cs = model.candidates(qn[j], qc[j], ids)
        scores = model.scores(cs, rng)

        # Combine purity with the fraction of the class covered
        custom = scores["precision"] * scores["support"]
        for cfg in configs:
            prob[cfg][j] = model.probability(
                cs, model.select(cs, custom, cfg[1], cfg[0])
            )
        chosen = model.select(
            cs, scores[choice["ranking"]], choice["k"], choice["strategy"]
        )
        plain[j] = model.probability(cs, chosen)

        # Filter descriptions before selecting top k
        keep = [i for i, c in enumerate(cs) if c.n_conditions <= 12]
        filtered = [cs[i] for i in keep]
        score = scores[choice["ranking"]][keep]
        retained = (
            model.select(filtered, score, choice["k"], choice["strategy"])
            if len(filtered)
            else []
        )
        if len(retained):
            limited[j] = model.probability(filtered, retained)
        counts.append(
            {
                "available_under_cap": len(filtered),
                "retained": len(retained),
                "plain_conditions": float(
                    np.mean([cs[i].n_conditions for i in chosen])
                ),
                "limited_conditions": (
                    float(np.mean([filtered[i].n_conditions for i in retained]))
                    if len(retained)
                    else np.nan
                ),
            }
        )

    return prob, limited, plain, pd.DataFrame(counts)


if __name__ == "__main__":
    X, y = load_data()
    rows = []
    for seed in [42, 137, 2026]:
        path = ROOT / f"results/seed_{seed}"
        tr, va, te = make_split(X, y, seed)
        choice = json.loads((path / "frozen_selection.json").read_text())
        model = LazyFCA(seed=seed).fit(X.iloc[tr], y[tr])
        vp, vl, _, vc = predict_variants(model, X.iloc[va], choice)
        validation = {cfg: choose_threshold(y[va], p) for cfg, p in vp.items()}
        best = max(
            validation,
            key=lambda cfg: (validation[cfg][1], -cfg[1], cfg[0] == "shared"),
        )
        selected = {
            "metric": "precision_times_support",
            "strategy": best[0],
            "k": best[1],
            "threshold": validation[best][0],
            "validation_f1": validation[best][1],
            "separate_size_cap": 12,
            "custom_has_size_constraint": False,
            "cap_uses_frozen_main_configuration": True,
        }
        (path / "extra_selection.json").write_text(json.dumps(selected, indent=2))
        tp, tl, plain, tc = predict_variants(model, X.iloc[te], choice)
        cached = np.load(path / "predictions.npz")[
            f"{choice['ranking']}__{choice['strategy']}__{choice['k']}"
        ]
        assert np.allclose(plain, cached, rtol=0, atol=1e-12)
        row = {
            "seed": seed,
            "variant": "Custom precision * support",
            "coverage": 1.0,
            **selected,
            **classification_metrics(y[te], tp[best], selected["threshold"]),
        }
        rows.append(row)
        answered = np.isfinite(tl)
        rows.append(
            {
                "seed": seed,
                "variant": "Max 12 conditions, frozen main settings",
                "coverage": float(answered.mean()),
                "n_empty": int((~answered).sum()),
                "mean_retained": float(tc.retained.mean()),
                "mean_conditions_before": float(tc.plain_conditions.mean()),
                "mean_conditions_after": float(tc.limited_conditions.mean()),
                **classification_metrics(
                    y[te][answered], tl[answered], choice["threshold"]
                ),
            }
        )
        print("Completed seed", seed, flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results/extra_variants.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
