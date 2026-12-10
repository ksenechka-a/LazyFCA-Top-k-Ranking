from dataclasses import dataclass
from time import perf_counter
import numpy as np
from sklearn.neighbors import NearestNeighbors
from .descriptions import meet
from .pattern_structure import MixedPatterns
from .ranking_metrics import METRICS, rank_candidates
from .topk_selection import STRATEGIES, KS, select_topk, weighted_vote


@dataclass
class Candidate:
    pattern: object
    cls: int
    tp: int
    fp: int
    locality: float
    source_index: int
    n_conditions: int


class LazyFCA:
    def __init__(
        self,
        n_bins=8,
        nearest_per_class=32,
        random_per_class=16,
        seed=42,
        drop_page_values=False,
    ):
        self.n_bins = n_bins
        self.nearest_per_class = nearest_per_class
        self.random_per_class = random_per_class
        self.seed = seed
        self.drop_page_values = drop_page_values

    def fit(self, X, y):
        start = perf_counter()
        self.X = X.copy()
        self.y = np.asarray(y, dtype=int)

        # Prepare the descriptions used for coverage and distances
        self.ps = MixedPatterns(self.n_bins, self.drop_page_values).fit(X, y)
        self.train_vectors = self.ps.neighbor_vectors(
            self.ps.train_num, self.ps.train_cat
        )
        self.class_indices = [np.flatnonzero(self.y == c) for c in [0, 1]]
        self.neighbors = []
        self.random_sources = []
        rng = np.random.default_rng(self.seed)

        # Store nearest and random sources for each class
        for c, idx in enumerate(self.class_indices):
            model = NearestNeighbors(
                n_neighbors=min(self.nearest_per_class, len(idx)),
                algorithm="brute",
                n_jobs=1,
            )
            model.fit(self.train_vectors[idx])
            self.neighbors.append(model)
            self.random_sources.append(
                rng.choice(
                    idx, size=min(self.random_per_class, len(idx)), replace=False
                )
            )

        self.fit_seconds = perf_counter() - start

        return self

    def candidates(self, qn, qc, source_ids):
        result = []
        seen = set()

        for idx in source_ids:
            idx = int(idx)
            cls = int(self.y[idx])
            p = meet(qn, qc, self.ps.train_num[idx], self.ps.train_cat[idx])
            key = (p, cls)
            if key in seen:
                continue
            seen.add(key)
            coverage = self.ps.coverage(p)
            tp = (coverage & self.ps.class_bits[cls]).bit_count()
            fp = coverage.bit_count() - tp
            assert tp >= 1  # The training source always lies inside its own candidate
            result.append(
                Candidate(
                    p, cls, tp, fp, self.ps.locality(p), idx, len(self.ps.conditions(p))
                )
            )

        return result

    def scores(self, cs, rng):
        return rank_candidates(cs, self.ps.class_counts, self.ps.n, rng)

    select = staticmethod(select_topk)

    probability = staticmethod(weighted_vote)

    def predict_grid(self, X, keep_indices=(), verbose=False):
        started = perf_counter()
        qn, qc = self.ps.transform(X)
        vectors = self.ps.neighbor_vectors(qn, qc)
        near = []

        for cls, nn in enumerate(self.neighbors):
            _, local = nn.kneighbors(vectors)
            near.append(self.class_indices[cls][local])

        # Use the same candidate set for all ranking methods
        configs = [(m, s, k) for m in METRICS for s in STRATEGIES for k in KS]
        probs = {cfg: np.zeros(len(X)) for cfg in configs}
        stats = []
        saved = {}
        rng = np.random.default_rng(self.seed + 12345)

        # Generate local candidates separately for each query
        for j in range(len(X)):
            ids = np.unique(
                np.r_[
                    near[0][j],
                    near[1][j],
                    self.random_sources[0],
                    self.random_sources[1],
                ]
            )
            cs = self.candidates(qn[j], qc[j], ids)
            scores = self.scores(cs, rng)
            for metric in METRICS:
                for strategy in STRATEGIES:
                    for k in KS:
                        selected = self.select(cs, scores[metric], k, strategy)
                        probs[metric, strategy, k][j] = self.probability(cs, selected)
            stats.append(
                {
                    "generated": len(cs),
                    "source_objects": len(ids),
                    "singleton_fraction": float(np.mean([c.tp == 1 for c in cs])),
                    "mean_candidate_coverage": float(
                        np.mean([c.tp + c.fp for c in cs])
                    ),
                }
            )
            if j in keep_indices:
                saved[j] = (cs, scores)
            if verbose and (j + 1) % 500 == 0:
                print(f"  processed {j+1}/{len(X)} queries", flush=True)

        elapsed = perf_counter() - started

        return (
            probs,
            stats,
            saved,
            {
                "prediction_seconds": elapsed,
                "milliseconds_per_query": elapsed * 1000 / max(1, len(X)),
            },
        )

    def explain(self, row, metric, strategy, k):
        qn, qc = self.ps.transform(row)
        v = self.ps.neighbor_vectors(qn, qc)
        ids = []

        for cls, nn in enumerate(self.neighbors):
            _, idx = nn.kneighbors(v)
            ids.extend(self.class_indices[cls][idx[0]].tolist())
            ids.extend(self.random_sources[cls].tolist())

        cs = self.candidates(qn[0], qc[0], np.unique(ids))
        scores = self.scores(cs, np.random.default_rng(self.seed + 12345))
        sel = self.select(cs, scores[metric], k, strategy)
        details = []

        # Save each selected pattern and its training examples
        for i in sel:
            z = cs[int(i)]
            pc = int(self.ps.class_counts[z.cls])
            cov = self.ps.coverage(z.pattern)
            supporters = [
                idx
                for idx in range(self.ps.n)
                if ((cov >> idx) & 1) and self.y[idx] == z.cls
            ]
            opposers = [
                idx
                for idx in range(self.ps.n)
                if ((cov >> idx) & 1) and self.y[idx] != z.cls
            ]
            details.append(
                {
                    "class": z.cls,
                    "tp": z.tp,
                    "fp": z.fp,
                    "fn": pc - z.tp,
                    "tn": self.ps.n - pc - z.fp,
                    "precision": z.tp / (z.tp + z.fp),
                    "support": z.tp / pc,
                    "lift": (z.tp / (z.tp + z.fp)) / (pc / self.ps.n),
                    "locality": z.locality,
                    "score": float(scores[metric][int(i)]),
                    "full_conditions": self.ps.describe(z.pattern),
                    "compact_training_equivalent_conditions": self.ps.describe(
                        z.pattern, compress=True
                    ),
                    "source_training_position": z.source_index,
                    "supporter_positions": supporters[:5],
                    "opposer_positions": opposers[:5],
                }
            )

        return {
            "positive_vote": self.probability(cs, sel),
            "generated_count": len(cs),
            "retained_count": len(sel),
            "candidates": details,
        }
