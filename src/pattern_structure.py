from functools import lru_cache
import numpy as np
import pandas as pd
from .data import NUMERIC, CATEGORICAL


def bool_bits(values):
    return int.from_bytes(
        np.packbits(np.asarray(values, dtype=np.uint8), bitorder="little").tobytes(),
        "little",
    )


class MixedPatterns:
    def __init__(self, n_bins=8, drop_page_values=False):
        self.n_bins = n_bins
        self.numeric = [
            c for c in NUMERIC if not (drop_page_values and c == "PageValues")
        ]
        self.categorical = list(CATEGORICAL)

    def fit(self, X, y):
        self.cuts = []
        self.nlevels = []
        self.medians = []
        self.cat_values = []
        self.cat_maps = []

        # Fit numeric boundaries using training values
        for col in self.numeric:
            vals = pd.to_numeric(X[col], errors="coerce").to_numpy(float)
            median = float(np.nanmedian(vals))
            vals = np.where(np.isnan(vals), median, vals)
            self.medians.append(median)
            unique = np.unique(vals)
            if len(unique) <= self.n_bins:
                cuts = (unique[:-1] + unique[1:]) / 2
            else:
                cuts = np.unique(
                    np.quantile(vals, np.arange(1, self.n_bins) / self.n_bins)
                )
                cuts = cuts[(cuts > unique[0]) & (cuts < unique[-1])]
                # Preserve the frequent zero/nonzero distinction if quantiles collapse
                if unique[0] == 0 and np.mean(vals == 0) > 0.1:
                    cuts = np.unique(np.r_[cuts, unique[1] / 2])
            self.cuts.append(cuts)
            self.nlevels.append(len(cuts) + 1)

        # Remember the categories seen in training
        for col in self.categorical:
            values = sorted(X[col].fillna("__MISSING__").astype(str).unique())
            self.cat_values.append(values)
            self.cat_maps.append({v: i for i, v in enumerate(values)})

        # Save training descriptions and class counts
        self.train_num, self.train_cat = self.transform(X)
        self.y = np.asarray(y, dtype=int)
        self.n = len(y)
        self.universe = (1 << self.n) - 1
        self.class_bits = [bool_bits(self.y == c) for c in [0, 1]]
        self.class_counts = np.bincount(self.y, minlength=2)

        # Precompute the objects matched by each condition
        self.range_bits = []
        self.category_bits = []

        for j, L in enumerate(self.nlevels):
            self.range_bits.append(
                {
                    (lo, hi): bool_bits(
                        (self.train_num[:, j] >= lo) & (self.train_num[:, j] <= hi)
                    )
                    for lo in range(L)
                    for hi in range(lo, L)
                }
            )

        for j, values in enumerate(self.cat_values):
            self.category_bits.append(
                {v: bool_bits(self.train_cat[:, j] == v) for v in range(len(values))}
            )

        self.coverage = lru_cache(maxsize=30000)(self._coverage)

        return self

    def transform(self, X):
        n = np.empty((len(X), len(self.numeric)), dtype=np.int16)
        cats = np.empty((len(X), len(self.categorical)), dtype=np.int16)

        for j, col in enumerate(self.numeric):
            v = (
                pd.to_numeric(X[col], errors="coerce")
                .fillna(self.medians[j])
                .to_numpy(float)
            )
            n[:, j] = np.searchsorted(self.cuts[j], v, side="right")

        for j, col in enumerate(self.categorical):
            cats[:, j] = (
                X[col]
                .fillna("__MISSING__")
                .astype(str)
                .map(self.cat_maps[j])
                .fillna(-2)
                .to_numpy(np.int16)
            )

        return n, cats

    def neighbor_vectors(self, num, cats):
        parts = [num / np.maximum(np.asarray(self.nlevels) - 1, 1)]

        for j, values in enumerate(self.cat_values):
            parts.append(
                (cats[:, j, None] == np.arange(len(values))[None, :]).astype(float)
            )

        return np.ascontiguousarray(np.column_stack(parts), dtype=np.float64)

    def conditions(self, p):
        out = []

        for j, (lo, hi, L) in enumerate(zip(p.lower, p.upper, self.nlevels)):
            if lo > 0 or hi < L - 1:
                out.append(("numeric", j, self.range_bits[j][lo, hi]))

        for j, v in enumerate(p.cats):
            if v >= 0:
                out.append(("categorical", j, self.category_bits[j].get(v, 0)))

        return out

    def _coverage(self, p):
        conditions = sorted(self.conditions(p), key=lambda t: t[2].bit_count())
        cov = self.universe

        for _, _, bits in conditions:
            cov &= bits

        return cov

    def naive_coverage(self, p):
        mask = np.all((self.train_num >= p.lower) & (self.train_num <= p.upper), axis=1)

        for j, v in enumerate(p.cats):
            if v >= 0:
                mask &= self.train_cat[:, j] == v

        return mask

    def locality(self, p):
        specific = [
            1 - (hi - lo) / (L - 1)
            for lo, hi, L in zip(p.lower, p.upper, self.nlevels)
            if L > 1
        ]
        specific.extend(float(v >= 0) for v in p.cats)

        return float(np.mean(specific)) if specific else 0.0

    def condition_text(self, p, kind, j):
        if kind == "categorical":
            return f"{self.categorical[j]} = {self.cat_values[j][p.cats[j]]}"

        lo, hi = p.lower[j], p.upper[j]
        cuts = self.cuts[j]
        name = self.numeric[j]

        if lo == 0 and hi == len(cuts):
            return f"{name}: unrestricted"

        if lo == 0:
            return f"{name} < {cuts[hi]:.5g}"

        if hi == len(cuts):
            return f"{name} >= {cuts[lo-1]:.5g}"

        return f"{cuts[lo-1]:.5g} <= {name} < {cuts[hi]:.5g}"

    def describe(self, p, compress=False):
        conditions = self.conditions(p)

        if compress:
            target = self.coverage(p)
            # Greedy display compression only: equality of TRAINING coverage
            keep = list(conditions)
            for cond in conditions:
                remaining = [x for x in keep if x is not cond]
                cov = self.universe
                for _, _, bits in remaining:
                    cov &= bits
                if cov == target:
                    keep = remaining
            conditions = keep

        return [self.condition_text(p, kind, j) for kind, j, _ in conditions]

    def metadata(self):
        return {
            "numeric_features": self.numeric,
            "categorical_features": self.categorical,
            "numeric_cutpoints": {
                c: v.tolist() for c, v in zip(self.numeric, self.cuts)
            },
            "categorical_values": dict(zip(self.categorical, self.cat_values)),
            "nominal_bins_requested": self.n_bins,
            "actual_numeric_bin_counts": dict(zip(self.numeric, self.nlevels)),
        }
