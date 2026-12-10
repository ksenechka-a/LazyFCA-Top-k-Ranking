import numpy as np

METRICS = ("precision", "support", "lift", "locality", "hybrid", "random")


def rank_candidates(cs, class_counts, n_objects, rng):
    cls = np.array([c.cls for c in cs], int)
    tp = np.array([c.tp for c in cs], float)
    fp = np.array([c.fp for c in cs], float)
    loc = np.array([c.locality for c in cs])
    Pc = class_counts[cls]
    Nc = n_objects - Pc
    precision = tp / (tp + fp)
    support = tp / Pc
    lift = precision / (Pc / n_objects)
    return {
        "precision": precision,
        "support": support,
        "lift": lift,
        "locality": loc,
        "hybrid": precision * loc,
        "random": rng.random(len(cs)),
    }
