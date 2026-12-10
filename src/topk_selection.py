import numpy as np

STRATEGIES = ("shared", "balanced_quota")
KS = (1, 3, 5, 10)


def select_topk(cs, score, k, strategy):
    # Secondary tie breaks are shared by all metrics, and deterministic
    tp = np.array([c.tp for c in cs])
    fp = np.array([c.fp for c in cs])
    loc = np.array([c.locality for c in cs])
    order = np.lexsort((np.arange(len(cs)), -loc, fp, -tp, -score))

    if strategy == "shared" or k == 1:
        return order[:k]

    # Reserve part of the same total k for each class
    take = []
    quota = k // 2

    for cls in [0, 1]:
        take.extend(
            i
            for i in order
            if cs[i].cls == cls and len([t for t in take if cs[t].cls == cls]) < quota
        )
    # With odd k, the remaining slot follows the global order
    for idx in order:
        if len(take) >= k:
            break
        if int(idx) not in take:
            take.append(int(idx))

    return np.asarray(take[:k], dtype=int)


def weighted_vote(cs, selected):
    # Fixed aggregation for every ranking metric: precision-weighted voting
    weight = np.array(
        [cs[int(i)].tp / (cs[int(i)].tp + cs[int(i)].fp) for i in selected]
    )
    labels = np.array([cs[int(i)].cls for i in selected])

    return float(np.sum(weight * labels) / np.sum(weight)) if len(selected) else 0.0
