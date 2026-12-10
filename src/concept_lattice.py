from dataclasses import dataclass
import numpy as np

from .descriptions import Pattern


@dataclass(frozen=True)
class PatternConcept:
    extent: tuple
    intent: object


def build_pattern_lattice(numeric, categorical):
    numeric = np.asarray(numeric)
    categorical = np.asarray(categorical)
    n = len(numeric)

    if numeric.ndim != 2 or categorical.ndim != 2 or len(categorical) != n:
        raise ValueError("Descriptions must be two matching two-dimensional arrays")
    if n == 0 or n > 16:
        raise ValueError("Use between 1 and 16 objects for exact subset enumeration")

    # None denotes the formal empty box, not an unrestricted description
    closed = {(): None}

    for mask in range(1, 1 << n):
        indices = [i for i in range(n) if mask & (1 << i)]
        lower = numeric[indices].min(axis=0)
        upper = numeric[indices].max(axis=0)
        first = categorical[indices[0]]
        cats = np.where(np.all(categorical[indices] == first, axis=0), first, -1)

        # All coordinates and all fixed categories must match
        matches = np.all((numeric >= lower) & (numeric <= upper), axis=1)
        matches &= np.all((cats < 0) | (categorical == cats), axis=1)
        extent = tuple(int(i) for i in np.flatnonzero(matches))
        intent = Pattern(
            tuple(lower.tolist()), tuple(upper.tolist()), tuple(cats.tolist())
        )
        closed[extent] = intent

    extents = sorted(closed, key=lambda a: (-len(a), a))
    concepts = [PatternConcept(a, closed[a]) for a in extents]
    sets = [set(a) for a in extents]
    covers = []

    # Only immediate inclusion pairs become Hasse edges
    for upper_id, upper in enumerate(sets):
        for lower_id, lower in enumerate(sets):
            if lower < upper and not any(lower < middle < upper for middle in sets):
                covers.append((upper_id, lower_id))

    return concepts, covers
