from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Pattern:
    lower: tuple
    upper: tuple
    cats: tuple


def meet(qn, qc, sn, sc):
    return Pattern(
        tuple(np.minimum(qn, sn).tolist()),
        tuple(np.maximum(qn, sn).tolist()),
        tuple(int(a) if a == b else -1 for a, b in zip(qc, sc)),
    )
