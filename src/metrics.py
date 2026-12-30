"""How good is a ranking? Input: True/False per clip, best-ranked first."""
import numpy as np


def precision_at_k(matches, k=5):
    """Share of the first k clips that match. Order inside the first k does not count."""
    return float(np.mean(matches[:k]))


def average_precision(matches):
    """Precision at the rank of every matching clip, averaged. 1.0 = all matches come first."""
    matches = np.asarray(matches, dtype=bool)
    if not matches.any():
        return float("nan")  # nothing to find, so no ranking can be right or wrong
    precision = np.cumsum(matches) / np.arange(1, len(matches) + 1)
    return float(precision[matches].mean())


def random_guessing(matches, k=5, runs=2000, seed=0):
    """Mean (precision@k, average precision) over many shuffles. One shuffle could be lucky."""
    rng, matches = np.random.default_rng(seed), np.asarray(matches, dtype=bool)
    shuffled = [rng.permutation(matches) for _ in range(runs)]
    return (float(np.mean([precision_at_k(m, k) for m in shuffled])),
            float(np.mean([average_precision(m) for m in shuffled])))
