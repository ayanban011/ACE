"""Statistics used by every experiment table (bootstrap CIs, permutation tests, Holm)."""

import itertools
from typing import Callable, Dict, List, Sequence

import numpy as np
from scipy.stats import spearmanr


def bootstrap_ci(units: Sequence, stat: Callable, n_boot: int = 1000, level: float = 0.95,
                 seed: int = 0):
    """Percentile CI of ``stat(sample)`` resampling *units* (e.g. seeds) with replacement.

    ``units`` is a list; ``stat`` receives a list of resampled units.
    Returns (point, lo, hi).
    """
    rng = np.random.default_rng(seed)
    units = list(units)
    point = stat(units)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(units), len(units))
        v = stat([units[i] for i in idx])
        if np.isfinite(v):
            vals.append(v)
    a = (1 - level) / 2
    return float(point), float(np.percentile(vals, 100 * a)), float(np.percentile(vals, 100 * (1 - a)))


def signflip_test(diffs: Sequence[float], alternative: str = "greater", n_mc: int = 100_000,
                  seed: int = 0) -> float:
    """Paired sign-flip permutation test on per-unit differences.

    Exact for <= 16 units, Monte Carlo otherwise. With n units the smallest
    attainable p-value is 2**-n, so p < 0.01 needs at least 7 paired units.
    """
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    obs = d.mean()
    if n <= 16:
        signs = np.array(list(itertools.product([1, -1], repeat=n)))
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([1, -1], size=(n_mc, n))
    null = (signs * d).mean(1)
    if alternative == "greater":
        return float((null >= obs - 1e-12).mean())
    if alternative == "less":
        return float((null <= obs + 1e-12).mean())
    return float((np.abs(null) >= abs(obs) - 1e-12).mean())


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni adjusted p-values."""
    keys = sorted(pvals, key=lambda k: pvals[k])
    m = len(keys)
    adj, running = {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        adj[k] = running
    return adj


def spearman_ci(x, y, n_boot=1000, seed=0):
    x, y = np.asarray(x), np.asarray(y)
    units = list(range(len(x)))
    f = lambda idx: spearmanr(x[idx], y[idx])[0]
    return bootstrap_ci(units, lambda u: f(np.array(u)), n_boot, seed=seed)
