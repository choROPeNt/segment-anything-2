"""
Fibre volume fraction by Monte Carlo: fibre count from the centres, diameters drawn from a Weibull distribution.

The count (fibres per area, n_A) comes from a lower magnification with reliable centres (20x), the diameter
distribution from a higher one (50x) or from per-fibre circle fits. Per draw:

1. the cells of the specimen (e.g. ``vf_cells`` output: fibre count ``n`` and specimen area per cell) are
   resampled with replacement -> spatial variability of n_A
2. optionally the measured diameter sample is resampled and the Weibull refitted -> parameter uncertainty
3. one diameter per fibre is drawn from Weibull(k, lambda)
4. ``phi = sum(pi d^2 / 4) / (A cos(theta))``; ``cos_theta`` corrects an oblique cut when ``d`` is the true
   (minor-axis) diameter: the section holds ``cos(theta)`` times fewer fibres per area, each with an elliptical
   area ``pi d^2 / (4 cos(theta))``

The expected value equals ``n_A pi lambda^2 Gamma(1 + 2/k) / 4 / cos(theta)`` (``vf_weibull_expected``); the
draws give the spread. A systematic bias of the diameter (edge definition) is not covered by the spread.
"""

from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gamma


def weibull_fit(d: Sequence[float]) -> Tuple[float, float]:
    """Two-parameter Weibull (location 0) maximum-likelihood fit -> ``(k, lam)``."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d) & (d > 0)]
    k, _, lam = stats.weibull_min.fit(d, floc=0)
    return float(k), float(lam)


def weibull_moments(k: float, lam: float) -> dict:
    """Mean, SD, CV and E[d^2] of Weibull(k, lam)."""
    m1 = lam * gamma(1 + 1 / k)
    m2 = lam ** 2 * gamma(1 + 2 / k)
    sd = np.sqrt(m2 - m1 ** 2)
    return {"mean": m1, "sd": sd, "cv": sd / m1, "Ed2": m2}


def vf_weibull_expected(n_per_area: float, k: float, lam: float, cos_theta: float = 1.0) -> float:
    """Expected fibre volume fraction ``n_A pi E[d^2] / 4 / cos(theta)`` (consistent units, e.g. 1/um^2, um)."""
    return n_per_area * np.pi * weibull_moments(k, lam)["Ed2"] / 4 / cos_theta


def vf_monte_carlo(counts: Sequence[int], areas: Sequence[float], k: float, lam: float, n_draws: int = 2000,
                   d_sample: Optional[Sequence[float]] = None, n_refit: int = 100, cos_theta: float = 1.0,
                   resample_cells: bool = True, seed: int = 0) -> pd.DataFrame:
    """Monte Carlo fibre volume fraction.

    *counts* fibres per cell, *areas* specimen area per cell (units of d^2, e.g. um^2). Weibull(*k*, *lam*) for
    the diameters; with *d_sample* the parameters are refitted on *n_refit* bootstrap samples of it and cycled
    through the draws. ``resample_cells=False`` keeps the cells fixed (diameter scatter only).

    Returns one row per draw: ``phi``, ``n_fibres``, ``area``, ``n_per_area``, ``k``, ``lam``, ``d_mean``.
    """
    rng = np.random.default_rng(seed)
    counts = np.asarray(counts, int)
    areas = np.asarray(areas, float)
    params = [(k, lam)]
    if d_sample is not None and n_refit > 0:
        d_sample = np.asarray(d_sample, float)
        d_sample = d_sample[np.isfinite(d_sample) & (d_sample > 0)]
        params = [weibull_fit(rng.choice(d_sample, len(d_sample))) for _ in range(n_refit)]
    rows = []
    for i in range(n_draws):
        if resample_cells:
            idx = rng.integers(0, len(counts), len(counts))
            n, a = counts[idx].sum(), areas[idx].sum()
        else:
            n, a = counts.sum(), areas.sum()
        ki, li = params[i % len(params)]
        d = li * rng.weibull(ki, int(n))
        rows.append({"phi": np.pi * np.sum(d ** 2) / 4 / a / cos_theta, "n_fibres": int(n), "area": a,
                     "n_per_area": n / a, "k": ki, "lam": li, "d_mean": d.mean() if n else np.nan})
    return pd.DataFrame(rows)


def summarize_mc(draws: pd.DataFrame, col: str = "phi", ci: float = 0.95) -> dict:
    """Mean, SD and central *ci* interval of a Monte Carlo column."""
    lo, hi = np.percentile(draws[col], [50 * (1 - ci), 50 * (1 + ci)])
    return {"mean": draws[col].mean(), "sd": draws[col].std(), "lo": lo, "hi": hi}
