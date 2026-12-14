"""Statistical inference: cluster bootstraps, jackknife intervals, verdict rules and paired contrasts.

Every resampling function takes an explicit ``seed`` and builds its own generator.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from purbt_audit.params import DEFAULT_SEED


def cluster_draws(values: np.ndarray, line: np.ndarray, compound: np.ndarray, draws: int = 10_000,
                  seed: int = DEFAULT_SEED) -> np.ndarray:
    """Bootstrap means over records, resampling lines and compounds independently.

    ``values``: (records,) or (records, k); columns share the draws. A record's weight in a draw is
    (times its line was drawn) x (times its compound was drawn). Returns (draws, k); empty draws are dropped.
    """
    v = np.asarray(values, float)
    v = v.reshape(len(v), -1)
    li = np.unique(line, return_inverse=True)[1]
    ci = np.unique(compound, return_inverse=True)[1]
    nl, nc = li.max() + 1, ci.max() + 1
    count = np.zeros((nl, nc))
    np.add.at(count, (li, ci), 1)
    rng = np.random.default_rng(seed)
    wl = rng.multinomial(nl, np.full(nl, 1 / nl), size=draws).astype(float)
    wc = rng.multinomial(nc, np.full(nc, 1 / nc), size=draws).astype(float)
    den = np.einsum("dl,dl->d", wl, wc @ count.T)
    out = np.empty((draws, v.shape[1]))
    for k in range(v.shape[1]):
        total = np.zeros((nl, nc))
        np.add.at(total, (li, ci), v[:, k])
        out[:, k] = np.einsum("dl,dl->d", wl, wc @ total.T)
    return out[den > 0] / den[den > 0, None]


def interval(draws: np.ndarray) -> tuple[float, float]:
    """95% percentile interval of bootstrap draws."""
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def cluster_bootstrap(values: np.ndarray, line: np.ndarray, compound: np.ndarray, draws: int = 10_000,
                      seed: int = DEFAULT_SEED) -> tuple[float, float, float]:
    """Mean over records and its 95% percentile interval (see :func:`cluster_draws`)."""
    values = np.asarray(values, float)
    return (float(values.mean()), *interval(cluster_draws(values, line, compound, draws, seed)))


def ratio_bootstrap(num: np.ndarray, den: np.ndarray, draws: int = 10_000,
                    seed: int = DEFAULT_SEED) -> tuple[float, float, float]:
    """``sum(num) / sum(den)`` over units and its 95% percentile interval, resampling units with replacement."""
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(num), np.full(len(num), 1 / len(num)), size=draws).astype(float)
    return (float(num.sum() / den.sum()), *interval((w @ num) / (w @ den)))


def jackknife_ci(point: float, jk: np.ndarray) -> tuple[float, float]:
    """Delete-one jackknife interval, ``point +- 1.96 SE``, for a statistic that is quadratic in group means.

    Percentile bootstrap intervals are not centered for such statistics, which is why the jackknife is used for shift energies.
    """
    n = len(jk)
    se = float(np.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum()))
    return point - 1.96 * se, point + 1.96 * se


def inflation_verdict(lo: float, hi: float, threshold: float = 0.05) -> str:
    """Reading of an interval for a half-minus-replicate gap against the inflation threshold."""
    if lo > threshold:
        return "inflation"
    if hi < threshold:
        return "no material inflation"
    return "inconclusive"


def gain(model: np.ndarray, base: np.ndarray, rep: np.ndarray, higher_is_better: bool, line: np.ndarray,
         compound: np.ndarray, draws: int = 10_000, seed: int = DEFAULT_SEED) -> dict:
    """Gain of a model over a base as a fraction of the replicate's advantage over the same base.

    ``g`` is the model's advantage divided by the replicate's, both from means over records. ``g`` and its interval are nan
    unless the whole interval of the replicate's advantage is above 0. ``diff`` is model minus base.
    """
    sign = 1.0 if higher_is_better else -1.0
    v = np.column_stack([model - base, sign * (model - base), sign * (rep - base)])
    d = cluster_draws(v, line, compound, draws, seed)
    out = {"diff": float(v[:, 0].mean()), "g": np.nan, "g_lo": np.nan, "g_hi": np.nan}
    out["diff_lo"], out["diff_hi"] = interval(d[:, 0])
    out["rep_adv"] = float(v[:, 2].mean())
    out["rep_adv_lo"], out["rep_adv_hi"] = interval(d[:, 2])
    if out["rep_adv_lo"] > 0:
        out["g"] = float(v[:, 1].mean() / v[:, 2].mean())
        out["g_lo"], out["g_hi"] = interval(d[:, 1] / d[:, 2])
    return out


def verdict(g: dict, pass_gain: float = 0.10, ls_gain: float = 0.05, out_gain: float = 0.05) -> str:
    """Verdict A, B, C or inconclusive from ``{metric: (g, lo, hi)}`` for ``ls``, ``wmse`` and ``nir``.

    A metric without ``g`` (nan) neither passes nor rules out.
    """
    passes = {m: g[m][0] >= pass_gain and g[m][1] > 0 for m in ["wmse", "nir"]}
    out = {m: g[m][2] < out_gain for m in ["ls", "wmse", "nir"]}
    if all(passes.values()) and g["ls"][0] >= ls_gain and g["ls"][1] > 0:
        return "A"
    if all(out.values()):
        return "B"
    if any(passes.values()) and out["ls"]:
        return "C"
    return "inconclusive"


def paired_contrast_bootstrap(values_a: np.ndarray, values_b: np.ndarray, line: np.ndarray, compound: np.ndarray,
                              draws: int = 10_000, seed: int = DEFAULT_SEED, threshold: float | None = None) -> dict:
    """Paired cluster-bootstrap contrast of two scores measured on the same records.

    The statistic is the mean of ``values_a - values_b`` over records, with lines and compounds resampled independently so
    that the pairing is kept in every draw. With ``threshold`` the interval is also read against it by :func:`inflation_verdict`.
    """
    a, b = np.asarray(values_a, float), np.asarray(values_b, float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("values_a and values_b must be one-dimensional and of equal length")
    d = a - b
    if not np.isfinite(d).all():
        raise ValueError("paired scores must be finite for every record")
    est, lo, hi = cluster_bootstrap(d, line, compound, draws, seed)
    out = {"diff": est, "lo95": lo, "hi95": hi}
    if threshold is not None:
        out["reading"] = inflation_verdict(lo, hi, threshold)
    return out


def paired_contrasts(wide: pd.DataFrame, pairs: list[tuple[str, str]], line: np.ndarray, compound: np.ndarray,
                     draws: int = 10_000, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Paired contrasts of several columns of a records-by-model table (one row per record, one column per model)."""
    rows = []
    for a, b in pairs:
        r = paired_contrast_bootstrap(wide[a].to_numpy(), wide[b].to_numpy(), line, compound, draws, seed)
        rows.append((a, b, r["diff"], r["lo95"], r["hi95"]))
    return pd.DataFrame(rows, columns=["a", "b", "diff", "lo95", "hi95"])
