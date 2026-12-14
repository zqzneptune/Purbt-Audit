"""Closed-form linear probes and structural baselines.

Every probe predicts the residual of a record from its drug (perturbation) mean, so ``drug_mean`` is the zero probe. All fits
are exact and iteration free: penalties are chosen by exact leave-one-line-out error from a fixed grid, and nothing is seeded
except the random fold assignment of :func:`evaluate_probe_cv` and :func:`derangement`.

Shapes: ``n`` training lines, ``T`` drugs, ``G`` genes. ``r`` holds residual responses ``(n, T, G)``, ``mask`` the records that
exist ``(n, T)``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from purbt_audit import metrics as M
from purbt_audit.metrics import rowcorr
from purbt_audit.params import DEFAULT_SEED, RIDGE_C_GRID, RIDGE_K_GRID, TEMPLATE_K_GRID, ProbeParams
from purbt_audit.shift import offset_share


def standardize(train: np.ndarray, new: np.ndarray, floor: float = 0.05, clip: float = 5.0):
    """Per-gene z scores of log1p expression from the training lines, floored in scale and clipped."""
    m, s = train.mean(0), np.maximum(train.std(0), floor)
    return np.clip((train - m) / s, -clip, clip), np.clip((new - m) / s, -clip, clip)


def diag_loo_mse(z: np.ndarray, r: np.ndarray, lam: float) -> float:
    """Leave-one-line-out squared error of a per-(drug, gene) ridge slope on a gene-matched feature.

    ``z``: (n, G) standardized feature; ``r``: (n, T, G) residual responses. Returns the summed squared error.
    """
    s_zr = np.einsum("ig,itg->tg", z, r)
    s_zz = (z * z).sum(0)
    total = 0.0
    for i in range(z.shape[0]):
        slope = (s_zr - z[i][None, :] * r[i]) / (s_zz - z[i] ** 2 + lam)[None, :]
        total += float(((r[i] - z[i][None, :] * slope) ** 2).sum())
    return total


def ridge_loo_mse(z: np.ndarray, r: np.ndarray, lam: float) -> float:
    """Leave-one-out squared error of multi-output ridge by the hat-matrix shortcut. ``z``: (n, d), ``r``: (n, m)."""
    d = z.shape[1]
    h = z @ np.linalg.solve(z.T @ z + lam * np.eye(d), z.T)
    fit = h @ r
    resid = (r - fit) / (1.0 - np.diag(h))[:, None]
    return float((resid**2).sum())


def ridge_fit(z: np.ndarray, r: np.ndarray, lam: float) -> np.ndarray:
    """Multi-output ridge coefficients ``(z'z + lam I)^-1 z'r``."""
    return np.linalg.solve(z.T @ z + lam * np.eye(z.shape[1]), z.T @ r)


def reduced_rank_predict(z: np.ndarray, r: np.ndarray, lam: float, z_new: np.ndarray, rank: int) -> np.ndarray:
    """Reduced-rank ridge: project the coefficients onto the top ``rank`` right-singular directions of the fitted values."""
    b = ridge_fit(z, r, lam)
    fitted = z @ b
    vt = np.linalg.svd(fitted, full_matrices=False)[2]
    vk = vt[:rank]
    return (z_new @ b) @ vk.T @ vk


def line_template(z: np.ndarray, r: np.ndarray, mask: np.ndarray, z_new: np.ndarray, n_pc: int = 10,
                  ks: tuple[float, ...] = TEMPLATE_K_GRID):
    """Rank-1 line template: one residual vector per line shared by all drugs, predicted by ridge from the top PCs of ``z``.

    ``z``: (n, G); ``r``: (n, T, G); ``mask``: (n, T). Returns ``(prediction of shape (len(z_new), G), chosen penalty factor)``.
    """
    b = (r * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
    vt = np.linalg.svd(z, full_matrices=False)[2][:n_pc]
    zp, zp_new = z @ vt.T, z_new @ vt.T
    scale = np.trace(zp.T @ zp) / len(vt)
    k = min(ks, key=lambda k: ridge_loo_mse(zp, b, k * scale))
    return zp_new @ ridge_fit(zp, b, k * scale), k


def per_drug_ridge(z: np.ndarray, r: np.ndarray, mask: np.ndarray, z_new: np.ndarray, ks: tuple[float, ...] = RIDGE_K_GRID):
    """Per drug and gene, the ridge slope of the residual on the same gene's z, with an intercept (centered per drug).

    The penalty is k times the number of lines with the drug; one k for all, by exact leave-one-line-out error. Drugs with fewer
    than 2 lines get slope 0. Returns ``(prediction of shape (len(z_new), T, G), chosen k)``.
    """
    parts = []
    for t in range(r.shape[1]):
        i = np.flatnonzero(mask[:, t])
        if len(i) >= 2:
            zbar = z[i].mean(0)
            zc = z[i] - zbar
            y = r[i, t] - r[i, t].mean(0)
            parts.append((t, len(i), zbar, zc, y, (zc * y).sum(0), (zc * zc).sum(0)))

    def loo(k):
        total = 0.0
        for _, n, _, zc, y, szy, szz in parts:
            den = szz + k * n
            h = 1.0 / n + zc**2 / den
            total += (((y - zc * (szy / den)) / (1.0 - h)) ** 2).sum()
        return total

    k = min(ks, key=loo)
    out = np.zeros((len(z_new), r.shape[1], r.shape[2]))
    for t, n, zbar, _, _, szy, szz in parts:
        out[:, t] = (z_new - zbar) * (szy / (szz + k * n))
    return out, k


def ridge_per_task(z: np.ndarray, r: np.ndarray, mask: np.ndarray, z_new: np.ndarray,
                   cs: tuple[float, ...] = RIDGE_C_GRID):
    """Exact closed-form multi-output ridge with an intercept, one fit per task (drug).

    ``z``: (n, d) features of the training lines; ``r``: (n, T, G) responses (ignored where ``mask`` is False); ``mask``: (n, T);
    ``z_new``: (m, d). Task t uses the lines with ``mask[:, t]``; tasks with fewer than 2 lines predict 0. One penalty
    ``lambda = c * mean(diag K)``, K the centered linear kernel of the task, is shared by all tasks and chosen from ``cs`` by the
    exact leave-one-line-out error (hat-matrix shortcut, summed over tasks and outputs). No iteration, no seeds.
    Returns ``(prediction of shape (m, T, G), chosen c)``.
    """
    parts = []
    for t in range(r.shape[1]):
        i = np.flatnonzero(mask[:, t])
        if len(i) < 2:
            continue
        zbar = z[i].mean(0)
        zc = z[i] - zbar
        ybar = r[i, t].mean(0)
        yc = r[i, t] - ybar
        s, u = np.linalg.eigh(zc @ zc.T)
        s = np.clip(s, 0.0, None)
        parts.append((t, len(i), zbar, zc, ybar, yc, s, u, u.T @ yc, max(float(s.mean()), 1e-12), (u * u)))

    def loo(c):
        total = 0.0
        for _, n, _, _, _, yc, s, u, uty, scale, u2 in parts:
            shrink = s / (s + c * scale)
            resid = yc - u @ (shrink[:, None] * uty)
            lev = 1.0 / n + u2 @ shrink
            total += float(((resid / (1.0 - lev)[:, None]) ** 2).sum())
        return total

    best = min(cs, key=loo)
    out = np.zeros((len(z_new), r.shape[1], r.shape[2]))
    for t, n, zbar, zc, ybar, _, s, u, uty, scale, _ in parts:
        dual = u @ (uty / (s + best * scale)[:, None])
        out[:, t] = ybar + ((z_new - zbar) @ zc.T) @ dual
    return out, best


def derangement(n: int, seed: int | np.random.Generator = DEFAULT_SEED) -> np.ndarray:
    """A random permutation of ``range(n)`` without fixed points (n of at least 2); ``seed`` may be a generator."""
    if n < 2:
        raise ValueError("a derangement needs n of at least 2")
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if not (p == np.arange(n)).any():
            return p


PROBES = ("drug_mean", "line_template", "per_drug_ridge", "ridge")


def _fold_ids(n: int, folds: int | None, seed: int) -> list[np.ndarray]:
    if folds is None or folds >= n:
        return [np.array([i]) for i in range(n)]
    if folds < 2:
        raise ValueError("folds must be None or at least 2")
    return [np.sort(f) for f in np.array_split(np.random.default_rng(seed).permutation(n), folds)]


def evaluate_probe_cv(truth: np.ndarray, mask: np.ndarray, features: np.ndarray | None = None, probe: str = "ridge",
                      weights: np.ndarray | None = None, params: ProbeParams | None = None,
                      line_names: list[str] | None = None, drug_names: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Cross-validated score of a closed-form probe over held-out lines.

    ``truth``: (n lines, T drugs, G genes) log2 fold changes; ``mask``: (n, T) records present; ``features``: (n, d) per-line
    features (for ``line_template`` and ``per_drug_ridge`` the (n, G) log1p expression of the lines, matched to genes; for
    ``ridge`` any embedding); ``weights``: optional (n, T, G) gene weights summing to 1 per record (default uniform).
    ``probe`` is one of :data:`PROBES`. Each fold fits on the other lines (drug means, standardization, penalty) and predicts the
    held-out lines, the leave-one-line-out design when ``params.folds`` is None.

    Returns ``records`` (per record WMSE, NIR, LS, centered LS), ``summary`` (metric means), ``shift`` (offset share of the
    truth residual and LS minus centered LS) and ``penalties`` (chosen penalty per fold).
    """
    params = ProbeParams() if params is None else params
    if probe not in PROBES:
        raise ValueError(f"probe must be one of {PROBES}")
    truth, mask = np.asarray(truth, float), np.asarray(mask, bool)
    n, t_n, g_n = truth.shape
    if mask.shape != (n, t_n):
        raise ValueError("mask must have shape (lines, drugs)")
    if probe != "drug_mean" and features is None:
        raise ValueError(f"probe {probe!r} needs features")
    w = np.full(truth.shape, 1.0 / g_n) if weights is None else np.asarray(weights, float)
    line_names = [str(i) for i in range(n)] if line_names is None else list(line_names)
    drug_names = [str(i) for i in range(t_n)] if drug_names is None else list(drug_names)
    pred = np.full(truth.shape, np.nan)
    mu_all = np.full(truth.shape, np.nan)
    penalties = []
    for f, test in enumerate(_fold_ids(n, params.folds, params.seed)):
        train = np.setdiff1d(np.arange(n), test)
        mt = mask[train]
        count = mt.sum(0)
        mu = np.where(count[:, None] > 0, (truth[train] * mt[:, :, None]).sum(0) / np.maximum(count, 1)[:, None], np.nan)
        r = np.where(mt[:, :, None], truth[train] - np.nan_to_num(mu)[None], 0.0)
        resid = np.zeros((len(test), t_n, g_n))
        if probe != "drug_mean":
            x = np.asarray(features, float)
            if probe == "ridge":
                z, z_new = standardize(x[train], x[test], params.standardize_floor, params.standardize_clip)
                resid, k = ridge_per_task(z, r, mt, z_new, params.ridge_c_grid)
            elif probe == "per_drug_ridge":
                z, z_new = standardize(x[train], x[test], params.standardize_floor, params.standardize_clip)
                resid, k = per_drug_ridge(z, r, mt, z_new, params.ridge_k_grid)
            else:
                z, z_new = standardize(x[train], x[test], params.standardize_floor, params.standardize_clip)
                line_part, k = line_template(z, r, mt, z_new, min(params.n_pc, min(z.shape)), params.template_k_grid)
                resid = np.repeat(line_part[:, None, :], t_n, axis=1)
            penalties.append((f, k))
        pred[test] = mu[None] + resid
        mu_all[test] = mu[None]
    rec = np.argwhere(mask & np.isfinite(mu_all).all(-1))
    if len(rec) == 0:
        raise ValueError("no record has a drug mean from the other lines")
    li, ti = rec[:, 0], rec[:, 1]
    p, y, mu, ww = pred[li, ti], truth[li, ti], mu_all[li, ti], w[li, ti]
    by_line = [np.flatnonzero(li == i) for i in np.unique(li)]
    nir = np.full(len(rec), np.nan)
    for ix in by_line:
        if len(ix) > 1:
            nir[ix] = M.nir(p[ix], y[ix])
    ls = M.ls_score(p, y, mu)
    lsc = M.ls_centered(p, y - mu, mu, by_line)
    records = pd.DataFrame({"line": [line_names[i] for i in li], "drug": [drug_names[i] for i in ti],
                            "wmse": M.wmse(p, y, ww), "nir": nir, "ls": ls, "ls_centered": lsc})
    summary = pd.DataFrame({"metric": ["wmse", "nir", "ls", "ls_centered"],
                            "mean": [records.wmse.mean(), np.nanmean(nir), ls.mean(), lsc.mean()]})
    share = offset_share(y - mu, np.array([line_names[i] for i in li]))
    shift = pd.DataFrame({"item": ["offset_share_of_truth_residual", "ls_minus_ls_centered"],
                          "value": [share["overall"], float((ls - lsc).mean())]})
    pen = pd.DataFrame(penalties, columns=["fold", "penalty"])
    return {"records": records, "summary": summary, "shift": shift, "penalties": pen}


__all__ = ["PROBES", "standardize", "rowcorr", "diag_loo_mse", "ridge_loo_mse", "ridge_fit", "reduced_rank_predict",
           "line_template", "per_drug_ridge", "ridge_per_task", "derangement", "evaluate_probe_cv"]
