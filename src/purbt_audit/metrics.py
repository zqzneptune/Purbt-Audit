"""Pure metric functions: fold changes, gene selection, DEG weights and the four scoring metrics.

All functions are deterministic and take plain arrays. Conventions: ``(records, genes)`` arrays hold log2 fold changes
against the record's own control; a *line* (context) is a group of records that share a cell line, cell type or donor.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as _sps


def rowcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation along the last axis; 0 where either vector has no variance."""
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    den = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    num = (a * b).sum(-1)
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0)


def seurat_hvg(n: int, total: np.ndarray, sumsq: np.ndarray, n_top: int, n_bins: int = 20) -> np.ndarray:
    """Indices of highly variable genes (Seurat dispersion) from sums and sums of squares of normalized counts over n cells."""
    mean = total / n
    var = (sumsq - n * mean**2) / (n - 1)
    mean = np.where(mean == 0, 1e-12, mean)
    disp = var / mean
    disp = np.where(disp == 0, np.nan, disp)
    df = pd.DataFrame({"mean": np.log1p(mean), "disp": np.log(disp)})
    df["bin"] = pd.cut(df["mean"], bins=n_bins)
    g = df.groupby("bin", observed=False)["disp"]
    mu, sd = g.mean(), g.std(ddof=1)
    one_gene = sd.isnull()  # a bin with a single gene gets a normalized dispersion of 1
    sd[one_gene] = mu[one_gene]
    mu[one_gene] = 0
    norm = (df["disp"].to_numpy() - mu.loc[df["bin"]].to_numpy()) / sd.loc[df["bin"]].to_numpy()
    order = np.argsort(-np.nan_to_num(norm, nan=-np.inf), kind="stable")
    return np.sort(order[:n_top])


def select_hvg(n: int, total: np.ndarray, sumsq: np.ndarray, detected: np.ndarray, n_top: int,
               min_frac: float = 0.01) -> np.ndarray:
    """:func:`seurat_hvg` among the genes detected in at least ``min_frac`` of the n cells; indices into all genes."""
    eligible = np.flatnonzero(detected >= min_frac * n)
    return eligible[seurat_hvg(n, total[eligible], sumsq[eligible], n_top)]


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p values of a vector."""
    n = len(p)
    order = np.argsort(p)
    q = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1)
    return out


def bh_rows(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p values along the last axis of a matrix."""
    order = np.argsort(p, axis=1)
    ranked = np.take_along_axis(p, order, 1) * p.shape[1] / np.arange(1, p.shape[1] + 1)
    q = np.minimum.accumulate(ranked[:, ::-1], 1)[:, ::-1].clip(max=1)
    out = np.empty_like(q)
    np.put_along_axis(out, order, q, 1)
    return out


def deg_one_vs_rest(n: np.ndarray, total: np.ndarray, sumsq: np.ndarray):
    """Welch t test (overestimated variance) of each group against the other groups pooled.

    ``n``: (groups,); ``total`` and ``sumsq``: (groups, genes), sums of log1p values from one context, unit and cell part.
    Returns ``(t, adjusted p)``, both (groups, genes). A group or rest with fewer than 2 cells gets t = 0 and p = 1.
    """
    t = np.zeros(total.shape)
    padj = np.ones(total.shape)
    big_n, big_t, big_s = n.sum(), total.sum(0), sumsq.sum(0)
    for i in range(len(n)):
        ng, nr = n[i], big_n - n[i]
        if ng < 2 or nr < 2:
            continue
        mg, mr = total[i] / ng, (big_t - total[i]) / nr
        vg = np.maximum(sumsq[i] - ng * mg**2, 0) / (ng - 1)
        vr = np.maximum(big_s - sumsq[i] - nr * mr**2, 0) / (nr - 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            res = _sps.ttest_ind_from_stats(mg, np.sqrt(vg), ng, mr, np.sqrt(vr), ng, equal_var=False)
        t[i] = np.nan_to_num(res.statistic)
        padj[i] = bh(np.where(np.isnan(res.pvalue), 1.0, res.pvalue))
    return t, padj


def deg_weights(t: np.ndarray) -> np.ndarray:
    """Per-row gene weights: |t| min-max scaled, squared, normalized to sum 1 (0 for a row without spread)."""
    a = np.abs(t)
    lo, hi = a.min(-1, keepdims=True), a.max(-1, keepdims=True)
    w = np.where(hi > lo, (a - lo) / np.where(hi > lo, hi - lo, 1), 0) ** 2
    s = w.sum(-1, keepdims=True)
    return np.where(s > 0, w / np.where(s > 0, s, 1), 0)


def lfc(treated: np.ndarray, control: np.ndarray, eps: float) -> np.ndarray:
    """log2 fold change of linear means with pseudocount ``eps``."""
    return np.log2(treated + eps) - np.log2(control + eps)


def interpolate(duplicate: np.ndarray, negative: np.ndarray, padj: np.ndarray) -> np.ndarray:
    """``alpha * duplicate + (1 - alpha) * negative`` with ``alpha = 1 - padj``; a missing p value gives alpha 0."""
    alpha = 1.0 - np.where(np.isnan(padj), 1.0, padj)
    return alpha * duplicate + (1.0 - alpha) * negative


def wmse(pred: np.ndarray, truth: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted squared error per record; ``w`` sums to 1 over genes."""
    return (w * (pred - truth) ** 2).sum(-1)


def nir(pred: np.ndarray, truth: np.ndarray, metric: str = "l2", genes: np.ndarray | None = None) -> np.ndarray:
    """Per record of one line: fraction of the other records whose truth is farther from the prediction than its own.

    ``pred``, ``truth``: (records, genes). Ties count one half. ``metric="l1"`` gives the Manhattan variant. ``genes``: optional
    boolean (records, genes); row i's distances use only its genes.
    """
    n = len(pred)
    if n < 2:
        raise ValueError("nir needs at least two records")
    d = np.empty((n, n))
    for i in range(n):
        diff = truth - pred[i] if genes is None else truth[:, genes[i]] - pred[i, genes[i]]
        d[i] = np.abs(diff).sum(1) if metric == "l1" else np.sqrt((diff * diff).sum(1))
    own = np.diag(d)[:, None]
    farther = (d > own).sum(1) + 0.5 * ((d == own).sum(1) - 1)
    return farther / (n - 1)


def drf(cand: np.ndarray, neg: np.ndarray, higher_is_better: bool) -> np.ndarray:
    """Dynamic Range Fraction of a candidate against a negative reference, clipped to [-1, 1]."""
    x = (cand - neg) / (1 - neg + 1e-6) if higher_is_better else (neg - cand) / (neg + 1e-6)
    return np.clip(x, -1, 1)


def line_mean(x: np.ndarray, by_line: list[np.ndarray]) -> np.ndarray:
    """Each row replaced by the mean of its line's rows. ``by_line``: row indices per line, covering every row."""
    out = np.full_like(x, np.nan, dtype=float)
    for i in by_line:
        out[i] = x[i].mean(0)
    if not np.isfinite(out).all():
        raise ValueError("by_line must cover every row")
    return out


def line_center(x: np.ndarray, by_line: list[np.ndarray]) -> np.ndarray:
    """``x`` minus its line mean; entries below 1e-9 in size are set to 0, so a pure line shift centers to exactly 0."""
    c = x - line_mean(x, by_line)
    c[np.abs(c) < 1e-9] = 0
    return c


def ls_score(pred: np.ndarray, truth: np.ndarray, neg: np.ndarray, mu_score: np.ndarray | None = None) -> np.ndarray:
    """Line-specific score (LS): correlation of the prediction's and the truth's deviation from the negative control."""
    return rowcorr(pred - neg, truth - (neg if mu_score is None else mu_score))


def ls_centered(pred: np.ndarray, truth: np.ndarray, mu: np.ndarray, by_line: list[np.ndarray]) -> np.ndarray:
    """Line-centered LS: correlate ``pred - mu`` and ``truth`` per record after removing each one's line mean.

    A residual that is constant within a line scores 0.
    """
    return rowcorr(line_center(pred - mu, by_line), line_center(truth, by_line))


def split_parts(rank_main: np.ndarray, rank_rep: np.ndarray, m: int) -> dict[str, np.ndarray]:
    """Boolean masks over one condition's cells: all, halves A and B, a size-m part of B and a size-m replicate part."""
    n = len(rank_main)
    pos = np.empty(n, int)
    pos[np.argsort(rank_main)] = np.arange(n)
    pos_rep = np.empty(n, int)
    pos_rep[np.argsort(rank_rep)] = np.arange(n)
    a = pos < n // 2
    return {"all": np.ones(n, bool), "A": a, "B": ~a, "Bm": ~a & (pos < n // 2 + m), "Rm": pos_rep < m}
