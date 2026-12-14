"""End-to-end audit of an unseen-context perturbation benchmark and its four-flag card.

The audit automates four pre-ranking checks: the positive control ceiling (half-cell against replicate control), cell depth and
detection power (records whose controls have no significant gene), control interpolation, and context shifts with their
Context-Shift Decomposition (CSD, ``E = R + N + T``; readouts control-noise share ``N/E`` and reproducible shift bound ``R/E``).

Python::

    tables = audit(truth, neg, records, half=..., rep=..., padj_half=..., padj_rep=..., weights=..., params=AuditParams())
    tables = audit_from_adata(adata, context_col, pert_col, control_label, rep_col, params=AuditParams())
    card = tables["audit_card"]

All arrays are (records, genes) log2 fold changes against the record's own control. ``neg`` is the negative control (mean
response of the same perturbation in other contexts, from the replicate or training side) and ``mu_score`` the same mean on the
scoring side (default ``neg``). ``records`` has the columns ``context`` and ``compound`` and optionally ``n_cells``,
``n_cells_rep``, ``n_dmso`` and ``direction``. The audit describes: its only rule is the inflation rule of the half-minus-replicate
gap, labelled as such, and the card thresholds are conventions of the tool, not findings.

Two designs are supported. With several contexts the negative control is the mean response of the perturbation in the other
contexts and the Context-Shift Decomposition is reported. With one context (``negative_control="other-perturbations"``) the negative
control is the leave-one-out mean of the other perturbations of the same unit and the shift flag is marked not applicable.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from purbt_audit import inference as inf
from purbt_audit import metrics as M
from purbt_audit.params import AuditParams
from purbt_audit.shift import context_index, decompose_shift, offset_share

METRICS = ("wmse", "nir", "ls", "ls_centered")
HIGHER = {"wmse": False, "nir": True, "ls": True, "ls_centered": True}


def _metrics(pred, truth, neg, mu_score, weights, by_context) -> dict[str, np.ndarray]:
    """Per-record metrics of one prediction. LS correlates the prediction's and the truth's deviation from the negative control."""
    out = {"wmse": M.wmse(pred, truth, weights), "ls": M.ls_score(pred, truth, neg, mu_score),
           "ls_centered": M.ls_centered(pred, truth - mu_score, neg, by_context), "nir": np.empty(len(truth))}
    for i in by_context:
        out["nir"][i] = M.nir(pred[i], truth[i]) if len(i) > 1 else np.nan
    return out


def bootstrap_mean(values, context, compound, params: AuditParams, seed: int | None = None):
    """Mean and 95% interval; contexts are resampled only when there are enough of them (otherwise compounds only)."""
    few = len(np.unique(context)) < params.min_contexts_to_resample
    ctx = np.zeros(len(values), int) if few else context
    est, lo, hi = inf.cluster_bootstrap(np.asarray(values, float), ctx, compound, params.bootstrap_draws,
                                        params.seed if seed is None else seed)
    return est, lo, hi, "compounds" if few else "contexts and compounds"


def audit(truth, neg, records: pd.DataFrame, *, mu_score=None, half=None, rep=None, weights=None, padj_half=None,
          padj_rep=None, params: AuditParams | None = None, keep_records: bool = False) -> dict[str, pd.DataFrame]:
    """Tables of control DRF (plain, interpolated), cells, offset share and LS against centered LS.

    ``half``, ``rep``: positive controls (half-cell, replicate) as log2 fold changes, optional. ``padj_*``: gene-wise adjusted p
    values of the control's own cells; with them the interpolated controls (toward ``neg``; toward 0 for LS) are added.
    ``weights``: (records, genes) weights summing to 1 per record (default uniform).
    """
    params = AuditParams() if params is None else params
    truth, neg = np.asarray(truth, float), np.asarray(neg, float)
    mu_score = neg if mu_score is None else np.asarray(mu_score, float)
    w = np.full(truth.shape, 1 / truth.shape[1]) if weights is None else np.asarray(weights, float)
    context, compound = records["context"].to_numpy(), records["compound"].to_numpy()
    # NIR, centered LS and the offset are taken within a context and, if the records carry one, a direction
    group = context if "direction" not in records else np.char.add(np.char.add(context.astype(str), "||"), records["direction"].astype(str).to_numpy())
    by = context_index(group)
    zero = np.zeros_like(truth)
    controls = {"half": half, "rep": rep}
    padj = {"half": padj_half, "rep": padj_rep}
    preds, notes = {}, []
    for k, v in controls.items():
        if v is None:
            continue
        v = np.asarray(v, float)
        preds[k] = (v, v)
        if padj[k] is not None:
            preds[f"{k}_interp"] = (M.interpolate(v, neg, padj[k]), M.interpolate(v, zero, padj[k]))
        else:
            notes.append(f"no padj for {k}: interpolated control skipped")
    scored = {k: (_metrics(p, truth, neg, mu_score, w, by), _metrics(q, truth, neg, mu_score, w, by)) for k, (p, q) in preds.items()}
    negs = _metrics(neg, truth, neg, mu_score, w, by)
    neg_dmso = _metrics(zero, truth, neg, mu_score, w, by)
    ref = {"wmse": negs["wmse"], "nir": negs["nir"], "ls": neg_dmso["ls"], "ls_centered": np.zeros(len(truth))}
    ok = np.isfinite(negs["nir"])
    rows, per_record = [], []
    for metric in METRICS:
        drf = {}
        for k, (p, q) in scored.items():
            val = (q if metric in ("ls", "ls_centered") and k.endswith("_interp") else p)[metric]
            drf[k] = M.drf(val, ref[metric], HIGHER[metric])
            if keep_records:
                per_record.append(pd.DataFrame({"record": np.arange(len(val)), "metric": metric, "control": k, "value": val, "drf": drf[k]}))
            est, lo, hi, how = bootstrap_mean(drf[k][ok], context[ok], compound[ok], params)
            rows.append((metric, k, "drf", est, lo, hi, "", how))
        for suffix in ("", "_interp"):
            if f"half{suffix}" in drf and f"rep{suffix}" in drf:
                gap = (drf[f"half{suffix}"] - drf[f"rep{suffix}"])[ok]
                est, lo, hi, how = bootstrap_mean(gap, context[ok], compound[ok], params)
                rows.append((metric, f"half_minus_rep{suffix}", "drf_gap", est, lo, hi,
                             "inflation rule: " + inf.inflation_verdict(lo, hi, params.inflation_threshold), how))
    drf_table = pd.DataFrame(rows, columns=["metric", "control", "quantity", "mean", "lo95", "hi95", "reading", "bootstrap"])

    cells = []
    for col in ("n_cells", "n_cells_rep"):
        if col in records:
            q = records[col].quantile([0.25, 0.5, 0.75]).to_numpy()
            cells.append((col, "records", len(records), q[0], q[1], q[2]))
    if "n_dmso" in records:
        per = records.groupby("context").n_dmso.median()
        q = per.quantile([0.25, 0.5, 0.75]).to_numpy()
        cells.append(("n_dmso", "contexts (median per context)", len(per), q[0], q[1], q[2]))
        cells.append(("n_dmso_min_context", "contexts", len(per), per.min(), per.min(), per.min()))
    for k in ("half", "rep"):
        if padj[k] is not None:
            p = np.asarray(padj[k], float)
            cells.append((f"{k}_records_zero_significant_genes", "records", len(p), float((p >= params.deg_alpha).all(1).mean()), np.nan, np.nan))
            cells.append((f"{k}_gene_share_alpha_below_0.1", "gene entries", p.size, float((1 - p < 0.1).mean()), np.nan, np.nan))
    cells.append(("truth_weight_share_below_0.1_gene_share", "gene entries", w.size, float((w < 0.1 / w.shape[1]).mean()), np.nan, np.nan))
    cells_table = pd.DataFrame(cells, columns=["item", "unit", "n", "q25_or_value", "median", "q75"])

    resid = truth - mu_score
    share = offset_share(resid, context, group)
    rows = [("offset_share_of_truth_residual", "all", share["overall"])]
    rows += [("offset_share_of_truth_residual", c, v) for c, v in share["per_context"].items()]
    for k, (p, q) in scored.items():
        use = q if k.endswith("_interp") else p
        rows.append(("ls_mean", k, float(use["ls"].mean())))
        rows.append(("ls_centered_mean", k, float(use["ls_centered"].mean())))
        rows.append(("ls_minus_ls_centered", k, float((use["ls"] - use["ls_centered"]).mean())))
    shift_table = pd.DataFrame(rows, columns=["item", "scope", "value"])
    out = {"drf": drf_table, "cells": cells_table, "shift": shift_table, "notes": pd.DataFrame({"note": notes})}
    if keep_records:
        out["_record_scores"] = pd.concat(per_record, ignore_index=True)
    return out


# ---- direct AnnData input ---------------------------------------------------------------------------------------------------


def _scaled_rows(X, scale, rows=None, cols=None):
    """Rows ``rows`` and columns ``cols`` (sorted indices) of ``diag(scale) @ X`` as CSR, built from the stored entries of X.

    Each stored value is ``scale[row] * X[row, col]`` in the dtype the sparse product would give, and stored zeros of X are dropped
    as the product drops them (scales are positive, so no other product is zero), so the values equal those of ``(sp.diags(scale) @ X)[rows][:, cols]``; only the kept entries are allocated (row
    blocks of X are read twice: once to count, once to fill).
    """
    import scipy.sparse as sp
    dtype = np.result_type(scale.dtype, X.dtype)
    rows = np.arange(X.shape[0]) if rows is None else (np.flatnonzero(rows) if np.asarray(rows).dtype == bool else np.asarray(rows))
    colmap = np.arange(X.shape[1]) if cols is None else np.full(X.shape[1], -1, np.int64)
    if cols is not None:
        colmap[np.asarray(cols)] = np.arange(len(cols))
    n_out = X.shape[1] if cols is None else len(cols)
    ip = X.indptr
    step = 1 << 18

    def block(b):
        r = rows[b: b + step]
        st, ln = ip[r].astype(np.int64), (ip[r + 1] - ip[r]).astype(np.int64)
        idx = np.arange(int(ln.sum()), dtype=np.int64) + np.repeat(st - (np.cumsum(ln) - ln), ln)
        v, c = X.data[idx], colmap[X.indices[idx]]
        ok = (c >= 0) & (v != 0)
        return r, ln, idx, v, c, ok

    counts = np.zeros(len(rows), np.int64)
    for b in range(0, len(rows), step):
        r, ln, _, _, _, ok = block(b)
        owner = np.repeat(np.arange(len(r)), ln)
        counts[b: b + len(r)] = np.bincount(owner[ok], minlength=len(r))
    nnz = int(counts.sum())
    itype = np.int32 if max(nnz, n_out) < np.iinfo(np.int32).max else np.int64
    indptr = np.zeros(len(rows) + 1, itype)
    np.cumsum(counts, out=indptr[1:])
    data, indices = np.empty(nnz, dtype), np.empty(nnz, itype)
    for b in range(0, len(rows), step):
        r, ln, _, v, c, ok = block(b)
        sc = np.repeat(scale[r].astype(dtype), ln)[ok]
        lo, hi = int(indptr[b]), int(indptr[b + len(r)])
        np.multiply(v[ok].astype(dtype), sc, out=data[lo:hi])
        indices[lo:hi] = c[ok]
    return sp.csr_matrix((data, indices, indptr), shape=(len(rows), n_out), copy=False)


class _Cells:
    """Cells of an AnnData grouped by (context, unit, perturbation), each group in a seeded random order.

    Control groups are keyed (context, unit, control + SEP + batch); with ``batch_col`` a treated group is matched to the control
    of its own batch, otherwise the batch is empty. Orders: ``order`` (truth half A, half-cell control B), ``order_rep``
    (replicate part) and ``order_half`` (the control halves of the sampling-noise term). ``split="barcode"`` draws the random
    keys by sorted barcode (the order of the file does not matter; barcodes must be unique); ``"seeded"`` draws them in file order.

    The normalized matrix is built once: :meth:`reseed` gives the same cells and genes in the orders of another seed, so repeated
    audits (designs, grids) do not normalize again. Only the counts per 10,000 (``lin``) and their ``log1p`` values on the same
    sparsity pattern are stored; squares of the ``log1p`` values are formed when they are summed. ``panel_only`` stops after the
    gene panel is chosen.
    """

    SEP = "\x1f"
    CHUNK_NNZ = 1 << 25  # stored entries gathered per pass of :meth:`sums` (bounds its working memory)

    def __init__(self, adata, context_col, pert_col, control, rep_col, params: AuditParams, *, batch_col=None, genes=None,
                 panel_only: bool = False):
        import scipy.sparse as sp
        X = adata.X.tocsr() if sp.issparse(adata.X) else sp.csr_matrix(np.asarray(adata.X))
        probe = X.data[: min(len(X.data), 100_000)]
        if len(probe) and (not np.allclose(probe, np.round(probe)) or probe.min() < 0):
            raise ValueError("X must hold raw counts (non-negative integers); got non-integer or negative values")
        obs = adata.obs
        for col in (context_col, pert_col, rep_col, *([batch_col] if batch_col else [])):
            if col not in obs:
                raise ValueError(f"obs lacks column {col!r}")
        total = np.asarray(X.sum(1)).ravel()
        keep = total > 0
        if not keep.all():
            X, obs, total = X[keep], obs.loc[keep], total[keep]
        if params.split == "barcode" and not obs.index.is_unique:
            raise ValueError("split='barcode' needs unique cell names (obs_names)")
        scale = 1e4 / total  # counts per 10,000
        is_ctrl = (obs[pert_col].astype(str) == str(control)).to_numpy()
        if not is_ctrl.any():
            raise ValueError(f"no cells with {pert_col} == {control!r}")
        names = np.asarray(adata.var_names)
        n_genes = params.n_hvg
        if genes is not None:
            where = {g: i for i, g in enumerate(names)}
            lost = [g for g in genes if g not in where]
            if lost:
                raise ValueError(f"{len(lost)} requested genes are not in the data, e.g. {lost[:3]}")
            top = np.sort(np.array([where[g] for g in genes]))
        elif params.gene_selection == "hvg":  # Seurat dispersion among genes detected in enough control cells
            L = _scaled_rows(X, scale, rows=is_ctrl)
            L.eliminate_zeros()
            sumsq = np.asarray(L.multiply(L).sum(0)).ravel()
            top = M.select_hvg(L.shape[0], np.asarray(L.sum(0)).ravel(), sumsq, np.bincount(L.indices, minlength=L.shape[1]),
                               min(n_genes, X.shape[1]), params.hvg_min_detected_fraction)
            del L
        else:  # highest variance of log1p among control cells
            L = _scaled_rows(X, scale, rows=is_ctrl)
            L.data = np.log1p(L.data)
            mean = np.asarray(L.mean(0)).ravel()
            var = np.asarray(L.multiply(L).mean(0)).ravel() - mean**2
            top = np.sort(np.argsort(-var)[: min(n_genes, X.shape[1])])
            del L
        self.genes = names[top]
        ctx, unit, pert = (obs[c].astype(str).to_numpy() for c in (context_col, rep_col, pert_col))
        batch = obs[batch_col].astype(str).to_numpy() if batch_col else np.full(len(obs), "")
        pert_key = np.where(is_ctrl, np.char.add(str(control) + self.SEP, batch), pert)
        # groups numbered in order of first appearance, as factorizing the (context, unit, perturbation) tuples would number them
        code = np.zeros(len(obs), np.int64)
        for col in (ctx, unit, pert_key):
            f, u = pd.factorize(col)
            code = code * max(len(u), 1) + f
        self.gid, _ = pd.factorize(code)
        first = np.unique(self.gid, return_index=True)[1]
        self.keys = list(zip(ctx[first], unit[first], pert_key[first]))
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.batch = {}
        if batch_col:  # every treated group must sit in one batch
            df = pd.DataFrame({"g": self.gid[~is_ctrl], "b": batch[~is_ctrl]})
            nb = df.groupby("g").b.nunique()
            if (nb > 1).any():
                raise ValueError("a treated group spans several batches; make the perturbation label batch-specific")
            first = df.groupby("g").b.first()
            self.batch = {self.keys[g]: b for g, b in first.items()}
        if panel_only:
            return
        self.lin = _scaled_rows(X, scale, cols=top)
        del X
        self.log_data = np.log1p(self.lin.data)  # log1p of each stored entry of lin (same indices)
        self.count = np.bincount(self.gid, minlength=len(self.keys))
        self.start = np.concatenate([[0], np.cumsum(self.count)[:-1]])
        self.control = str(control)
        self._is_ctrl = is_ctrl
        self._barcodes = obs.index.to_numpy()
        self._by_bc = self._by_c = None
        self._set_orders(params)

    def _set_orders(self, params: AuditParams):
        """The three seeded orders of the cells within their groups (depend only on ``params.seed`` and ``params.split``)."""
        n = len(self.gid)
        rng = np.random.default_rng(params.seed)
        if params.split == "barcode":
            if self._by_bc is None:  # sort by barcode once; the sort does not depend on the seed
                ci = np.flatnonzero(self._is_ctrl)
                self._by_bc = np.argsort(self._barcodes.astype(str), kind="stable")
                self._by_c = (ci, np.argsort(self._barcodes[ci].astype(str), kind="stable"))
            by_bc = self._by_bc
            key_main, key_rep = np.empty(n, int), np.empty(n, int)
            key_main[by_bc] = rng.permutation(n)
            key_rep[by_bc] = rng.permutation(n)
            rng2 = np.random.default_rng(params.seed)  # control halves: keys over the control cells only
            ci, by_c = self._by_c
            key_half = np.zeros(n, int)
            tmp = np.empty(len(ci), int)
            tmp[by_c] = rng2.permutation(len(ci))
            key_half[ci] = tmp
        else:
            key_main, key_rep = rng.random(n), rng.random(n)
            key_half = key_main
        self.order = np.lexsort((key_main, self.gid))
        self.order_rep = np.lexsort((key_rep, self.gid))
        self.order_half = np.lexsort((key_half, self.gid))

    def reseed(self, params: AuditParams) -> _Cells:
        """The same cells, genes and normalized values in the random orders of ``params`` (a shallow copy; matrices are shared)."""
        c = copy.copy(self)
        c._set_orders(params)
        return c

    def is_control(self, key):
        return key[2].startswith(self.control + self.SEP)

    def one_vs_rest(self, g, offset, k, which="main"):
        """Each group's part against the other groups' same part pooled (:func:`metrics.deg_one_vs_rest`); (t, padj) per group."""
        _, lg, lg2, n = self.sums(g, offset, k, which, need=("log", "log2"))
        return M.deg_one_vs_rest(n, lg, lg2)

    def sums(self, g, offset, k, which="main", need=("lin", "log", "log2")):
        """Sums of lin, log, log2 and cell counts over cells ``offset`` to ``offset + k`` of the random order of each group g.

        A sum not named in ``need`` is returned as None. Each group's cells are added in increasing cell index, entry by entry,
        which is the order of the sparse product of a 0/1 indicator matrix with the normalized matrix, so the sums are the same
        numbers; only the stored entries of the chosen cells are read, in passes of at most :attr:`CHUNK_NNZ` entries that never
        split a group.
        """
        g, offset, k = (np.asarray(x, int) for x in (g, offset, k))
        offset = np.broadcast_to(offset, g.shape)
        k = np.broadcast_to(k, g.shape)
        order = {"main": self.order, "rep": self.order_rep, "half": self.order_half}[which]
        total = int(k.sum())
        rows = np.repeat(np.arange(len(g)), k)
        pos = np.arange(total) - np.repeat(np.cumsum(k) - k, k) + np.repeat(self.start[g] + offset, k)
        cells = order[pos]
        cells = cells[np.lexsort((cells, rows))]  # rows stay grouped; cells ascend within each group
        ng = self.lin.shape[1]
        out = {q: np.zeros((len(g), ng)) for q in need}
        ip, ind = self.lin.indptr, self.lin.indices
        st = ip[cells].astype(np.int64)
        ln = ip[cells + 1].astype(np.int64) - st
        cell_end = np.cumsum(k)
        nnz_cum = np.concatenate([[0], np.cumsum(ln)])
        group_end = nnz_cum[cell_end]  # stored entries up to the end of each group
        i0 = 0
        while i0 < len(g):
            c0 = int(cell_end[i0] - k[i0])
            i1 = max(i0 + 1, int(np.searchsorted(group_end, nnz_cum[c0] + self.CHUNK_NNZ, side="right")))
            c1 = int(cell_end[i1 - 1])
            s, n_ = st[c0:c1], ln[c0:c1]
            idx = np.arange(int(n_.sum()), dtype=np.int64) + np.repeat(s - (np.cumsum(n_) - n_), n_)
            key = np.repeat((rows[c0:c1] - i0).astype(np.int64) * ng, n_) + ind[idx]
            size = (i1 - i0) * ng
            if "lin" in out:
                out["lin"][i0:i1] = np.bincount(key, weights=self.lin.data[idx], minlength=size).reshape(-1, ng)
            if "log" in out or "log2" in out:
                lv = self.log_data[idx]
                if "log" in out:
                    out["log"][i0:i1] = np.bincount(key, weights=lv, minlength=size).reshape(-1, ng)
                if "log2" in out:
                    out["log2"][i0:i1] = np.bincount(key, weights=lv * lv, minlength=size).reshape(-1, ng)
            i0 = i1
        return out.get("lin"), out.get("log"), out.get("log2"), k.astype(float)


def _weights(w: np.ndarray) -> np.ndarray:
    """DEG weights of the truth half; a record without any weight (no spread in |t|) falls back to uniform."""
    bad = w.sum(1) <= 0
    w = w.copy()
    w[bad] = 1.0 / w.shape[1]
    return w


def select_genes(adata, context_col: str, pert_col: str, control_label: str, rep_col: str,
                 params: AuditParams | None = None, batch_col: str | None = None) -> list[str]:
    """The gene panel an audit of this data would use, so repeated audits (designs, grids) can share one fixed panel."""
    params = AuditParams() if params is None else params
    return [str(g) for g in _Cells(adata, context_col, pert_col, control_label, rep_col, params, batch_col=batch_col, panel_only=True).genes]


def audit_from_adata(adata, context_col: str, pert_col: str, control_label: str, rep_col: str, *,
                     params: AuditParams | None = None, batch_col: str | None = None, genes=None, keep: bool = False,
                     part_cap: int | None = None, control_cap: int | None = None) -> dict[str, pd.DataFrame]:
    """Audit a raw-count AnnData: every ordered pair of replicate units (levels of ``rep_col``) is scored in turn.

    Truth is the first ``n // 2`` cells (random order) of the scored unit's group, the half-cell control the next
    ``min(n - n // 2, n_rep)`` cells and the replicate control the first ``min(n - n // 2, n_rep)`` cells of the replicate unit's
    group. The negative control is the mean log fold change of the perturbation in the other contexts. P values and weights come
    from one condition against the other treated conditions of the context and unit. With ``batch_col`` each treated group is
    matched to the control cells of its own batch.

    ``part_cap`` limits every scored part (truth half, half-cell control, replicate control) to that many cells and
    ``control_cap`` limits the control cells that define the reference; both are used by :mod:`purbt_audit.design`. ``keep`` adds
    the arrays under ``_arrays`` and the per-record scores under ``_record_scores``.
    """
    params = AuditParams() if params is None else params
    c = _Cells(adata, context_col, pert_col, control_label, rep_col, params, batch_col=batch_col, genes=genes)
    return _audit_cells(c, params, keep=keep, part_cap=part_cap, control_cap=control_cap)


def _audit_cells(c: _Cells, params: AuditParams, *, keep: bool = False, part_cap: int | None = None,
                 control_cap: int | None = None) -> dict[str, pd.DataFrame]:
    """:func:`audit_from_adata` on cells already grouped and normalized (``c`` in the orders of ``params.seed``)."""
    loo = params.negative_control == "other-perturbations"  # one context: negative control = mean of the other perturbations of the unit
    ctxs = sorted({k[0] for k in c.keys})
    units = sorted({k[1] for k in c.keys})
    if len(units) < 2:
        raise ValueError("need at least two replicate units (levels of the replicate column)")
    if len(ctxs) < 2 and not loo:
        raise ValueError("need at least two contexts: the negative control is the mean response in the other contexts "
                         "(use negative_control='other-perturbations' for one context)")
    cap = (lambda k: k) if part_cap is None else (lambda k: np.minimum(k, part_cap))
    all_g = lambda ids: np.asarray(ids, int)
    cpref = c.control + c.SEP
    ctrl_keys = [k for k in c.keys if c.is_control(k)]
    treated_keys = [k for k in c.keys if not c.is_control(k)]
    cg_all = all_g([c.index[k] for k in ctrl_keys])
    n_ctl = c.count[cg_all] if control_cap is None else np.minimum(c.count[cg_all], control_cap)
    which_ctl = "main" if control_cap is None else "half"
    lin_all, log_all, _, n_all = c.sums(cg_all, 0, n_ctl, which_ctl, need=("lin", "log"))
    pos = lin_all / n_all[:, None]
    eps = 0.5 * float(np.median(pos[pos > 0])) if params.pseudocount is None else float(params.pseudocount)
    use_c = [i for i, k in enumerate(ctrl_keys) if c.count[c.index[k]] >= params.min_cells]
    cg = cg_all[use_c]
    nc = n_ctl[use_c]
    h = nc // 2
    lin_a, _, _, n_a = c.sums(cg, 0, h, "half", need=("lin",))
    lin_b, _, _, n_b = c.sums(cg, h, nc - h, "half", need=("lin",))
    ctrl = {}
    for j, i in enumerate(use_c):
        x, u, p = ctrl_keys[i]
        ctrl[(x, u, p[len(cpref):])] = dict(lin=lin_all[i] / n_all[i], log=log_all[i], n=n_all[i],
                                           D=np.log2(lin_all[i] / n_all[i] + eps),
                                           H=(np.log2(lin_a[j] / n_a[j] + eps) - np.log2(lin_b[j] / n_b[j] + eps)) / 2)
    cid = lambda x, u, p: (x, u, c.batch.get((x, u, p), ""))
    tk = [(x, u, p) for (x, u, p) in treated_keys if cid(x, u, p) in ctrl and c.count[c.index[(x, u, p)]] >= params.min_cells]
    tg = all_g([c.index[k] for k in tk])
    lin_t, _, _, n_t = c.sums(tg, 0, c.count[tg], need=("lin",))
    T = {k: np.log2(lin_t[i] / n_t[i] + eps) for i, k in enumerate(tk)}
    lfc_all = {k: T[k] - ctrl[cid(*k)]["D"] for k in tk}
    byp: dict = {}
    for (x, u, p) in tk:
        byp.setdefault((u, p), []).append(x)

    lsum: dict = {}
    for (x, u, p) in tk:
        a_, n_ = lsum.get((x, u), (0.0, 0))
        lsum[(x, u)] = (a_ + lfc_all[(x, u, p)], n_ + 1)

    def other_mean(table, x, u, p):
        if loo:  # leave-one-out mean over the other perturbations of the same context and unit
            a_, n_ = lsum[(x, u)]
            return (a_ - table[(x, u, p)]) / (n_ - 1) if n_ > 2 else None
        v = [table[(y, u, p)] for y in byp.get((u, p), []) if y != x]
        return np.mean(v, 0) if v else None

    def other_ctrl(field, x, u, p):
        v = [ctrl[cid(y, u, p)][field] for y in byp.get((u, p), []) if y != x]
        return np.mean(v, 0) if v else None

    def records_of(s, r):
        out = []
        for (x, u, p) in tk:
            if u != s or (x, r, p) not in T:
                continue
            if loo:
                if lsum[(x, s)][1] > 2 and lsum[(x, r)][1] > 2:
                    out.append((x, p))
                continue
            if len(byp.get((s, p), [])) < 2 or len(byp.get((r, p), [])) < 2:
                continue
            out.append((x, p))
        keep_ = {}
        for x, p in out:
            keep_.setdefault(x, []).append(p)
        return [(x, p) for x, ps in keep_.items() if len(ps) >= 2 for p in ps]

    def count_of(x, u, p):
        i = c.index.get((x, u, p))
        return 0 if i is None else int(c.count[i])

    # treated groups of each (context, unit), in the order of the keys; the DEG pool of one condition against the rest
    pools: dict = {}
    for k in treated_keys:
        pools.setdefault(k[:2], []).append(k)
    # truth half A (first n // 2 cells, capped) of every treated group: it does not depend on the replicate unit, so it is summed once
    ga = all_g([c.index[k] for k in treated_keys])
    a_lin, a_log, a_log2, a_n = c.sums(ga, 0, cap(c.count[ga] // 2))
    row_a = {g: i for i, g in enumerate(ga)}
    w_cache: dict = {}

    def truth_weights(cx, u):
        """DEG weights from the truth halves of the pool (cx, u), one condition against the rest; computed once per pool."""
        if (cx, u) not in w_cache:
            i = [row_a[c.index[k]] for k in pools[(cx, u)]]
            t_a, _ = M.deg_one_vs_rest(a_n[i], a_log[i], a_log2[i])
            w_cache[(cx, u)] = M.deg_weights(t_a)
        return w_cache[(cx, u)]

    # the record arrays are allocated once at their final size and filled pair by pair (no copy when they are joined)
    pair_recs = {(s, r): records_of(s, r) for s in units for r in units if s != r}
    n_rec = sum(len(v) for v in pair_recs.values())
    arrays = {k: np.empty((n_rec, len(c.genes))) for k in ("truth", "neg", "mu_score", "half", "rep", "padj_half", "padj_rep", "weights")}
    at = 0
    rows = []
    corr_scale = []
    for s in units:
        for r in units:
            if s == r:
                continue
            recs = pair_recs[(s, r)]
            if not recs:
                continue
            gs = all_g([c.index[(x, s, p)] for x, p in recs])
            gr = all_g([c.index[(x, r, p)] for x, p in recs])
            ia = all_g([row_a[g] for g in gs])
            lA, gA, nA = a_lin[ia], a_log[ia], a_n[ia]
            # half B of the scored unit and the replicate part, for every treated group of the record contexts in one pass each;
            # a record's own group gets the same cells as its own parts (half B and the replicate part have the same size)
            cxs = sorted({x for x, _ in recs})
            keys_s = [k for cx in cxs for k in pools.get((cx, s), [])]
            keys_r = [k for cx in cxs for k in pools.get((cx, r), [])]
            pool_s, pool_r = all_g([c.index[k] for k in keys_s]), all_g([c.index[k] for k in keys_r])
            n_ps, n_pr = c.count[pool_s], c.count[pool_r]
            other_r = np.array([count_of(k[0], r, k[2]) for k in keys_s], int)
            other_s = np.array([count_of(k[0], s, k[2]) for k in keys_r], int)
            h_ps = n_ps // 2
            b_lin, b_log, b_log2, b_n = c.sums(pool_s, h_ps, cap(np.minimum(n_ps - h_ps, other_r)))
            r_lin, r_log, r_log2, r_n = c.sums(pool_r, 0, cap(np.minimum(other_s - other_s // 2, n_pr)), "rep")
            row_s = {g: i for i, g in enumerate(pool_s)}
            row_r = {g: i for i, g in enumerate(pool_r)}
            ib, ir = all_g([row_s[g] for g in gs]), all_g([row_r[g] for g in gr])
            lB, nB, lR, nR = b_lin[ib], b_n[ib], r_lin[ir], r_n[ir]
            cs = [ctrl[cid(x, s, p)] for x, p in recs]
            cr = [ctrl[cid(x, r, p)] for x, p in recs]
            ds = np.stack([q["D"] for q in cs])
            dr = np.stack([q["D"] for q in cr])
            y = np.log2(lA / nA[:, None] + eps) - ds
            half = np.log2(lB / nB[:, None] + eps) - ds
            rep = np.log2(lR / nR[:, None] + eps) - dr
            mu_s = np.stack([other_mean(lfc_all, x, s, p) for x, p in recs])
            mu_r = np.stack([other_mean(lfc_all, x, r, p) for x, p in recs])
            # DEG per context: all treated groups of the context and unit are the pool (one condition against the rest)
            pad_h, pad_r, wts = np.ones_like(y), np.ones_like(y), np.zeros_like(y)
            o_s = o_r = 0
            for cx in cxs:
                k_s, k_r = len(pools.get((cx, s), [])), len(pools.get((cx, r), []))
                js, jr = slice(o_s, o_s + k_s), slice(o_r, o_r + k_r)
                _, p_b = M.deg_one_vs_rest(b_n[js], b_log[js], b_log2[js])
                _, p_r = M.deg_one_vs_rest(r_n[jr], r_log[jr], r_log2[jr])
                w_c = truth_weights(cx, s)
                for i in (i for i, (x, _) in enumerate(recs) if x == cx):
                    pad_h[i], wts[i] = p_b[ib[i] - o_s], w_c[ib[i] - o_s]
                    pad_r[i] = p_r[ir[i] - o_r]
                o_s, o_r = o_s + k_s, o_r + k_r
            for k, v in (("truth", y), ("neg", mu_r), ("mu_score", mu_s), ("half", half), ("rep", rep), ("padj_half", pad_h),
                         ("padj_rep", pad_r), ("weights", wts)):
                arrays[k][at: at + len(recs)] = v
            at += len(recs)
            for i, (x, p) in enumerate(recs):
                rows.append((x, p, f"{s}>{r}", int(nB[i]), int(nR[i]), int(cs[i]["n"])))
            # summary-scale check on the truth half: log of the mean against the mean of the logs
            mlog = gA / nA[:, None] - np.stack([q["log"] for q in cs]) / np.array([q["n"] for q in cs])[:, None]
            corr_scale.append(M.rowcorr(y, mlog / np.log(2)))
    if not rows:
        raise ValueError("no record has enough cells in two units and a negative control; lower min_cells or check the columns")
    records = pd.DataFrame(rows, columns=["context", "compound", "direction", "n_cells", "n_cells_rep", "n_dmso"])
    tables = audit(arrays["truth"], arrays["neg"], records, mu_score=arrays["mu_score"], half=arrays["half"], rep=arrays["rep"],
                   padj_half=arrays["padj_half"], padj_rep=arrays["padj_rep"], weights=_weights(arrays["weights"]),
                   params=params, keep_records=keep)
    # decomposition over unordered pairs: shifts per context of the truth residual on each unit, control term, half term
    acc: dict = {}
    for i, s in enumerate(units if not loo else []):
        for r in units[i + 1:]:
            recs = records_of(s, r)
            if not recs:
                continue
            gs = all_g([c.index[(x, s, p)] for x, p in recs])
            gr = all_g([c.index[(x, r, p)] for x, p in recs])
            res, dterm, hterm = [], [], []
            for u, g in ((s, gs), (r, gr)):
                i_ = all_g([row_a[q] for q in g])  # truth half A, summed once above
                lA, nA = a_lin[i_], a_n[i_]
                own = np.stack([ctrl[cid(x, u, p)]["D"] for x, p in recs])
                a = np.log2(lA / nA[:, None] + eps)
                oT = np.stack([other_mean(T, x, u, p) for x, p in recs])
                oD = np.stack([other_ctrl("D", x, u, p) for x, p in recs])
                oH = np.stack([other_ctrl("H", x, u, p) for x, p in recs])
                res.append((a - own) - (oT - oD))
                dterm.append(own - oD)
                hterm.append(np.stack([ctrl[cid(x, u, p)]["H"] for x, p in recs]) - oH)
            context = np.array([x for x, _ in recs])
            d = decompose_shift(res[0], res[1], dterm[0], dterm[1], context, hterm[0], hterm[1])
            for _, row in d.iterrows():
                a = acc.setdefault(row["context"], np.zeros(6))
                a += np.array([row["E"], row["R"], row["N"], row["T"], row["N_samp"], row["N_excess"]])
    if acc:
        dec = pd.DataFrame([(k, *v) for k, v in acc.items()], columns=["context", "E", "R", "N", "T", "N_samp", "N_excess"])
        for k in ("R", "N", "T", "N_samp", "N_excess"):
            dec[f"{k}_share"] = dec[k] / dec["E"]
        tables["decomposition"] = dec
    sc = np.concatenate(corr_scale)
    tables["scale_check"] = pd.DataFrame({"item": ["median_record_pearson_log_of_mean_vs_mean_of_log", "records"],
                                          "value": [float(np.nanmedian(sc)), float(np.isfinite(sc).sum())]})
    tables["audit_card"] = audit_card(tables, params)
    if loo:
        card = tables["audit_card"]
        m = card.flag == "context_shift_contamination"
        card.loc[m, ["value", "status", "note"]] = [np.nan, "not applicable", "one context: the shift decomposition and offset share are undefined (negative control = other perturbations)"]
        tables["shift"] = tables["shift"][~tables["shift"].item.str.startswith("offset_share")].reset_index(drop=True)
    if keep:
        tables["_arrays"] = dict(arrays, records=records, eps=eps, genes=c.genes)
    return tables


def audit_card(tables: dict[str, pd.DataFrame], params: AuditParams | None = None) -> pd.DataFrame:
    """The four-flag card: positive-control inflation, low-power interpolation collapse, context-shift contamination, scale sensitivity.

    Columns: ``flag``, ``value``, ``rule``, ``status``, ``note``. Thresholds are fixed conventions set in :class:`AuditParams`.
    """
    params = AuditParams() if params is None else params
    rows = []
    d = tables["drf"].set_index(["metric", "control", "quantity"])
    read = {}
    for kind, ctl in (("interpolated", "half_minus_rep_interp"), ("plain", "half_minus_rep")):
        for m in ("wmse", "nir"):
            key = (m, ctl, "drf_gap")
            read[(kind, m)] = d.loc[key, "reading"].endswith(": inflation") if key in d.index else None
    if read[("interpolated", "wmse")] is None:
        flag, note = "not computed", "no interpolated control (missing p values)"
    elif read[("interpolated", "wmse")] and read[("interpolated", "nir")]:
        flag, note = "yes", "interpolated half-minus-replicate gap is inflation for WMSE and NIR"
    elif read[("plain", "wmse")] and read[("plain", "nir")]:
        flag, note = "plain only", "plain gaps are inflation for WMSE and NIR, interpolated are not"
    else:
        flag, note = "no", "gaps are not inflation for both WMSE and NIR"
    g = lambda k: float(d.loc[("wmse", k, "drf_gap"), "mean"]) if ("wmse", k, "drf_gap") in d.index else np.nan
    rows.append(("positive_control_inflation", g("half_minus_rep_interp"),
                 f"half-minus-replicate gap above {params.inflation_threshold} for WMSE and NIR", flag, note))
    cells = tables["cells"].set_index("item")
    z = cells.loc["half_records_zero_significant_genes", "q25_or_value"] if "half_records_zero_significant_genes" in cells.index else np.nan
    thr = params.zero_significant_threshold
    rows.append(("low_power_interpolation_collapse", float(z),
                 f">= {thr} of records with zero genes at padj < {params.deg_alpha} in the half-cell control",
                 "yes" if z >= thr else "no", "interpolated control falls back to the negative control for such records"))
    sh = tables["shift"].set_index(["item", "scope"]).value
    off = float(sh[("offset_share_of_truth_residual", "all")])
    noise = np.nan
    if "decomposition" in tables:
        dec = tables["decomposition"]
        noise = float(dec.N.sum() / dec.E.sum())
    thr = params.offset_threshold
    note = f"mostly control noise (N/E above {params.noise_share_threshold})" if noise > params.noise_share_threshold else "N/E = %.2f" % noise
    rows.append(("context_shift_contamination", off, f"offset share of the truth residual >= {thr}", "yes" if off >= thr else "no", note))
    sc = tables["scale_check"].set_index("item").value["median_record_pearson_log_of_mean_vs_mean_of_log"] if "scale_check" in tables else np.nan
    thr = params.scale_correlation_threshold
    rows.append(("summary_scale_sensitivity", float(sc), f"median per-record Pearson, log of mean vs mean of log, < {thr}",
                 "yes" if sc < thr else "no", "the yardstick's LFC depends on the summary scale"))
    return pd.DataFrame(rows, columns=["flag", "value", "rule", "status", "note"])


def load_bundle(path) -> dict[str, np.ndarray]:
    """Load an ``.npz`` bundle of audit arrays (truth, neg and optional controls) without pickles."""
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def audit_bundle(bundle: dict[str, np.ndarray], records: pd.DataFrame, params: AuditParams | None = None) -> dict[str, pd.DataFrame]:
    """Audit arrays already in memory (the content of :func:`load_bundle`), with the shift decomposition if its arrays are present."""
    for need in ("truth", "neg"):
        if need not in bundle:
            raise ValueError(f"bundle lacks {need}")
    for col in ("context", "compound"):
        if col not in records:
            raise ValueError(f"records lack {col}")
    if len(records) != len(bundle["truth"]):
        raise ValueError("records and truth differ in length")
    tables = audit(bundle["truth"], bundle["neg"], records, mu_score=bundle.get("mu_score"), half=bundle.get("half"),
                   rep=bundle.get("rep"), weights=bundle.get("weights"), padj_half=bundle.get("padj_half"),
                   padj_rep=bundle.get("padj_rep"), params=params)
    if all(k in bundle for k in ("resid_a", "resid_b", "dmso_a", "dmso_b")):
        tables["decomposition"] = decompose_shift(bundle["resid_a"], bundle["resid_b"], bundle["dmso_a"], bundle["dmso_b"],
                                                  records["context"].to_numpy())
    return tables


def write_tables(tables: dict[str, pd.DataFrame], out) -> Path:
    """Write every table as a TSV, plus ``audit_card.json`` and ``audit.json``, into the directory ``out``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    public = {k: v for k, v in tables.items() if not k.startswith("_")}
    for name, t in public.items():
        t.to_csv(out / f"{name}.tsv", sep="\t", index=False, float_format="%.5g")
    if "audit_card" in public:
        (out / "audit_card.json").write_text(json.dumps(json.loads(public["audit_card"].to_json(orient="records")), indent=1))
    (out / "audit.json").write_text(json.dumps({k: json.loads(v.to_json(orient="records")) for k, v in public.items()}, indent=1))
    return out
