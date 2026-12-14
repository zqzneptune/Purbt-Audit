"""Context-Shift Decomposition (CSD) of per-context (per-line) shifts.

A context shift is the mean residual of a context's records. Across two scored units (plates, donors, replicates) its energy
splits exactly as ``E = R + N + T``: ``R`` reproduces across units, ``N`` moves with the control term, ``T`` is the rest.

The two canonical readouts of the CSD are the **control-noise share** ``N/E`` (how much of the shift is noise of the controls
it is measured against) and the **reproducible shift bound** ``R/E`` (the share that reproduces across units, which bounds
the part of the shift that a prediction from the context alone can recover). With control half-splits, ``N`` is further split into ``N_samp`` (finite-cell sampling noise of the
controls, a lower bound on ``N``; read as ``N_samp/E``) and ``N_excess = N - N_samp`` (control drift beyond sampling; read as
``N_excess/E``). In the tables these shares are the columns ``N_share``, ``R_share``, ``N_samp_share`` and ``N_excess_share``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from purbt_audit.metrics import line_mean


def context_index(context: np.ndarray) -> list[np.ndarray]:
    """Row indices of each distinct value of ``context``, in order of first appearance."""
    return [np.flatnonzero(context == c) for c in pd.unique(context)]


def offset_share(truth_resid: np.ndarray, context: np.ndarray, group: np.ndarray | None = None) -> dict:
    """Share of the squared truth residual that is each context's mean residual, overall and per context.

    ``group``: optional finer key (context and direction) over which the mean residual is taken; per-context values pool its groups.
    """
    by = context_index(context if group is None else group)
    shift = line_mean(truth_resid, by)
    num, den = (shift**2).sum(1), (truth_resid**2).sum(1)
    n_c, d_c = {}, {}
    for i in by:
        k = str(context[i[0]])
        n_c[k], d_c[k] = n_c.get(k, 0.0) + float(num[i].sum()), d_c.get(k, 0.0) + float(den[i].sum())
    return {"overall": float(num.sum() / den.sum()), "per_context": {k: n_c[k] / d_c[k] for k in n_c}}


def shift_energy(s_a: np.ndarray, s_b: np.ndarray, d_a: np.ndarray, d_b: np.ndarray) -> dict[str, np.ndarray]:
    """Per-context parts of the shift energy across two scored units.

    ``s_*``: (contexts, genes) shift on each unit; ``d_*``: the control term of that shift (``s = treated term - d``).
    Returns per-context arrays ``E`` (mean energy of the two units), ``R`` (cross-unit product), ``N`` (unit-specific part
    that moves with the control term) and ``T`` (the rest of the unit-specific part); ``R + N + T = E`` exactly.
    """
    delta = s_a - s_b
    e = ((s_a**2).sum(1) + (s_b**2).sum(1)) / 2
    r = (s_a * s_b).sum(1)
    n = (delta * -(d_a - d_b)).sum(1) / 2
    t = (delta**2).sum(1) / 2 - n
    return {"E": e, "R": r, "N": n, "T": t}


def shift_energy_jackknife(t_a, t_b, d_a, d_b, context, unit, h_a=None, h_b=None, context_names=None,
                           unit_names=None) -> dict[str, np.ndarray]:
    """Shift energies per context with the point value (row 0) and one row per left-out unit (rows 1 and up).

    ``t_*``: (records, genes) truth residual on two scored units; ``d_*``: its control term; ``h_*``: optional half-split noise
    term. ``context``, ``unit``: label per record (a unit is the jackknife group, for example a compound or a gene).
    Returns arrays (1 + n_units, n_contexts) for E, R, N, T, N_sampling (if ``h_*`` given) and the offset numerators and
    denominators. ``context_names`` and ``unit_names`` fix the label order so results of several calls line up row by row.
    """
    ctx_names = np.unique(context) if context_names is None else np.asarray(context_names)
    unit_names = np.unique(unit) if unit_names is None else np.asarray(unit_names)
    ci = pd.Series(np.arange(len(ctx_names)), index=ctx_names).loc[context].to_numpy()
    ui = pd.Series(np.arange(len(unit_names)), index=unit_names).loc[unit].to_numpy()
    w = np.ones((1 + len(unit_names), len(context)))
    for j in range(len(unit_names)):
        w[1 + j, ui == j] = 0
    cols = [t_a, t_b, d_a, d_b] + ([h_a, h_b] if h_a is not None else [])
    big = np.concatenate(cols, axis=1)
    g = t_a.shape[1]
    out: dict[str, list] = {}
    tot = np.stack([(t_a**2).sum(1), (t_b**2).sum(1)], 1)
    names = ["E", "R", "N", "T", "offset_num_a", "offset_num_b", "offset_den_a", "offset_den_b"] + (["N_sampling"] if h_a is not None else [])
    for c in range(len(ctx_names)):
        i = np.flatnonzero(ci == c)
        if not len(i):
            for k in names:
                out.setdefault(k, []).append(np.zeros(w.shape[0]))
            continue
        ww = w[:, i]
        s = (ww @ big[i]) / np.maximum(ww.sum(1, keepdims=True), 1e-12)
        p = shift_energy(*(s[:, k * g:(k + 1) * g] for k in range(4)))
        if h_a is not None:
            p["N_sampling"] = ((s[:, 4 * g:5 * g] ** 2).sum(1) + (s[:, 5 * g:6 * g] ** 2).sum(1)) / 2
        p["offset_num_a"] = (s[:, :g] ** 2).sum(1) * ww.sum(1)
        p["offset_num_b"] = (s[:, g:2 * g] ** 2).sum(1) * ww.sum(1)
        p["offset_den_a"], p["offset_den_b"] = ww @ tot[i, 0], ww @ tot[i, 1]
        for k, v in p.items():
            out.setdefault(k, []).append(v)
    res = {k: np.stack(v, 1) for k, v in out.items()}
    res["contexts"] = ctx_names
    return res


def decompose_shift(resid_a: np.ndarray, resid_b: np.ndarray, dmso_a: np.ndarray, dmso_b: np.ndarray, context: np.ndarray,
                    half_a: np.ndarray | None = None, half_b: np.ndarray | None = None) -> pd.DataFrame:
    """Context-Shift Decomposition: split each context's shift energy over two scored units into R, N and T (and a pooled row).

    The pooled row's ``N_share`` is the control-noise share ``N/E`` and its ``R_share`` the reproducible shift bound ``R/E``.

    ``resid_*``: (records, genes) truth residual on each unit; ``dmso_*``: the control term of that residual (residual = treated
    term minus control term), both over the same records. ``half_*``: optional control half-split terms; with them ``N_samp``
    (control cell sampling, a lower bound on N) and ``N_excess = N - N_samp`` are added. ``R + N + T = E`` in every row.
    """
    by = context_index(context)
    first = [i[0] for i in by]
    s = [line_mean(x, by)[first] for x in (resid_a, resid_b, dmso_a, dmso_b)]
    parts = shift_energy(*s)
    df = pd.DataFrame({"context": [str(context[i[0]]) for i in by], **parts})
    if half_a is not None and half_b is not None:
        ha, hb = (line_mean(x, by)[first] for x in (half_a, half_b))
        df["N_samp"] = ((ha**2).sum(1) + (hb**2).sum(1)) / 2
        df["N_excess"] = df["N"] - df["N_samp"]
    cols = [c for c in df.columns if c != "context"]
    pooled = df[cols].sum()
    df.loc[len(df)] = ["pooled", *pooled]
    for k in [c for c in cols if c != "E"]:
        df[f"{k}_share"] = df[k] / df["E"]
    return df
