"""Experimental design and sampling sensitivity of the audit.

Three questions are answered with the same audit run on capped subsets of the cells:

* :func:`downsample_curve`: how do the audit quantities change when each scored part has only ``m`` cells?
* :func:`grid_2d_audit` and :func:`grid_thresholds`: how do they change over a grid of part sizes ``m`` and control sizes
  ``n_ctrl``, and which cells of the grid meet the design rules?
* :func:`effect_size_strata`: do they depend on the size of the perturbation effect? By default the effect size is out of
  context: the norm of the perturbation's mean response in the other contexts, which uses neither the scored nor the replicate
  cells of the record and so is not circular with the gaps it stratifies (``effect_source="replicate"`` gives the replicate-side
  norm of 0.1.x for comparison).

Everything runs on an ``AnnData`` of raw counts through :func:`purbt_audit.audit.audit_from_adata`. A gene panel is fixed once so
that all runs of a design score the same genes, and the cells are normalized once on that panel; each run draws its own seeded
cell orders, the same as a fresh :func:`purbt_audit.audit.audit_from_adata` with that seed. All draws are seeded by
:class:`purbt_audit.params.DesignGridParams`.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from purbt_audit import inference as inf
from purbt_audit.audit import _audit_cells, _Cells, audit_from_adata, bootstrap_mean
from purbt_audit.params import AuditParams, DesignGridParams
from purbt_audit.shift import offset_share

GAPS = {"gap_interp_wmse": ("wmse", "half_minus_rep_interp"), "gap_interp_nir": ("nir", "half_minus_rep_interp"),
        "gap_plain_wmse": ("wmse", "half_minus_rep"), "gap_plain_nir": ("nir", "half_minus_rep")}


def _summarize(tables: dict[str, pd.DataFrame]) -> dict[str, float]:
    """The scalar quantities of one audit run that the designs track."""
    d = tables["drf"].set_index(["metric", "control", "quantity"])
    out: dict[str, float] = {}
    for name, (metric, control) in GAPS.items():
        key = (metric, control, "drf_gap")
        for suffix, col in (("mean", "mean"), ("lo95", "lo95"), ("hi95", "hi95")):
            out[f"{name}_{suffix}"] = float(d.loc[key, col]) if key in d.index else np.nan
    cells = tables["cells"].set_index("item").q25_or_value
    out["zero_sig_half_mean"] = float(cells.get("half_records_zero_significant_genes", np.nan))
    sh = tables["shift"].set_index(["item", "scope"]).value
    out["ls_centered_rep_interp"] = float(sh.get(("ls_centered_mean", "rep_interp"), np.nan))
    out["offset_share"] = float(sh.get(("offset_share_of_truth_residual", "all"), np.nan))
    dec = tables.get("decomposition")
    out["N_samp_over_E_pooled"] = float(dec.N_samp.sum() / dec.E.sum()) if dec is not None else np.nan
    out["contexts"] = float(((tables["shift"].item == "offset_share_of_truth_residual") & (tables["shift"].scope != "all")).sum())
    out["records"] = float(tables["cells"].set_index("item").loc["n_cells", "n"]) if "n_cells" in tables["cells"].item.values else np.nan
    return out


def _fixed_cells(adata, context_col, pert_col, control_label, rep_col, params, batch_col, genes):
    """Cells grouped and normalized once on one fixed gene panel, shared by every run of a design (each run reseeds them).

    Without ``genes`` the panel is the one :func:`purbt_audit.audit.select_genes` gives, and an error choosing it is raised. With
    ``genes`` an error building the cells is returned as text, to be reported for every run (as if each run had failed alone).
    """
    if genes is None:
        return _Cells(adata, context_col, pert_col, control_label, rep_col, params, batch_col=batch_col)
    try:
        return _Cells(adata, context_col, pert_col, control_label, rep_col, params, batch_col=batch_col, genes=genes)
    except ValueError as e:
        return str(e)


def _run(cells, params, part_cap, control_cap):
    if isinstance(cells, str):
        return cells
    try:
        return _audit_cells(cells.reseed(params), params, part_cap=part_cap, control_cap=control_cap)
    except ValueError as e:  # a cap can leave too few cells for any record
        return str(e)


def downsample_curve(adata, context_col: str, pert_col: str, control_label: str, rep_col: str, *,
                     grid: DesignGridParams | None = None, params: AuditParams | None = None, batch_col: str | None = None,
                     genes=None) -> dict[str, pd.DataFrame]:
    """Audit quantities as a function of the cells per scored part.

    For each size in ``grid.part_sizes`` and each of ``grid.n_seeds`` draws, the audit is rerun with every scored part capped at
    that many cells, on one fixed gene panel. Returns ``runs`` (one row per size and seed) and ``curve`` (per size, the mean over
    seeds of each quantity; an interval is the mean of the per-seed interval bounds and ``verdict`` reads it against the inflation
    threshold). A size at which no record survives is dropped from ``curve`` and listed in ``skipped``.
    """
    grid = DesignGridParams() if grid is None else grid
    params = AuditParams(bootstrap_draws=grid.bootstrap_draws) if params is None else replace(params, bootstrap_draws=grid.bootstrap_draws)
    cols = (context_col, pert_col, control_label, rep_col)
    cells = _fixed_cells(adata, *cols, params, batch_col, genes)
    rows, skipped = [], []
    for m in grid.part_sizes:
        for seed in grid.seeds():
            res = _run(cells, replace(params, seed=seed), m, None)
            if isinstance(res, str):
                skipped.append((m, seed, res))
                continue
            rows.append({"m": m, "seed": seed, **_summarize(res)})
    runs = pd.DataFrame(rows)
    curve = runs.drop(columns="seed").groupby("m", as_index=False).mean() if len(runs) else pd.DataFrame()
    for name in GAPS:
        if len(curve):
            curve[f"{name}_verdict"] = [inf.inflation_verdict(lo, hi, params.inflation_threshold)
                                        for lo, hi in zip(curve[f"{name}_lo95"], curve[f"{name}_hi95"])]
    return {"runs": runs, "curve": curve, "skipped": pd.DataFrame(skipped, columns=["m", "seed", "reason"])}


def grid_2d_audit(adata, context_col: str, pert_col: str, control_label: str, rep_col: str, *,
                  grid: DesignGridParams | None = None, params: AuditParams | None = None, batch_col: str | None = None,
                  genes=None) -> pd.DataFrame:
    """Audit quantities over the grid of part sizes ``m`` and control sizes ``n_ctrl``.

    One row per grid point with the means over seeds of the half-minus-replicate gaps (interpolated and plain, WMSE and NIR, with
    interval bounds), the share of records with no significant gene in the half-cell control, the sampling-noise share of the
    shift energy (``N_samp_over_E_pooled``), the replicate's centered LS and its standard deviation over seeds
    (``lsc_rep_sd_seeds``), and ``thin`` (fewer than ``grid.thin_contexts`` contexts, so intervals are unreliable). A control size of
    ``None`` is written as the largest control group. Grid points without any record are omitted.
    """
    grid = DesignGridParams() if grid is None else grid
    params = AuditParams(bootstrap_draws=grid.bootstrap_draws) if params is None else replace(params, bootstrap_draws=grid.bootstrap_draws)
    cols = (context_col, pert_col, control_label, rep_col)
    cells = _fixed_cells(adata, *cols, params, batch_col, genes)
    n_contexts = int(adata.obs[context_col].nunique())
    largest = int((adata.obs[pert_col].astype(str) == str(control_label)).groupby(
        [adata.obs[context_col].astype(str), adata.obs[rep_col].astype(str)]).sum().max())
    rows = []
    for n in grid.control_sizes:
        for m in grid.part_sizes:
            per_seed = []
            for seed in grid.seeds():
                res = _run(cells, replace(params, seed=seed), m, n)
                if not isinstance(res, str):
                    per_seed.append(_summarize(res))
            if not per_seed:
                continue
            df = pd.DataFrame(per_seed)
            row = {"m": m, "n_ctrl": largest if n is None else n, "seeds": len(df), "contexts": n_contexts,
                   "thin": n_contexts < grid.thin_contexts}
            row.update(df.drop(columns=["contexts"]).mean().to_dict())
            row["lsc_rep_sd_seeds"] = float(df.ls_centered_rep_interp.std(ddof=1)) if len(df) > 1 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def grid_thresholds(grid: pd.DataFrame, params: DesignGridParams | None = None, drop_thin: bool = True) -> pd.DataFrame:
    """Design rules read from a table made by :func:`grid_2d_audit`.

    Rules: T1 sampling-noise share below ``nsamp_over_energy_max``; T2 and T2b zero-significant share at most
    ``zero_significant_max`` and ``zero_significant_loose_max``; T3 and T4 upper bounds of the interpolated and plain WMSE and NIR gaps
    below ``gap_upper_max``; T5 seed standard deviation of the centered LS below ``centered_ls_sd_max``; ``safe_T1_T2_T3`` all three
    of T1 to T3. For each rule the table gives the smallest control size that meets it at each part size, and the smallest part size
    (largest for the gap rules, where a larger part is worse) that meets it at each control size. Thin points are dropped
    when ``drop_thin``; a grid whose points are all thin is kept and flagged.
    """
    p = DesignGridParams() if params is None else params
    g = grid.copy()
    all_thin = bool(g.thin.all()) if "thin" in g else False
    if drop_thin and "thin" in g and not all_thin:
        g = g[~g.thin]
    rules = {
        "T1_Nsamp_over_E_lt_max": g.N_samp_over_E_pooled < p.nsamp_over_energy_max,
        "T2_zero_sig_half_le_max": g.zero_sig_half_mean <= p.zero_significant_max,
        "T2b_zero_sig_half_le_loose_max": g.zero_sig_half_mean <= p.zero_significant_loose_max,
        "T3_interp_gap_hi_lt_max_wmse_and_nir": (g.gap_interp_wmse_hi95 < p.gap_upper_max) & (g.gap_interp_nir_hi95 < p.gap_upper_max),
        "T4_plain_gap_hi_lt_max_wmse_and_nir": (g.gap_plain_wmse_hi95 < p.gap_upper_max) & (g.gap_plain_nir_hi95 < p.gap_upper_max),
    }
    if "lsc_rep_sd_seeds" in g:
        rules["T5_lsc_sd_lt_max"] = g.lsc_rep_sd_seeds < p.centered_ls_sd_max
    rules["safe_T1_T2_T3"] = rules["T1_Nsamp_over_E_lt_max"] & rules["T2_zero_sig_half_le_max"] & rules["T3_interp_gap_hi_lt_max_wmse_and_nir"]
    rows = []
    for r, ok in rules.items():
        gap_rule = r.startswith(("T3", "T4"))
        t = g.assign(ok=ok.fillna(False))
        for m, x in t.groupby("m"):
            good = x[x.ok]
            rows.append((r, "min n_ctrl at m", m, good.n_ctrl.min() if len(good) else np.nan, int(x.ok.sum()), len(x)))
        for n, x in t.groupby("n_ctrl"):
            good = x[x.ok]
            value = (good.m.max() if gap_rule else good.m.min()) if len(good) else np.nan
            rows.append((r, "max m meeting rule at n_ctrl" if gap_rule else "min m at n_ctrl", n, value, int(x.ok.sum()), len(x)))
    out = pd.DataFrame(rows, columns=["rule", "reads", "at", "value", "grid_points_meeting", "grid_points"])
    out["thin_flag"] = "thin: fewer contexts than the design asks for" if all_thin else ""
    return out


def effect_quartiles(effect: np.ndarray, n_strata: int = 4) -> np.ndarray:
    """Stratum labels ``Q1`` to ``Qn`` by rank of ``effect`` (ties broken by order), with equal numbers of records per stratum."""
    r = pd.Series(np.asarray(effect, float)).rank(method="first")
    return pd.cut(r, n_strata, labels=[f"Q{i + 1}" for i in range(n_strata)]).astype(str).to_numpy()


def stratum_reading(table: pd.DataFrame, col: str = "gap_interp_wmse") -> str:
    """Whether the inflation gap orders with the effect size across the strata of :func:`effect_size_strata`."""
    t = table.set_index("stratum")
    names = list(t.index)
    m = [t.loc[q, f"{col}_mean"] for q in names]
    if all(b >= a for a, b in zip(m, m[1:])) and t.loc[names[-1], f"{col}_lo95"] > 0.05:
        return "inflation grows with effect"
    if all(b <= a for a, b in zip(m, m[1:])) and t.loc[names[0], f"{col}_lo95"] > 0.05:
        return "inflation is a weak-effect phenomenon"
    return "no ordering"


EFFECT_SOURCES = ("out-of-context", "replicate")


def effect_size_strata(adata, context_col: str, pert_col: str, control_label: str, rep_col: str, *,
                       grid: DesignGridParams | None = None, params: AuditParams | None = None, batch_col: str | None = None,
                       genes=None, effect_source: str = "out-of-context") -> dict[str, pd.DataFrame]:
    """Audit quantities within quartiles (``grid.effect_strata`` strata) of the perturbation effect size.

    ``effect_source`` chooses the effect size of a record:

    * ``"out-of-context"`` (default): the L2 norm of the perturbation's mean response in all other contexts, averaged over the
      scored and the replicate unit (``norm((neg + mu_score) / 2)``). It uses no cell of the focal context, neither the scored
      cells nor the replicate cells, so the strata are not formed from the same data the gaps are computed on. It needs several
      contexts (``negative_control="other-contexts"``); a record without a finite effect is left out of the strata.
    * ``"replicate"``: the L2 norm of the record's replicate log fold change (the behavior of 0.1.x). The replicate control is
      one side of every half-minus-replicate gap, so this stratification is circular; it is kept for comparison.

    For each stratum: the half-minus-replicate gaps with cluster-bootstrap intervals, the share of records with no significant
    gene in the half-cell control, and the share of the truth residual that is a context offset. Returns ``strata`` and
    ``reading`` (one line per gap quantity, see :func:`stratum_reading`) and ``records`` (effect and stratum of each record; the
    stratum is missing for a record left out).
    """
    if effect_source not in EFFECT_SOURCES:
        raise ValueError(f"effect_source must be one of {EFFECT_SOURCES}, got {effect_source!r}")
    grid = DesignGridParams() if grid is None else grid
    params = AuditParams() if params is None else params
    if effect_source == "out-of-context" and params.negative_control == "other-perturbations":
        raise ValueError("out-of-context effect size requires multiple contexts (negative_control='other-contexts')")
    res = audit_from_adata(adata, context_col, pert_col, control_label, rep_col, params=params, batch_col=batch_col, genes=genes, keep=True)
    arrays, scores = res["_arrays"], res["_record_scores"]
    records = arrays["records"]
    ctx, comp = records.context.to_numpy(), records.compound.to_numpy()
    resid = arrays["truth"] - arrays["mu_score"]
    wide = {}
    for metric in ("wmse", "nir"):
        for control in ("half", "rep", "half_interp", "rep_interp"):
            s = scores[(scores.metric == metric) & (scores.control == control)].sort_values("record")
            wide[(metric, control)] = s.drf.to_numpy()
    ok = np.isfinite(wide[("nir", "half")])  # records alone in their context group have no NIR and are not scored
    if effect_source == "replicate":
        effect = np.linalg.norm(arrays["rep"], axis=1)
        stratum = effect_quartiles(effect, grid.effect_strata)
    else:
        effect = np.linalg.norm(0.5 * (arrays["neg"] + arrays["mu_score"]), axis=1)
        ok &= np.isfinite(effect)
        stratum = np.full(len(effect), None, dtype=object)
        stratum[ok] = effect_quartiles(effect[ok], grid.effect_strata)
    rows = []
    for name in sorted({q for q in stratum if q is not None}):
        i = np.flatnonzero((stratum == name) & ok)
        r = {"stratum": name, "records": len(i), "effect_median": float(np.median(effect[i]))}
        for col, (metric, control) in GAPS.items():
            half, rep = ("half_interp", "rep_interp") if "interp" in col else ("half", "rep")
            gap = wide[(metric, half)][i] - wide[(metric, rep)][i]
            est, lo, hi, _ = bootstrap_mean(gap, ctx[i], comp[i], replace(params, bootstrap_draws=grid.bootstrap_draws))
            r[f"{col}_mean"], r[f"{col}_lo95"], r[f"{col}_hi95"] = est, lo, hi
        r["zero_sig_half"] = float((arrays["padj_half"][i] >= params.deg_alpha).all(1).mean())
        r["offset_share"] = offset_share(resid[i], ctx[i])["overall"]
        rows.append(r)
    strata = pd.DataFrame(rows)
    reading = pd.DataFrame({"quantity": list(GAPS), "reading": [stratum_reading(strata, c) for c in GAPS]})
    return {"strata": strata, "reading": reading,
            "records": pd.DataFrame({"context": ctx, "compound": comp, "effect": effect, "stratum": stratum})}
