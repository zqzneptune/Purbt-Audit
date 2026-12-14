import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import synthetic as sy
from purbt_audit import (
    AuditParams,
    DesignGridParams,
    audit_from_adata,
    downsample_curve,
    effect_quartiles,
    effect_size_strata,
    grid_2d_audit,
    grid_thresholds,
    select_genes,
)
from purbt_audit.design import stratum_reading

COLS = ("context", "perturbation", "control", "replicate")
PARAMS = AuditParams(n_hvg=100)
GRID = DesignGridParams(part_sizes=(12, 24), control_sizes=(None, 40), n_seeds=2, bootstrap_draws=150)


@pytest.fixture(scope="module")
def sim():
    return sy.simulated_adata()


def test_downsample_curve_shape_and_monotone_cells(sim):
    out = downsample_curve(sim, *COLS, grid=DesignGridParams(part_sizes=(12, 24), n_seeds=2, bootstrap_draws=150), params=PARAMS)
    assert list(out["curve"].m) == [12, 24] and len(out["runs"]) == 4 and out["skipped"].empty
    assert {"gap_interp_wmse_mean", "gap_interp_wmse_verdict", "zero_sig_half_mean"} <= set(out["curve"].columns)
    z = out["curve"].set_index("m").zero_sig_half_mean
    assert z[12] >= z[24] - 0.15  # fewer cells cannot give a much lower share of records without significant genes


def test_downsample_is_reproducible(sim):
    g = DesignGridParams(part_sizes=(16,), n_seeds=1, bootstrap_draws=100)
    a, b = downsample_curve(sim, *COLS, grid=g, params=PARAMS), downsample_curve(sim, *COLS, grid=g, params=PARAMS)
    assert a["runs"].equals(b["runs"])


def test_downsample_reports_sizes_without_records(sim):
    out = downsample_curve(sim, *COLS, grid=DesignGridParams(part_sizes=(1,), n_seeds=1, bootstrap_draws=100),
                           params=AuditParams(n_hvg=100, min_cells=2))
    assert out["curve"].empty or len(out["curve"]) == 1


def test_grid_2d_audit_columns_and_rows(sim):
    t = grid_2d_audit(sim, *COLS, grid=GRID, params=PARAMS)
    assert len(t) == 4 and set(t.m) == {12, 24} and set(t.n_ctrl) == {40, 120}
    for c in ("gap_interp_wmse_hi95", "gap_plain_nir_mean", "N_samp_over_E_pooled", "lsc_rep_sd_seeds", "thin", "records"):
        assert c in t
    assert t.thin.all() and (t.seeds == 2).all()


def _fake_grid():
    rows = []
    for m in (16, 32):
        for n in (50, 100, 250):
            rows.append({"m": m, "n_ctrl": n, "thin": False, "N_samp_over_E_pooled": 0.5 if n == 50 else 0.1,
                         "zero_sig_half_mean": 0.02 if m == 32 else 0.4, "gap_interp_wmse_hi95": 0.01, "gap_interp_nir_hi95": 0.01 if m == 16 else 0.2,
                         "gap_plain_wmse_hi95": 0.3, "gap_plain_nir_hi95": 0.3, "lsc_rep_sd_seeds": 0.001})
    return pd.DataFrame(rows)


def test_grid_thresholds_rules():
    r = grid_thresholds(_fake_grid())
    safe = r[r.rule == "safe_T1_T2_T3"]
    # safe needs T1 (n > 50), T2 (m = 32) and T3 (nir bound only at m = 16): never all three
    assert safe.grid_points_meeting.sum() == 0
    t1 = r[(r.rule == "T1_Nsamp_over_E_lt_max") & (r.reads == "min n_ctrl at m")]
    assert t1.value.tolist() == [100, 100]
    t2 = r[(r.rule == "T2_zero_sig_half_le_max") & (r.reads == "min m at n_ctrl")]
    assert t2.value.tolist() == [32, 32, 32]
    t3 = r[(r.rule == "T3_interp_gap_hi_lt_max_wmse_and_nir") & (r.reads == "max m meeting rule at n_ctrl")]
    assert t3.value.tolist() == [16, 16, 16]


def test_thin_points_are_dropped_unless_all_thin():
    g = _fake_grid()
    g.loc[g.m == 16, "thin"] = True
    assert set(grid_thresholds(g).query("reads == 'min n_ctrl at m'")["at"]) == {32}
    g["thin"] = True
    r = grid_thresholds(g)
    assert set(r.thin_flag) != {""} and set(r.query("reads == 'min n_ctrl at m'")["at"]) == {16, 32}


def test_effect_quartiles_are_balanced_and_ordered():
    e = np.random.default_rng(0).normal(size=100)
    q = effect_quartiles(e)
    assert {k: int((q == k).sum()) for k in ("Q1", "Q2", "Q3", "Q4")} == {"Q1": 25, "Q2": 25, "Q3": 25, "Q4": 25}
    assert e[q == "Q1"].max() <= e[q == "Q2"].min() and e[q == "Q3"].max() <= e[q == "Q4"].min()


def test_stratum_reading_rules():
    base = {"stratum": ["Q1", "Q2", "Q3", "Q4"]}
    up = pd.DataFrame({**base, "gap_interp_wmse_mean": [0.0, 0.1, 0.2, 0.3], "gap_interp_wmse_lo95": [-0.1, 0.0, 0.1, 0.2]})
    down = pd.DataFrame({**base, "gap_interp_wmse_mean": [0.3, 0.2, 0.1, 0.0], "gap_interp_wmse_lo95": [0.2, 0.1, 0.0, -0.1]})
    flat = pd.DataFrame({**base, "gap_interp_wmse_mean": [0.1, 0.0, 0.1, 0.0], "gap_interp_wmse_lo95": [0.0] * 4})
    assert stratum_reading(up) == "inflation grows with effect"
    assert stratum_reading(down) == "inflation is a weak-effect phenomenon"
    assert stratum_reading(flat) == "no ordering"


def test_effect_size_strata_on_data(sim):
    out = effect_size_strata(sim, *COLS, grid=DesignGridParams(bootstrap_draws=150), params=PARAMS)
    s = out["strata"]
    assert list(s.stratum) == ["Q1", "Q2", "Q3", "Q4"] and s.records.sum() == len(out["records"]) and s.effect_median.is_monotonic_increasing
    assert len(out["reading"]) == 4 and {"zero_sig_half", "offset_share"} <= set(s.columns)


def test_effect_size_default_is_out_of_context(sim):
    grid = DesignGridParams(bootstrap_draws=100)
    out = effect_size_strata(sim, *COLS, grid=grid, params=PARAMS)
    arrays = audit_from_adata(sim, *COLS, params=PARAMS, keep=True)["_arrays"]
    expected = np.linalg.norm(0.5 * (arrays["neg"] + arrays["mu_score"]), axis=1)
    assert np.array_equal(out["records"].effect.to_numpy(), expected)
    explicit = effect_size_strata(sim, *COLS, grid=grid, params=PARAMS, effect_source="out-of-context")
    assert explicit["strata"].equals(out["strata"])


def test_out_of_context_effect_ignores_the_focal_context(sim):
    """Changing every cell of one context on one unit leaves that context's effect sizes unchanged (the others move)."""
    grid = DesignGridParams(bootstrap_draws=100)
    genes = select_genes(sim, *COLS, params=PARAMS)
    focal = ((sim.obs.context == "ctx0") & (sim.obs.replicate == "u1")).to_numpy()
    altered = sim.copy()
    x = altered.X.toarray()
    x[focal] = np.round(x[focal] * 2.5)
    altered.X = sp.csr_matrix(x)
    a = effect_size_strata(sim, *COLS, grid=grid, params=PARAMS, genes=genes)["records"]
    b = effect_size_strata(altered, *COLS, grid=grid, params=PARAMS, genes=genes)["records"]
    assert a[["context", "compound"]].equals(b[["context", "compound"]])
    own = (a.context == "ctx0").to_numpy()
    assert own.any() and np.allclose(a.effect[own], b.effect[own], rtol=0, atol=1e-12)
    assert not np.allclose(a.effect[~own], b.effect[~own])


def test_effect_size_replicate_source_is_the_legacy_norm(sim):
    out = effect_size_strata(sim, *COLS, grid=DesignGridParams(bootstrap_draws=100), params=PARAMS, effect_source="replicate")
    arrays = audit_from_adata(sim, *COLS, params=PARAMS, keep=True)["_arrays"]
    assert np.array_equal(out["records"].effect.to_numpy(), np.linalg.norm(arrays["rep"], axis=1))
    assert list(out["strata"].stratum) == ["Q1", "Q2", "Q3", "Q4"] and out["strata"].effect_median.is_monotonic_increasing


def test_effect_size_source_is_validated(sim):
    with pytest.raises(ValueError, match="effect_source"):
        effect_size_strata(sim, *COLS, params=PARAMS, effect_source="truth")


def test_out_of_context_effect_needs_several_contexts(sim):
    one = sim[sim.obs.context == "ctx0"].copy()
    with pytest.raises(ValueError, match="requires multiple contexts"):
        effect_size_strata(one, *COLS, params=AuditParams(n_hvg=100, negative_control="other-perturbations"))
