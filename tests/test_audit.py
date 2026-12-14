import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import synthetic as sy
from purbt_audit import AuditParams, audit, audit_bundle, audit_card, audit_from_adata, select_genes, write_tables
from purbt_audit.audit import load_bundle

FAST = AuditParams(bootstrap_draws=200, n_hvg=100)
COLS = ("context", "perturbation", "control", "replicate")


@pytest.fixture(scope="module")
def arrays():
    return sy.audit_arrays()


@pytest.fixture(scope="module")
def tables(arrays):
    a, rec = arrays
    return audit(a["truth"], a["neg"], rec, half=a["half"], rep=a["rep"], weights=a["weights"], padj_half=a["padj_half"],
                 padj_rep=a["padj_rep"], params=AuditParams(bootstrap_draws=200))


def test_array_audit_golden_and_layout(tables):
    d = tables["drf"].set_index(["metric", "control"])
    assert d.loc[("wmse", "half_minus_rep_interp"), "mean"] == pytest.approx(0.172656217, abs=1e-8)
    assert tables["shift"].set_index(["item", "scope"]).value[("offset_share_of_truth_residual", "all")] == pytest.approx(0.100547917, abs=1e-8)
    assert set(tables) == {"drf", "cells", "shift", "notes"}
    assert tables["drf"].reading.str.startswith("inflation rule:").sum() == 8


def test_without_p_values_the_interpolated_controls_are_skipped(arrays):
    a, rec = arrays
    t = audit(a["truth"], a["neg"], rec, half=a["half"], rep=a["rep"], params=FAST)
    assert not t["drf"].control.str.contains("interp").any() and len(t["notes"]) == 2


def test_inflation_follows_the_half_cell_noise_level(arrays):
    a, rec = arrays
    t = audit(a["truth"], a["neg"], rec, half=a["truth"] + 0.01 * a["half"], rep=a["rep"], params=FAST)
    gap = t["drf"].set_index(["metric", "control"]).loc[("wmse", "half_minus_rep")]
    assert gap["mean"] > 0.05 and gap["reading"].endswith("inflation")


def test_card_has_four_flags_with_stable_columns(tables):
    s = tables["shift"]
    extra = {**tables, "scale_check": pd.DataFrame({"item": ["median_record_pearson_log_of_mean_vs_mean_of_log"], "value": [0.5]})}
    card = audit_card(extra, AuditParams())
    assert list(card.flag) == ["positive_control_inflation", "low_power_interpolation_collapse", "context_shift_contamination",
                               "summary_scale_sensitivity"]
    assert list(card.columns) == ["flag", "value", "rule", "status", "note"] and card.status.iloc[3] == "yes" and len(s) > 0


def test_thresholds_are_parameters(tables):
    extra = {**tables, "scale_check": pd.DataFrame({"item": ["median_record_pearson_log_of_mean_vs_mean_of_log"], "value": [0.5]})}
    strict = audit_card(extra, AuditParams(offset_threshold=0.5, scale_correlation_threshold=0.4))
    assert strict.status.iloc[2] == "no" and strict.status.iloc[3] == "no"


def test_bundle_round_trip(tmp_path, arrays):
    a, rec = arrays
    np.savez(tmp_path / "b.npz", **a)
    t = audit_bundle(load_bundle(tmp_path / "b.npz"), rec, FAST)
    assert "drf" in t
    with pytest.raises(ValueError):
        audit_bundle({"truth": a["truth"]}, rec)
    with pytest.raises(ValueError):
        audit_bundle({"truth": a["truth"], "neg": a["neg"]}, rec.iloc[:5])


def test_bundle_with_decomposition_arrays(arrays):
    a, rec = arrays
    rng = np.random.default_rng(0)
    b = dict(a, resid_a=a["truth"], resid_b=a["truth"] + rng.normal(size=a["truth"].shape), dmso_a=0 * a["truth"], dmso_b=0 * a["truth"])
    t = audit_bundle(b, rec, FAST)
    assert "decomposition" in t and np.allclose(t["decomposition"].R + t["decomposition"].N + t["decomposition"]["T"], t["decomposition"].E)


@pytest.fixture(scope="module")
def sim():
    return sy.simulated_adata()


@pytest.fixture(scope="module")
def sim_tables(sim):
    return audit_from_adata(sim, *COLS, params=FAST)


def test_from_adata_returns_the_card_and_tables(sim_tables):
    assert {"drf", "cells", "shift", "decomposition", "scale_check", "audit_card"} <= set(sim_tables)
    card = sim_tables["audit_card"]
    assert len(card) == 4 and card.status.isin({"yes", "no", "plain only", "not computed", "not applicable"}).all()
    dec = sim_tables["decomposition"]
    assert np.allclose(dec.R + dec.N + dec["T"], dec.E)


def test_same_seed_same_result_and_a_different_seed_changes_the_split(sim, sim_tables):
    again = audit_from_adata(sim, *COLS, params=FAST)
    assert again["drf"].equals(sim_tables["drf"])
    other = audit_from_adata(sim, *COLS, params=AuditParams(bootstrap_draws=200, n_hvg=100, seed=1))
    assert not other["drf"].equals(sim_tables["drf"])


def test_barcode_split_does_not_depend_on_file_order(sim_tables):
    shuffled = sy.simulated_adata(shuffle=True)
    t = audit_from_adata(shuffled, *COLS, params=FAST)
    num = ["mean", "lo95", "hi95"]
    assert np.allclose(t["drf"][num].to_numpy(float), sim_tables["drf"][num].to_numpy(float), atol=1e-12, equal_nan=True)


def test_fixed_gene_panel_is_used(sim):
    genes = select_genes(sim, *COLS, params=FAST)
    assert len(genes) == 100
    a = audit_from_adata(sim, *COLS, params=FAST, genes=genes[:60])
    assert a["audit_card"].shape[0] == 4


def test_caps_change_the_cells_but_not_the_records(sim, sim_tables):
    capped = audit_from_adata(sim, *COLS, params=FAST, part_cap=16, control_cap=40)
    full_n = sim_tables["cells"].set_index("item").loc["n_cells", "median"]
    assert capped["cells"].set_index("item").loc["n_cells", "median"] <= 16 < full_n
    assert capped["cells"].set_index("item").loc["n_cells", "n"] == sim_tables["cells"].set_index("item").loc["n_cells", "n"]


def test_single_context_design(sim):
    one = sim[sim.obs.context == "ctx0"].copy()
    t = audit_from_adata(one, *COLS, params=AuditParams(bootstrap_draws=200, n_hvg=100, negative_control="other-perturbations"))
    card = t["audit_card"].set_index("flag")
    assert card.loc["context_shift_contamination", "status"] == "not applicable" and "decomposition" not in t
    with pytest.raises(ValueError, match="at least two contexts"):
        audit_from_adata(one, *COLS, params=FAST)


def test_input_validation(sim):
    with pytest.raises(ValueError, match="obs lacks"):
        audit_from_adata(sim, "nope", *COLS[1:], params=FAST)
    with pytest.raises(ValueError, match="no cells with"):
        audit_from_adata(sim, COLS[0], COLS[1], "missing", COLS[3], params=FAST)
    normalized = sim.copy()
    normalized.X = np.log1p(normalized.X.toarray()) / 3.7
    with pytest.raises(ValueError, match="raw counts"):
        audit_from_adata(normalized, *COLS, params=FAST)
    one_unit = sim[sim.obs.replicate == "u0"].copy()
    with pytest.raises(ValueError, match="two replicate units"):
        audit_from_adata(one_unit, *COLS, params=FAST)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dup = ad.concat([sim[:10], sim[:10]])
    with pytest.raises(ValueError, match="unique"):
        audit_from_adata(dup, *COLS, params=FAST)


def test_write_tables(tmp_path, sim_tables):
    out = write_tables(sim_tables, tmp_path / "o")
    assert (out / "audit_card.tsv").exists() and (out / "audit_card.json").exists() and (out / "audit.json").exists()
    assert not any(p.name.startswith("_") for p in out.iterdir())
