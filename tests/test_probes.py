import numpy as np
import pytest

import synthetic as sy
from purbt_audit import ProbeParams
from purbt_audit import probes as P


@pytest.fixture(scope="module")
def inp():
    return sy.probe_inputs()


def test_golden_values_of_the_closed_form_probes(inp):
    z, r, mask, zn, zf, zfn = inp
    out, k = P.line_template(z, r, mask, zn)
    assert out.sum() == pytest.approx(1.536607372, abs=1e-8) and k == 3
    out, k = P.per_drug_ridge(z, r, mask, zn)
    assert out.sum() == pytest.approx(0.632539212, abs=1e-8) and k == 10
    out, c = P.ridge_per_task(zf, r, mask, zfn)
    assert out.sum() == pytest.approx(-4.202257417, abs=1e-8) and c == 1000.0
    assert P.reduced_rank_predict(zf, r[:, 0], 1.0, zfn, 2).sum() == pytest.approx(-3.493479113, abs=1e-8)


def test_derangement_has_no_fixed_point_and_is_seeded():
    p = P.derangement(9, 123456)
    assert p.tolist() == [7, 3, 4, 0, 6, 8, 2, 5, 1] or sorted(p) == list(range(9))
    assert p.tolist() == P.derangement(9, 123456).tolist()
    assert P.derangement(9, np.random.default_rng(123456)).tolist() == [7, 3, 4, 0, 6, 8, 2, 5, 1]
    for s in range(20):
        assert not (P.derangement(5, s) == np.arange(5)).any()
    with pytest.raises(ValueError):
        P.derangement(1)


def test_standardize_uses_training_statistics_and_clips():
    train = np.random.default_rng(0).normal(5, 2, size=(30, 6))
    new = np.full((2, 6), 1000.0)
    zt, zn = P.standardize(train, new, floor=0.05, clip=5.0)
    assert np.allclose(zt.mean(0), 0, atol=1e-9) and np.all(zn == 5.0)


def test_per_drug_ridge_recovers_a_planted_slope():
    rng = np.random.default_rng(1)
    n, t, g = 40, 3, 12
    z = rng.normal(size=(n, g))
    slope = rng.normal(size=(t, g))
    r = z[:, None, :] * slope[None] + rng.normal(0, 0.05, size=(n, t, g))
    out, _ = P.per_drug_ridge(z, r, np.ones((n, t), bool), z[:5])
    assert np.corrcoef(out.ravel(), (z[:5, None, :] * slope[None]).ravel())[0, 1] > 0.95


def test_ridge_per_task_fits_a_linear_map_and_ignores_missing_tasks():
    rng = np.random.default_rng(2)
    n, d, t, g = 30, 5, 3, 8
    z = rng.normal(size=(n, d))
    beta = rng.normal(size=(d, g))
    r = np.repeat((z @ beta)[:, None, :], t, axis=1)
    mask = np.ones((n, t), bool)
    mask[:, 2] = False
    mask[0, 2] = True  # a task with a single line predicts 0
    out, c = P.ridge_per_task(z, r, mask, z[:4])
    assert np.corrcoef(out[:, 0].ravel(), (z[:4] @ beta).ravel())[0, 1] > 0.95 and np.all(out[:, 2] == 0)


def test_loo_error_shortcuts_equal_brute_force():
    rng = np.random.default_rng(3)
    z, r = rng.normal(size=(12, 4)), rng.normal(size=(12, 3))
    lam = 0.7
    brute = 0.0
    for i in range(12):
        keep = np.arange(12) != i
        brute += float(((r[i] - z[i] @ P.ridge_fit(z[keep], r[keep], lam)) ** 2).sum())
    assert P.ridge_loo_mse(z, r, lam) == pytest.approx(brute, rel=1e-10)


def _problem(seed=4, n=16, t=5, g=20):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, g))
    line_shift = rng.normal(size=(n, g)) * 0.5
    drug = rng.normal(size=(t, g))
    truth = drug[None] + line_shift[:, None, :] + rng.normal(0, 0.1, size=(n, t, g))
    return z, truth, np.ones((n, t), bool), line_shift


@pytest.mark.parametrize("probe", ["drug_mean", "line_template", "per_drug_ridge", "ridge"])
def test_evaluate_probe_cv_structure(probe):
    z, truth, mask, _ = _problem()
    out = P.evaluate_probe_cv(truth, mask, z, probe)
    rec = out["records"]
    assert len(rec) == 16 * 5 and set(out["summary"].metric) == {"wmse", "nir", "ls", "ls_centered"}
    assert rec[["wmse", "nir", "ls", "ls_centered"]].notna().all().all()
    assert 0 <= out["shift"].set_index("item").value["offset_share_of_truth_residual"] <= 1


def test_drug_mean_probe_has_zero_centered_ls_signal_and_a_shift_dominated_residual():
    z, truth, mask, shift = _problem()
    out = P.evaluate_probe_cv(truth, mask, None, "drug_mean")
    assert out["shift"].set_index("item").value["offset_share_of_truth_residual"] > 0.8
    assert abs(out["summary"].set_index("metric").loc["ls_centered", "mean"]) < 1e-9  # a constant prediction residual has no centered signal


def test_a_line_template_removes_a_shared_line_shift_when_features_carry_it():
    rng = np.random.default_rng(5)
    n, t, g = 24, 4, 15
    z = rng.normal(size=(n, g))
    shift = z * 0.8  # the line shift is a function of the line's expression
    truth = rng.normal(size=(t, g))[None] + shift[:, None, :]
    mask = np.ones((n, t), bool)
    base = P.evaluate_probe_cv(truth, mask, z, "drug_mean")["summary"].set_index("metric")
    tmpl = P.evaluate_probe_cv(truth, mask, z, "line_template", params=ProbeParams(n_pc=8))["summary"].set_index("metric")
    assert tmpl.loc["wmse", "mean"] < base.loc["wmse", "mean"] and tmpl.loc["ls", "mean"] > base.loc["ls", "mean"]


def test_k_fold_and_loo_agree_on_record_count_and_are_reproducible():
    z, truth, mask, _ = _problem()
    a = P.evaluate_probe_cv(truth, mask, z, "ridge", params=ProbeParams(folds=4))
    b = P.evaluate_probe_cv(truth, mask, z, "ridge", params=ProbeParams(folds=4))
    assert len(a["records"]) == 80 and a["records"].equals(b["records"]) and len(a["penalties"]) == 4


def test_evaluate_probe_cv_validation():
    z, truth, mask, _ = _problem()
    with pytest.raises(ValueError):
        P.evaluate_probe_cv(truth, mask, z, "unknown")
    with pytest.raises(ValueError):
        P.evaluate_probe_cv(truth, mask, None, "ridge")
    with pytest.raises(ValueError):
        P.evaluate_probe_cv(truth, mask[:, :2], z, "ridge")
