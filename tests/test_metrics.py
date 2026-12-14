import numpy as np
import pytest

import synthetic as sy
from purbt_audit import metrics as M


@pytest.fixture(scope="module")
def d():
    return sy.arrays()


def test_golden_values_of_the_frozen_definitions(d):
    x, y, w, p, by = d["x"], d["y"], d["w"], d["p"], d["by"]
    assert M.lfc(np.abs(x), np.abs(y), 0.3).sum() == pytest.approx(-19.15380636, abs=1e-8)
    assert M.wmse(x, y, w).sum() == pytest.approx(56.512832951, abs=1e-8)
    assert M.nir(x, y).sum() == pytest.approx(14.379310345, abs=1e-8)
    assert M.drf(x[:, 0], y[:, 0], True).sum() == pytest.approx(4.32688874, abs=1e-8)
    assert M.interpolate(x, y, p).sum() == pytest.approx(52.195581135, abs=1e-8)
    assert M.bh(p[0]).sum() == pytest.approx(38.80260096, abs=1e-8)
    assert M.rowcorr(x, y).sum() == pytest.approx(-0.494414673, abs=1e-8)
    assert M.ls_centered(x, y, w, by).sum() == pytest.approx(-0.761552321, abs=1e-8)


def test_seurat_hvg_golden():
    n, tot, sq, det = sy.counts_summary()
    expected = [10, 21, 25, 28, 30, 35, 43, 52, 55, 62, 69, 76, 87, 91, 96, 104, 105, 113, 117, 133, 144, 147, 155, 161, 163, 165, 168, 190, 191, 198]
    assert M.seurat_hvg(n, tot, sq, 30).tolist() == expected
    assert set(M.select_hvg(n, tot, sq, det, 30)) <= set(range(200))


def test_lfc_is_zero_for_equal_means_and_signed():
    a = np.array([1.0, 2.0, 4.0])
    assert np.allclose(M.lfc(a, a, 0.1), 0)
    assert M.lfc(np.array([3.0]), np.array([1.0]), 0.0)[0] == pytest.approx(np.log2(3))


def test_drf_is_clipped_and_directional():
    assert M.drf(np.array([5.0]), np.array([0.0]), True)[0] == 1.0
    assert M.drf(np.array([-5.0]), np.array([0.0]), True)[0] == -1.0
    assert M.drf(np.array([0.0]), np.array([0.5]), False)[0] > 0  # a lower error than the negative is an improvement


def test_bh_is_monotone_and_bounded():
    p = np.array([0.001, 0.01, 0.02, 0.5, 0.9])
    q = M.bh(p)
    assert np.all(q >= p) and np.all(q <= 1) and np.all(np.diff(q) >= -1e-12)
    rows = M.bh_rows(np.vstack([p, p[::-1]]))
    assert np.allclose(rows[0], q) and np.allclose(rows[1], q[::-1])


def test_deg_weights_sum_to_one_or_zero():
    t = np.array([[0.0, 1.0, 3.0], [2.0, 2.0, 2.0]])
    w = M.deg_weights(t)
    assert w[0].sum() == pytest.approx(1) and w[1].sum() == 0 and w[0, 0] == 0


def test_deg_one_vs_rest_flags_a_shifted_group():
    rng = np.random.default_rng(0)
    n = np.array([40, 40, 40])
    x = rng.normal(0, 1, (3, 40, 25))
    x[0, :, 0] += 3.0
    total, sumsq = x.sum(1), (x**2).sum(1)
    t, p = M.deg_one_vs_rest(n, total, sumsq)
    assert p[0, 0] < 1e-6 and t[0, 0] > 0 and np.median(p[0, 1:]) > 0.05
    t1, p1 = M.deg_one_vs_rest(np.array([1, 40]), total[:2], sumsq[:2])
    assert (t1 == 0).all() and (p1 == 1).all()


def test_interpolate_endpoints():
    a, b = np.ones(3), np.zeros(3)
    assert np.allclose(M.interpolate(a, b, np.zeros(3)), 1) and np.allclose(M.interpolate(a, b, np.ones(3)), 0)
    assert np.allclose(M.interpolate(a, b, np.full(3, np.nan)), 0)


def test_nir_rewards_the_right_prediction():
    rng = np.random.default_rng(1)
    truth = rng.normal(size=(20, 30))
    assert M.nir(truth, truth).min() == 1.0  # every record is closest to its own truth
    assert M.nir(truth[::-1], truth).mean() < 0.65
    with pytest.raises(ValueError):
        M.nir(truth[:1], truth[:1])


def test_pure_line_shift_centers_to_zero():
    by = [np.arange(0, 5), np.arange(5, 10)]
    shift = np.repeat(np.array([[1.0, -2.0, 0.5], [0.3, 0.2, -1.0]]), 5, axis=0)
    assert np.all(M.line_center(shift, by) == 0)
    rng = np.random.default_rng(2)
    truth = shift + rng.normal(size=shift.shape)
    assert M.ls_centered(shift, truth, np.zeros_like(shift), by).max() == 0  # a constant residual cannot score
    assert M.ls_score(shift, truth, np.zeros_like(shift)).mean() > 0.2


def test_line_mean_requires_full_coverage():
    with pytest.raises(ValueError):
        M.line_mean(np.ones((4, 2)), [np.array([0, 1])])


def test_split_parts_partition_the_cells():
    rng = np.random.default_rng(3)
    parts = M.split_parts(rng.random(21), rng.random(21), 4)
    assert (parts["A"] ^ parts["B"]).all() and parts["Bm"].sum() == 4 and parts["Rm"].sum() == 4 and parts["all"].all()
