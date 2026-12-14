import numpy as np
import pytest

import synthetic as sy
from purbt_audit import inference as I
from purbt_audit.params import DEFAULT_SEED


@pytest.fixture(scope="module")
def b():
    return sy.bootstrap_inputs()


def test_cluster_bootstrap_golden(b):
    v, line, comp = b
    got = I.cluster_bootstrap(v[:, 0], line, comp, 500, 123456)
    assert got == pytest.approx((-0.353437494, -0.58315175, -0.090292277), abs=1e-8)
    assert I.cluster_draws(v, line, comp, 500, 123456).sum() == pytest.approx(-268.702881975, abs=1e-6)
    got = I.ratio_bootstrap(np.abs(v[:, 0]), np.abs(v[:, 1]) + 1, 500, 123456)
    assert got == pytest.approx((0.380167949, 0.29335076, 0.466856735), abs=1e-8)


def test_seed_controls_the_draws_and_nothing_else(b):
    v, line, comp = b
    a1 = I.cluster_draws(v, line, comp, 200, 7)
    assert np.array_equal(a1, I.cluster_draws(v, line, comp, 200, 7))
    assert not np.array_equal(a1, I.cluster_draws(v, line, comp, 200, 8))
    assert np.array_equal(I.cluster_draws(v, line, comp, 200), I.cluster_draws(v, line, comp, 200, DEFAULT_SEED))
    np.random.seed(0)  # the global generator is not used
    x = I.cluster_draws(v, line, comp, 200)
    np.random.seed(1)
    assert np.array_equal(x, I.cluster_draws(v, line, comp, 200))


def test_interval_covers_the_mean(b):
    v, line, comp = b
    est, lo, hi = I.cluster_bootstrap(v[:, 1], line, comp, 2000)
    assert lo < est < hi


def test_jackknife_ci_is_centered():
    jk = np.array([1.0, 1.1, 0.9, 1.05, 0.95])
    lo, hi = I.jackknife_ci(1.0, jk)
    assert lo < 1.0 < hi and (lo + hi) / 2 == pytest.approx(1.0)


def test_inflation_verdict_cases():
    assert I.inflation_verdict(0.06, 0.2) == "inflation"
    assert I.inflation_verdict(-0.1, 0.01) == "no material inflation"
    assert I.inflation_verdict(0.0, 0.2) == "inconclusive"
    assert I.inflation_verdict(0.0, 0.2, threshold=-0.1) == "inflation"


def test_paired_contrast_bootstrap_equals_bootstrap_of_the_difference(b):
    v, line, comp = b
    r = I.paired_contrast_bootstrap(v[:, 0], v[:, 1], line, comp, 500, 123456, threshold=0.05)
    est, lo, hi = I.cluster_bootstrap(v[:, 0] - v[:, 1], line, comp, 500, 123456)
    assert (r["diff"], r["lo95"], r["hi95"]) == (est, lo, hi) and r["reading"] in {"inflation", "inconclusive", "no material inflation"}


def test_paired_contrast_of_a_constant_offset_is_degenerate(b):
    v, line, comp = b
    r = I.paired_contrast_bootstrap(v[:, 0] + 0.5, v[:, 0], line, comp, 300)
    assert r["diff"] == pytest.approx(0.5) and r["lo95"] == pytest.approx(0.5) and r["hi95"] == pytest.approx(0.5)


def test_paired_contrast_rejects_bad_input(b):
    v, line, comp = b
    with pytest.raises(ValueError):
        I.paired_contrast_bootstrap(v[:5, 0], v[:6, 0], line[:5], comp[:5])
    bad = v[:, 0].copy()
    bad[0] = np.nan
    with pytest.raises(ValueError):
        I.paired_contrast_bootstrap(bad, v[:, 1], line, comp)


def test_paired_contrasts_table(b):
    import pandas as pd
    v, line, comp = b
    wide = pd.DataFrame(v, columns=["a", "b", "c"])
    t = I.paired_contrasts(wide, [("a", "b"), ("b", "c")], line, comp, 200)
    assert list(t.a) == ["a", "b"] and t.shape == (2, 5)


def test_gain_and_verdict(b):
    v, line, comp = b
    base, rep = v[:, 1], v[:, 1] + 1.0
    g = I.gain(base + 0.5, base, rep, True, line, comp, 300)
    assert g["g"] == pytest.approx(0.5) and g["g_lo"] <= g["g"] <= g["g_hi"]
    none = I.gain(base, base, base, True, line, comp, 300)
    assert np.isnan(none["g"])
    good = {"ls": (0.3, 0.1, 0.5), "wmse": (0.3, 0.1, 0.5), "nir": (0.2, 0.05, 0.4)}
    assert I.verdict(good) == "A"
    nothing = {m: (0.0, -0.05, 0.02) for m in ("ls", "wmse", "nir")}
    assert I.verdict(nothing) == "B"
    assert I.verdict({"ls": (np.nan, np.nan, np.nan), "wmse": (np.nan, np.nan, np.nan), "nir": (np.nan, np.nan, np.nan)}) == "inconclusive"
