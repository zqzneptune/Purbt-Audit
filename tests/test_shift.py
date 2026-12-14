import numpy as np
import pytest

import synthetic as sy
from purbt_audit import shift as S


def test_energy_parts_add_up_exactly():
    rng = np.random.default_rng(0)
    parts = S.shift_energy(*(rng.normal(size=(7, 25)) for _ in range(4)))
    assert np.allclose(parts["R"] + parts["N"] + parts["T"], parts["E"], atol=1e-12)


def test_decompose_shift_golden_and_identity():
    (ta, tb, da, db, ha, hb), ctx = sy.shift_inputs()
    d = S.decompose_shift(ta, tb, da, db, ctx, ha, hb)
    pooled = d[d.context == "pooled"].iloc[0]
    expected = [32.418548532, -0.754647387, -3.66353088, 36.836726798, 35.364781557]
    assert [pooled[k] for k in ("E", "R", "N", "T", "N_samp")] == pytest.approx(expected, abs=1e-8)
    assert np.allclose(d.R + d.N + d["T"], d.E)
    assert np.allclose(d.N_excess, d.N - d.N_samp)


def test_a_reproducible_shift_is_all_R():
    rng = np.random.default_rng(1)
    ctx = np.repeat(np.array(["a", "b"]), 8)
    shift = np.repeat(rng.normal(size=(2, 30)), 8, axis=0)
    zero = np.zeros_like(shift)
    d = S.decompose_shift(shift, shift, zero, zero, ctx)
    assert np.allclose(d.R_share, 1) and np.allclose(d.N, 0) and np.allclose(d["T"], 0)


def test_offset_share_of_a_pure_shift_is_one():
    ctx = np.repeat(np.array(["a", "b", "c"]), 6)
    shift = np.repeat(np.random.default_rng(2).normal(size=(3, 12)), 6, axis=0)
    out = S.offset_share(shift, ctx)
    assert out["overall"] == pytest.approx(1) and set(out["per_context"]) == {"a", "b", "c"}
    noise = np.random.default_rng(3).normal(size=(18, 12))
    assert S.offset_share(noise, ctx)["overall"] < 0.5


def test_jackknife_point_row_matches_shift_energy():
    (ta, tb, da, db, ha, hb), ctx = sy.shift_inputs()
    unit = np.tile(np.arange(6), 5)
    jk = S.shift_energy_jackknife(ta, tb, da, db, ctx, unit, ha, hb)
    assert jk["E"].shape == (7, 5) and list(jk["contexts"]) == list("abcde")
    by = S.context_index(ctx)
    means = [np.stack([x[i].mean(0) for i in by]) for x in (ta, tb, da, db)]
    point = S.shift_energy(*means)
    assert np.allclose(jk["E"][0], point["E"]) and np.allclose(jk["R"][0] + jk["N"][0] + jk["T"][0], jk["E"][0])
    assert "N_sampling" in jk and not np.allclose(jk["E"][1], jk["E"][0])
