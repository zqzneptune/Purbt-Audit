"""Release 0.1.1 changed how the audit sums cells (no indicator matrices, one normalization per design), not what it computes.

Every table of :func:`audit_from_adata`, :func:`downsample_curve` and :func:`grid_2d_audit` on the two bundled toy datasets must
match the outputs of release 0.1.0 (``golden_v010.json``, written by ``scripts/golden_v010.py`` at tag ``v0.1.0``): numbers within
``rtol=1e-10, atol=1e-12`` and text (verdicts, readings, notes, skipped reasons) exactly.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import purbt_audit as pa

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = json.loads((Path(__file__).parent / "golden_v010.json").read_text())


def _cases():
    spec = importlib.util.spec_from_file_location("golden_v010", ROOT / "scripts" / "golden_v010.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return json.loads(json.dumps(mod.cases(pa)))  # through JSON, as the reference was stored


@pytest.fixture(scope="module")
def now():
    return _cases()


def test_reference_is_from_release_010():
    assert GOLDEN["version"] == "0.1.0"


@pytest.mark.parametrize("case", sorted(GOLDEN["cases"]))
def test_matches_release_010(now, case):
    ref, new = GOLDEN["cases"][case], now[case]
    assert sorted(ref) == sorted(new)
    for name, cols in ref.items():
        assert list(cols) == list(new[name]), (case, name)
        for col, want in cols.items():
            got = new[name][col]
            assert len(got) == len(want), (case, name, col)
            if any(isinstance(v, float) for v in want + got):
                np.testing.assert_allclose(np.asarray(got, float), np.asarray(want, float), rtol=1e-10, atol=1e-12,
                                           err_msg=f"{case} {name} {col}")
            else:
                assert got == want, (case, name, col)
