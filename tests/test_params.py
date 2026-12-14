import dataclasses

import pytest

from purbt_audit import AuditParams, DesignGridParams, ProbeParams
from purbt_audit.params import DEFAULT_SEED, RIDGE_C_GRID, RIDGE_K_GRID


def test_defaults_match_the_specification():
    p = AuditParams()
    assert DEFAULT_SEED == 123456 and p.seed == 123456
    assert p.inflation_threshold == 0.05 and p.offset_threshold == 0.10
    assert p.bootstrap_draws == 10_000 and p.min_cells == 30 and p.deg_alpha == 0.05
    assert p.pseudocount == 0.1 and p.n_hvg == 2000


def test_parameter_sets_are_immutable():
    for obj in (AuditParams(), DesignGridParams(), ProbeParams()):
        with pytest.raises(dataclasses.FrozenInstanceError):
            obj.seed = 1


def test_probe_grids():
    p = ProbeParams()
    assert p.ridge_k_grid == RIDGE_K_GRID == (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
    assert len(RIDGE_C_GRID) == 13 and RIDGE_C_GRID[0] == 1e-3 and RIDGE_C_GRID[-1] == 1e3
    assert all(isinstance(c, float) for c in RIDGE_C_GRID)


def test_design_seeds_are_consecutive():
    assert DesignGridParams(seed=10, n_seeds=3).seeds() == [10, 11, 12]


@pytest.mark.parametrize("kwargs", [{"gene_selection": "x"}, {"split": "x"}, {"negative_control": "x"}, {"bootstrap_draws": 0}, {"min_cells": 1}])
def test_audit_params_validate(kwargs):
    with pytest.raises(ValueError):
        AuditParams(**kwargs)


def test_design_params_validate():
    with pytest.raises(ValueError):
        DesignGridParams(n_seeds=0)
    with pytest.raises(ValueError):
        DesignGridParams(part_sizes=())
