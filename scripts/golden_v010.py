"""Write the reference outputs of release 0.1.0 that ``tests/test_equivalence_v010.py`` compares against.

The file ``tests/golden_v010.json`` was written by this script with the package at tag ``v0.1.0``::

    git worktree add /tmp/purbt-audit-v010 v0.1.0
    PYTHONPATH=/tmp/purbt-audit-v010/src python scripts/golden_v010.py tests/golden_v010.json

Later releases must reproduce it within ``rtol=1e-10, atol=1e-12`` (text columns such as verdicts exactly). Only audit outputs of
the two bundled toy datasets are stored, no data.
"""
from __future__ import annotations

import json
import sys
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd

PARAMS = {"bootstrap_draws": 300}
SEEDED = {"bootstrap_draws": 300, "split": "seeded", "seed": 7}
GRID = {"part_sizes": (1, 3, 12), "control_sizes": (None, 20), "n_seeds": 2, "bootstrap_draws": 200}


def table(df: pd.DataFrame) -> dict:
    """A table as columns of plain values (floats keep every digit; nan is written as NaN)."""
    out = {}
    for c in df.columns:
        v = df[c].to_numpy()
        out[str(c)] = [x.item() if isinstance(x, np.generic) else x for x in v]
    return out


def cases(pa) -> dict:
    """Every case of the equivalence test, by name, as a dict of tables."""
    warnings.filterwarnings("ignore")
    params = pa.AuditParams(**PARAMS)
    grid = pa.DesignGridParams(**GRID)
    out = {}
    for toy in pa.list_toy_datasets():
        a = pa.load_toy_adata(toy)
        cols = pa.toy_columns(toy)
        for name, p in (("primary", params), ("seeded", replace(params, **SEEDED))):
            t = pa.audit_from_adata(a, *cols, params=p)
            out[f"{toy}/{name}"] = {k: table(v) for k, v in t.items() if not k.startswith("_")}
        t = pa.audit_from_adata(a, *cols, params=params, part_cap=10, control_cap=30)
        out[f"{toy}/caps"] = {k: table(v) for k, v in t.items() if not k.startswith("_")}
        d = pa.downsample_curve(a, *cols, grid=grid, params=params)
        out[f"{toy}/downsample"] = {k: table(v) for k, v in d.items()}
        out[f"{toy}/grid_2d"] = {"grid": table(pa.grid_2d_audit(a, *cols, grid=grid, params=params))}
        d = pa.downsample_curve(a, *cols, grid=grid, params=replace(params, min_cells=60))  # sizes without records are skipped
        out[f"{toy}/downsample_min_cells_60"] = {k: table(v) for k, v in d.items()}
    return out


def main(argv=None) -> None:
    import purbt_audit as pa
    path = (argv or sys.argv[1:])[0]
    with open(path, "w") as f:
        json.dump({"version": pa.__version__, "cases": cases(pa)}, f, indent=0)
        f.write("\n")


if __name__ == "__main__":
    main()
