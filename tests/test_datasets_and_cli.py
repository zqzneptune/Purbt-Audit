import json
import os
import subprocess
import sys

import pytest

import purbt_audit
from purbt_audit import AuditParams, audit_from_adata, get_toy_path, list_toy_datasets, load_toy_adata, toy_columns, toy_info, verify_toy
from purbt_audit.cli import main

NAMES = ["op3_toy", "sciplex3_toy"]


def test_manifest_lists_the_bundled_toys():
    assert list_toy_datasets() == NAMES
    with pytest.raises(KeyError):
        toy_info("nope")


@pytest.mark.parametrize("name", NAMES)
def test_toy_files_match_their_manifest_and_limits(name):
    info = toy_info(name)
    path = get_toy_path(name)
    assert path.exists() and verify_toy(name) and path.stat().st_size == info["bytes"] <= 2_000_000
    assert info["license"] == "CC-BY-4.0" and info["subsampling_seed"] == 123456
    a = load_toy_adata(name)
    assert (a.n_obs, a.n_vars) == (info["cells"], info["genes"]) and 300 <= a.n_vars <= 500
    assert set(a.obs.columns) == {"context", "perturbation", "replicate"} and a.obsm.keys() == set() and not a.layers
    prov = a.uns["purbt_toy_provenance"]
    assert prov["subsampling_seed"] == 123456 and prov["license"] == "CC-BY-4.0" and prov["doi"]
    x = a.X.data
    assert (x == x.round()).all() and x.min() >= 0


def test_total_bundle_size_limit():
    data = get_toy_path(NAMES[0]).parent
    assert sum(p.stat().st_size for p in data.iterdir()) <= 5_000_000


@pytest.mark.parametrize("name", NAMES)
def test_toy_audit_gives_a_meaningful_card(name):
    a = load_toy_adata(name)
    t = audit_from_adata(a, *toy_columns(name), params=AuditParams(bootstrap_draws=300))
    cells = t["cells"].set_index("item")
    assert cells.loc["n_cells", "median"] >= 20 and t["audit_card"].shape == (4, 5)
    assert t["audit_card"].value.between(-1, 1).all() and "decomposition" in t


def test_demo_cli_runs_and_writes_tables(tmp_path, capsys):
    assert main(["demo", "--out", str(tmp_path / "d"), "--draws", "300"]) == 0
    out = capsys.readouterr().out
    for flag in ("positive_control_inflation", "low_power_interpolation_collapse", "context_shift_contamination", "summary_scale_sensitivity"):
        assert out.count(flag) == 2
    assert (tmp_path / "d" / "sciplex3_toy" / "audit_card.tsv").exists() and (tmp_path / "d" / "op3_toy" / "drf.tsv").exists()
    card = json.loads((tmp_path / "d" / "op3_toy" / "audit_card.json").read_text())
    assert [r["flag"] for r in card][0] == "positive_control_inflation"


def test_demo_cli_unknown_dataset_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        main(["demo", "--out", str(tmp_path), "--dataset", "nope"])


def test_h5ad_cli_matches_the_python_api(tmp_path, capsys):
    path = get_toy_path("sciplex3_toy")
    args = ["h5ad", "--input", str(path), "--context-col", "context", "--pert-col", "perturbation", "--control-label", "control",
            "--rep-col", "replicate", "--out", str(tmp_path / "o"), "--draws", "300", "--n-genes", "2000"]
    assert main(args) == 0
    assert "== audit_card" in capsys.readouterr().out
    t = audit_from_adata(load_toy_adata("sciplex3_toy"), *toy_columns("sciplex3_toy"), params=AuditParams(bootstrap_draws=300))
    import pandas as pd
    got = pd.read_csv(tmp_path / "o" / "audit_card.tsv", sep="\t")
    assert list(got.status) == list(t["audit_card"].status)


def test_h5ad_cli_reports_bad_columns(tmp_path):
    with pytest.raises(SystemExit):
        main(["h5ad", "--input", str(get_toy_path("op3_toy")), "--context-col", "nope", "--pert-col", "perturbation",
              "--control-label", "control", "--rep-col", "replicate", "--out", str(tmp_path)])


def test_bundle_cli(tmp_path, capsys):
    import numpy as np

    import synthetic as sy
    a, rec = sy.audit_arrays()
    np.savez(tmp_path / "b.npz", **a)
    rec.to_csv(tmp_path / "r.csv", index=False)
    assert main(["bundle", str(tmp_path / "b.npz"), str(tmp_path / "r.csv"), "--out", str(tmp_path / "o"), "--draws", "200"]) == 0
    assert (tmp_path / "o" / "drf.tsv").exists() and "== drf" in capsys.readouterr().out


def test_grid_cli_on_a_toy(tmp_path, capsys):
    assert main(["grid", "--dataset", "sciplex3_toy", "--part-sizes", "16", "32", "--seeds", "1", "--draws", "100", "--strata",
                 "--out", str(tmp_path / "g")]) == 0
    out = capsys.readouterr().out
    assert "== grid_2d" in out and "== effect_strata" in out
    assert (tmp_path / "g" / "grid_2d.tsv").exists() and (tmp_path / "g" / "grid_thresholds.tsv").exists()


def test_grid_cli_effect_source_option(tmp_path, capsys):
    from purbt_audit.cli import build_parser
    assert build_parser().parse_args(["grid", "--dataset", "x"]).effect_source == "out-of-context"
    assert main(["grid", "--dataset", "sciplex3_toy", "--part-sizes", "32", "--seeds", "1", "--draws", "100", "--strata",
                 "--effect-source", "replicate", "--out", str(tmp_path / "g")]) == 0
    assert "== effect_strata" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["grid", "--dataset", "sciplex3_toy", "--strata", "--effect-source", "truth", "--out", str(tmp_path / "h")])


def test_grid_cli_needs_an_input(tmp_path):
    with pytest.raises(SystemExit):
        main(["grid", "--out", str(tmp_path)])


def test_module_entry_point_and_version(tmp_path):
    env = dict(os.environ)
    r = subprocess.run([sys.executable, "-m", "purbt_audit.cli", "--version"], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and purbt_audit.__version__ in r.stdout


def test_public_api_is_importable():
    for name in purbt_audit.__all__:
        assert hasattr(purbt_audit, name), name
