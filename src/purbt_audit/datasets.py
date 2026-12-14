"""Bundled toy datasets: small real public subsets for the demo, the tests and the documentation.

Each toy is a raw-count ``.h5ad`` with ``obs`` columns ``context``, ``perturbation`` and ``replicate``, gene symbols as
``var_names`` and provenance in ``uns["purbt_toy_provenance"]``. The manifest ``toy_manifest.json`` records shapes, SHA-256
checksums and licenses. See ``DATA_LICENSES.md`` in the repository for the upstream sources.
"""
from __future__ import annotations

import hashlib
import json
from importlib import resources
from pathlib import Path


def _manifest() -> dict:
    return json.loads(resources.files("purbt_audit").joinpath("data/toy_manifest.json").read_text())


def list_toy_datasets() -> list[str]:
    """Names of the bundled toy datasets."""
    return sorted(_manifest())


def toy_info(name: str) -> dict:
    """Manifest entry of a toy: file, shape, checksum, license, source and the column names to pass to the audit."""
    m = _manifest()
    if name not in m:
        raise KeyError(f"unknown toy dataset {name!r}; available: {sorted(m)}")
    return dict(m[name])


def get_toy_path(name: str) -> Path:
    """Path of the toy's ``.h5ad`` file inside the installed package."""
    info = toy_info(name)
    return Path(str(resources.files("purbt_audit").joinpath("data/" + info["file"])))


def verify_toy(name: str) -> bool:
    """Whether the installed file matches the checksum of the manifest."""
    h = hashlib.sha256()
    with open(get_toy_path(name), "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest() == toy_info(name)["sha256"]


def load_toy_adata(name: str):
    """Read a toy dataset as an ``AnnData`` of raw counts."""
    import anndata as ad
    return ad.read_h5ad(get_toy_path(name))


def toy_columns(name: str) -> tuple[str, str, str, str]:
    """``(context_col, pert_col, control_label, rep_col)`` of a toy, in the argument order of the audit functions."""
    i = toy_info(name)
    return i["context_col"], i["perturbation_col"], i["control_label"], i["replicate_col"]
