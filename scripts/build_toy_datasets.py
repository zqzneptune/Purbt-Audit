#!/usr/bin/env python
"""Draw the bundled toy datasets from public h5ad inputs.

usage: build_toy_datasets.py --input-dir DIR --output-dir DIR [--only NAME ...]

``--input-dir`` must hold the upstream files under their published names (see DATA_LICENSES.md):

* ``SrivatsanTrapnell2020_sciplex3.h5ad``, the sci-Plex 3 object of the scPerturb collection (Zenodo 13350497), raw counts.
* ``GSE279945_sc_counts_processed.h5ad``, the OP3 object (GEO GSE279945), stored as log1p of counts per 10,000; integer counts
  are recovered exactly from the smallest non-zero value of each cell.

``--output-dir`` receives one gzip-compressed ``.h5ad`` per toy and ``toy_manifest.json``. Sampling is deterministic: groups are
visited in sorted order and drawn from sorted cell names with ``numpy.random.default_rng(SEED)``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from purbt_audit.metrics import select_hvg
from purbt_audit.params import DEFAULT_SEED

SEED = DEFAULT_SEED
N_HVG, N_DEG = 300, 100
CONTROL = "control"

SPECS = {
    "sciplex3_toy": {
        "input": "SrivatsanTrapnell2020_sciplex3.h5ad",
        "title": "sci-Plex 3 (A549, K562, MCF7; two replicates; 24 h; 10 uM)",
        "source": "Srivatsan et al. 2020, Science 367:45-51, via the scPerturb collection (Peidli et al. 2024, Nat Methods)",
        "doi": "10.1126/science.aax6234; scPerturb 10.5281/zenodo.13350497",
        "license": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "regime": "chemical perturbation, sparse counts, two replicate plates of cells, three cell lines",
        "n_treated": 55, "n_control": 120,
        "contexts": ["A549", "K562", "MCF7"],
        "perturbations": ["Triamcinolone Acetonide", "Sodium Phenylbutyrate", "Valproic acid sodium salt (Sodium valproate)", "Roscovitine (Seliciclib,CYC202)",
                          "Disulfiram ", "Tubastatin A HCl"],
    },
    "op3_toy": {
        "input": "GSE279945_sc_counts_processed.h5ad",
        "title": "OP3 PBMC (B, myeloid and T cells; donors 1 and 2; 24 h)",
        "source": "Szalata et al. 2024, NeurIPS Datasets and Benchmarks, Open Problems perturbation prediction (GEO GSE279945)",
        "doi": "GEO GSE279945; NeurIPS 2024 Datasets and Benchmarks (OP3)",
        "license": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "regime": "primary-cell chemical perturbation, donor replicates, few cells per condition",
        "n_treated": 60, "n_control": 150,
        "contexts": ["B cells", "Myeloid cells", "T cells"],
        "units": ["Donor 1", "Donor 2"],
        "n_drugs": 6, "min_cells": 40,
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def draw(rng: np.random.Generator, names: np.ndarray, n: int) -> np.ndarray:
    names = np.sort(names)
    return names if len(names) <= n else np.sort(rng.choice(names, n, replace=False))


def read_rows(path: Path, names: np.ndarray) -> ad.AnnData:
    """Rows of a backed h5ad by cell name, in the order of the file."""
    a = ad.read_h5ad(path, backed="r")
    pos = np.flatnonzero(a.obs_names.isin(names))
    sub = a[pos].to_memory()
    a.file.close()
    return sub


def select_panel(counts: sp.csr_matrix, is_control: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Column indices: HVGs of the control cells plus the genes whose group means differ most."""
    total = np.asarray(counts.sum(1)).ravel()
    lin = sp.diags(1e4 / total) @ counts
    ctrl = lin[is_control].tocsr()
    sumsq = np.asarray(ctrl.multiply(ctrl).sum(0)).ravel()
    hvg = set(select_hvg(ctrl.shape[0], np.asarray(ctrl.sum(0)).ravel(), sumsq, np.bincount(ctrl.indices, minlength=ctrl.shape[1]), N_HVG).tolist())
    logx = lin.copy().tocsr()
    logx.data = np.log1p(logx.data)
    labels, inv = np.unique(group, return_inverse=True)
    onehot = sp.csr_matrix((np.ones(len(inv)), (inv, np.arange(len(inv)))), shape=(len(labels), len(inv)))
    means = (sp.diags(1 / np.asarray(onehot.sum(1)).ravel()) @ onehot @ logx).toarray()
    spread = means.var(0)
    spread[list(hvg)] = -1
    deg = np.argsort(-spread, kind="stable")[:N_DEG]
    return np.sort(np.array(sorted(hvg) + deg.tolist()))


def assemble(name: str, spec: dict, obs: pd.DataFrame, counts: sp.csr_matrix, genes: np.ndarray, in_path: Path) -> ad.AnnData:
    is_control = (obs.perturbation == CONTROL).to_numpy()
    group = (obs.context + "|" + obs.perturbation).to_numpy()
    top = select_panel(counts, is_control, group)
    x = counts[:, top].tocsr().astype(np.int32)
    out = ad.AnnData(X=x, obs=obs[["context", "perturbation", "replicate"]].astype("category"), var=pd.DataFrame(index=pd.Index(genes[top], name="gene")))
    out.obs_names_make_unique()
    out.var_names_make_unique()
    out.uns["purbt_toy_provenance"] = {
        "dataset": name, "title": spec["title"], "source": spec["source"], "doi": spec["doi"], "license": spec["license"],
        "license_url": spec["license_url"], "input_file": spec["input"], "subsampling_seed": SEED,
        "rule": "groups in sorted order; cells drawn from sorted names with numpy default_rng(seed); genes: "
                f"{N_HVG} Seurat HVGs of control cells plus the {N_DEG} genes with the largest variance of group means of log1p CP10k",
        "control_label": CONTROL, "context_col": "context", "perturbation_col": "perturbation", "replicate_col": "replicate"}
    return out


def build_sciplex3(spec: dict, path: Path, rng: np.random.Generator) -> ad.AnnData:
    a = ad.read_h5ad(path, backed="r")
    o = a.obs
    base = (o.time == 24) & o.cell_line.isin(spec["contexts"]) & o.replicate.notna()
    missing = sorted(set(spec["perturbations"]) - set(o.perturbation.astype(str)))
    if missing:
        raise SystemExit(f"perturbations not in the input: {missing}")
    ctl = base & (o.perturbation == "control")
    trt = base & o.perturbation.isin(spec["perturbations"]) & (o.dose_value == 10000)
    pick = []
    for (ctx, rep), idx in o[ctl].groupby(["cell_line", "replicate"], observed=True).groups.items():
        pick.append(draw(rng, np.asarray(idx), spec["n_control"]))
    for (ctx, rep, pert), idx in o[trt].groupby(["cell_line", "replicate", "perturbation"], observed=True).groups.items():
        pick.append(draw(rng, np.asarray(idx), spec["n_treated"]))
    a.file.close()
    names = np.concatenate(pick)
    sub = read_rows(path, names)
    obs = pd.DataFrame({"context": sub.obs.cell_line.astype(str).to_numpy(), "perturbation": sub.obs.perturbation.astype(str).str.strip().to_numpy(),
                        "replicate": sub.obs.replicate.astype(str).to_numpy()}, index=sub.obs_names)
    x = sub.X.tocsr().astype(np.float64)
    if not np.array_equal(x.data, np.round(x.data)):
        raise SystemExit("sci-Plex 3 input is not raw counts")
    return assemble("sciplex3_toy", spec, obs, x, np.asarray(sub.var_names), path)


def build_op3(spec: dict, path: Path, rng: np.random.Generator) -> ad.AnnData:
    a = ad.read_h5ad(path, backed="r")
    o = a.obs
    dmso = o.sm_name == "Dimethyl Sulfoxide"
    base = o.cell_type.isin(spec["contexts"]) & o.donor_id.isin(spec["units"])
    trt_all = base & ~dmso & ~o.control.astype(bool)  # the two positive-control compounds are not used
    cnt = o[trt_all].groupby(["sm_name", "cell_type", "donor_id"], observed=True).size().unstack(["cell_type", "donor_id"])
    full = cnt.dropna()
    mn = full.min(axis=1)
    mn = mn[mn >= spec["min_cells"]].sort_values(ascending=False, kind="stable")
    drugs = sorted(mn.index[: spec["n_drugs"]])
    trt = trt_all & o.sm_name.isin(drugs)
    pick = []
    for _, idx in o[base & dmso].groupby(["cell_type", "donor_id"], observed=True).groups.items():
        pick.append(draw(rng, np.asarray(idx), spec["n_control"]))
    for _, idx in o[trt].groupby(["sm_name", "cell_type", "donor_id"], observed=True).groups.items():
        pick.append(draw(rng, np.asarray(idx), spec["n_treated"]))
    a.file.close()
    names = np.concatenate(pick)
    sub = read_rows(path, names)
    so = sub.obs
    x = sub.X.tocsr().astype(np.float64)
    x.data = np.expm1(x.data)
    smallest = np.array([x.data[x.indptr[i]:x.indptr[i + 1]].min() if x.indptr[i + 1] > x.indptr[i] else 1.0 for i in range(x.shape[0])])
    counts = (sp.diags(1.0 / smallest) @ x).tocsr()
    ok = np.zeros(counts.shape[0], bool)
    for i in range(counts.shape[0]):
        row = counts.data[counts.indptr[i]:counts.indptr[i + 1]]
        ok[i] = len(row) > 0 and np.abs(row - np.round(row)).max() < 1e-3
    if not ok.all():
        print(f"op3_toy: dropped {int((~ok).sum())} cells whose counts could not be recovered")
    counts = counts[ok]
    counts.data = np.round(counts.data)
    obs = pd.DataFrame({"context": so.cell_type.astype(str).to_numpy()[ok],
                        "perturbation": np.where(so.sm_name.astype(str) == "Dimethyl Sulfoxide", CONTROL, so.sm_name.astype(str))[ok],
                        "replicate": so.donor_id.astype(str).to_numpy()[ok]}, index=sub.obs_names[ok])
    spec = dict(spec, drugs=drugs)
    out = assemble("op3_toy", spec, obs, counts.tocsr(), np.asarray(sub.var_names), path)
    out.uns["purbt_toy_provenance"]["perturbations"] = ", ".join(drugs)
    return out


BUILDERS = {"sciplex3_toy": build_sciplex3, "op3_toy": build_op3}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input-dir", required=True, type=Path, help="folder with the upstream h5ad files")
    ap.add_argument("--output-dir", required=True, type=Path, help="folder that receives the toy files and toy_manifest.json")
    ap.add_argument("--only", nargs="*", choices=sorted(SPECS), help="build only these toys")
    a = ap.parse_args(argv)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name in a.only or sorted(SPECS):
        spec = SPECS[name]
        rng = np.random.default_rng(SEED)
        adata = BUILDERS[name](spec, a.input_dir / spec["input"], rng)
        path = a.output_dir / f"{name}.h5ad"
        adata.write_h5ad(path, compression="gzip")
        manifest[name] = {"file": path.name, "cells": int(adata.n_obs), "genes": int(adata.n_vars), "bytes": path.stat().st_size,
                          "sha256": sha256(path), "title": spec["title"], "source": spec["source"], "doi": spec["doi"],
                          "license": spec["license"], "license_url": spec["license_url"], "regime": spec["regime"],
                          "context_col": "context", "perturbation_col": "perturbation", "replicate_col": "replicate",
                          "control_label": CONTROL, "perturbations": sorted(set(adata.obs.perturbation.astype(str)) - {CONTROL}),
                          "subsampling_seed": SEED}
        print(f"{name}: {adata.n_obs} cells x {adata.n_vars} genes, {path.stat().st_size / 1e6:.2f} MB")
    mpath = a.output_dir / "toy_manifest.json"
    if mpath.exists() and a.only:
        manifest = {**json.loads(mpath.read_text()), **manifest}
    mpath.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
