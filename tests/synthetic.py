"""Deterministic synthetic fixtures shared by the tests (no files, no network)."""
import numpy as np
import pandas as pd


def arrays(seed: int = 5):
    rng = np.random.default_rng(seed)
    g = 40
    x, y = rng.normal(size=(30, g)), rng.normal(size=(30, g))
    w = np.abs(rng.normal(size=(30, g)))
    w /= w.sum(1, keepdims=True)
    return {"x": x, "y": y, "w": w, "p": rng.uniform(size=(30, g)), "by": [np.arange(0, 10), np.arange(10, 22), np.arange(22, 30)]}


def counts_summary(seed: int = 5):
    rng = np.random.default_rng(seed + 1)
    cnt = rng.poisson(2, size=(300, 200)).astype(float)
    return 300, cnt.sum(0), (cnt**2).sum(0), (cnt > 0).sum(0)


def bootstrap_inputs(seed: int = 5):
    rng = np.random.default_rng(seed + 2)
    return rng.normal(size=(60, 3)), np.repeat(np.arange(12), 5), np.tile(np.arange(5), 12)


def shift_inputs(seed: int = 5):
    rng = np.random.default_rng(seed + 3)
    g = 40
    ctx = np.repeat(np.array(list("abcde")), 6)
    return [rng.normal(size=(30, g)) for _ in range(6)], ctx


def probe_inputs(seed: int = 5):
    rng = np.random.default_rng(seed + 4)
    n, t, g = 14, 6, 40
    z = rng.normal(size=(n, g))
    mask = rng.uniform(size=(n, t)) < 0.8
    mask[:, 0] = True
    r = rng.normal(size=(n, t, g)) * mask[:, :, None]
    return z, r, mask, rng.normal(size=(4, g)), rng.normal(size=(n, 8)), rng.normal(size=(4, 8))


def audit_arrays(seed: int = 5):
    rng = np.random.default_rng(seed + 5)
    n, g = 120, 30
    truth = rng.normal(size=(n, g))
    out = {"truth": truth, "neg": rng.normal(size=(n, g)) * 0.5, "half": truth + rng.normal(size=(n, g)) * 0.3,
           "rep": truth + rng.normal(size=(n, g)) * 0.8, "padj_half": rng.uniform(size=(n, g)), "padj_rep": rng.uniform(size=(n, g))}
    w = np.abs(rng.normal(size=(n, g)))
    out["weights"] = w / w.sum(1, keepdims=True)
    records = pd.DataFrame({"context": np.repeat([f"c{i}" for i in range(12)], 10), "compound": np.tile([f"d{i}" for i in range(10)], 12),
                            "n_cells": 50, "n_cells_rep": 50, "n_dmso": 100})
    return out, records


def simulated_adata(n_contexts: int = 3, n_units: int = 2, n_perts: int = 4, n_cells: int = 70, n_genes: int = 120, seed: int = 11,
                    shuffle: bool = False):
    """Raw-count AnnData with context baselines, perturbation effects and a unit-specific control shift."""
    import anndata as ad
    import scipy.sparse as sp
    rng = np.random.default_rng(seed)
    base = rng.gamma(2.0, 1.0, size=n_genes) + 0.2
    ctx_eff = {f"ctx{c}": rng.normal(0, 0.4, n_genes) for c in range(n_contexts)}
    pert_eff = {f"p{k}": np.where(rng.uniform(size=n_genes) < 0.3, rng.normal(0, 1.0, n_genes), 0.0) for k in range(n_perts)}
    unit_eff = {f"u{u}": rng.normal(0, 0.15, n_genes) for u in range(n_units)}
    rows, obs = [], []
    for c in ctx_eff:
        for u in unit_eff:
            for p in ["control", *pert_eff]:
                mu = base * np.exp(ctx_eff[c] + unit_eff[u] + (0 if p == "control" else pert_eff[p]))
                n = 120 if p == "control" else n_cells
                rows.append(rng.poisson(mu * 3, size=(n, n_genes)))
                obs += [(c, p, u)] * n
    x = np.vstack(rows)
    df = pd.DataFrame(obs, columns=["context", "perturbation", "replicate"])
    df.index = [f"cell{i:05d}" for i in range(len(df))]
    a = ad.AnnData(X=sp.csr_matrix(x.astype(np.float32)), obs=df, var=pd.DataFrame(index=[f"g{i}" for i in range(n_genes)]))
    if shuffle:
        a = a[np.random.default_rng(3).permutation(a.n_obs)].copy()
    return a
