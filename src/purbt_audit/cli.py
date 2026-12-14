"""Command line interface: ``purbt-audit {h5ad,bundle,demo,grid}``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from purbt_audit import __version__
from purbt_audit.params import DEFAULT_SEED, AuditParams, DesignGridParams


def _add_params(ap: argparse.ArgumentParser, draws: int = 2000) -> None:
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--draws", type=int, default=draws, help="bootstrap draws")
    ap.add_argument("--min-cells", type=int, default=30)
    ap.add_argument("--n-genes", type=int, default=2000, help="genes kept")
    ap.add_argument("--pseudocount", type=float, default=0.1,
                    help="pseudocount of the log2 fold change; a negative value selects half the median positive control mean")
    ap.add_argument("--gene-selection", choices=["hvg", "variance"], default="hvg")
    ap.add_argument("--negative-control", choices=["other-contexts", "other-perturbations"], default="other-contexts",
                    help="other-contexts: mean response of the perturbation in the other contexts; other-perturbations: "
                    "leave-one-out mean of the other perturbations of the unit (one context; no shift decomposition)")
    ap.add_argument("--split", choices=["barcode", "seeded"], default="barcode")


def _audit_params(a, **extra) -> AuditParams:
    return AuditParams(seed=a.seed, bootstrap_draws=a.draws, min_cells=a.min_cells, n_hvg=a.n_genes,
                       pseudocount=None if a.pseudocount < 0 else a.pseudocount, gene_selection=a.gene_selection,
                       negative_control=a.negative_control, split=a.split, **extra)


def _columns(ap: argparse.ArgumentParser, required: bool) -> None:
    ap.add_argument("--context-col", required=required, help="obs column: cell line, cell type or other context")
    ap.add_argument("--pert-col", required=required, help="obs column: perturbation")
    ap.add_argument("--control-label", required=required, help="value of the perturbation column that marks control cells")
    ap.add_argument("--rep-col", required=required, help="obs column: replicate unit (plate, donor, batch); at least two levels")
    ap.add_argument("--batch-col", default=None, help="obs column: batch whose control cells match each treated group")


def _print_tables(tables: dict[str, pd.DataFrame], names=("audit_card", "drf", "decomposition")) -> None:
    for name in names:
        if name in tables:
            print(f"== {name}\n{tables[name].round(3).to_string(index=False)}")


def _fail(ap, e: Exception):
    ap.error(str(e))


def cmd_h5ad(a, ap) -> int:
    import anndata as ad

    from purbt_audit.audit import audit_from_adata, write_tables
    genes = None
    if a.genes_file:
        gf = pd.read_csv(a.genes_file)
        genes = gf["gene"].astype(str).tolist() if "gene" in gf else [str(x) for x in pd.read_csv(a.genes_file, header=None)[0]]
    try:
        tables = audit_from_adata(ad.read_h5ad(a.input), a.context_col, a.pert_col, a.control_label, a.rep_col,
                                  params=_audit_params(a), batch_col=a.batch_col, genes=genes)
    except ValueError as e:
        _fail(ap, e)
    write_tables(tables, a.out)
    _print_tables(tables)
    return 0


def cmd_bundle(a, ap) -> int:
    from purbt_audit.audit import audit_bundle, load_bundle, write_tables
    try:
        tables = audit_bundle(load_bundle(a.bundle), pd.read_csv(a.records), _audit_params(a))
    except ValueError as e:
        _fail(ap, e)
    write_tables(tables, a.out)
    _print_tables(tables, tuple(tables))
    return 0


def cmd_demo(a, ap) -> int:
    from purbt_audit.audit import audit_from_adata, write_tables
    from purbt_audit.datasets import list_toy_datasets, load_toy_adata, toy_columns, toy_info
    names = a.dataset or list_toy_datasets()
    for name in names:
        try:
            info = toy_info(name)
        except KeyError as e:
            ap.error(str(e))
        adata = load_toy_adata(name)
        print(f"# {name}: {info['title']} ({adata.n_obs} cells x {adata.n_vars} genes, {info['license']})")
        tables = audit_from_adata(adata, *toy_columns(name), params=AuditParams(seed=a.seed, bootstrap_draws=a.draws, min_cells=30, n_hvg=a.n_genes))
        write_tables(tables, Path(a.out) / name)
        card = tables["audit_card"]
        print(card[["flag", "value", "status", "note"]].round(3).to_string(index=False))
        print()
    print(f"tables written under {a.out}")
    return 0


def cmd_grid(a, ap) -> int:
    import anndata as ad

    from purbt_audit.datasets import load_toy_adata, toy_columns
    from purbt_audit.design import effect_size_strata, grid_2d_audit, grid_thresholds
    if a.dataset:
        adata, cols = load_toy_adata(a.dataset), toy_columns(a.dataset)
    else:
        if not (a.input and a.context_col and a.pert_col and a.control_label and a.rep_col):
            ap.error("give --dataset NAME or --input with --context-col, --pert-col, --control-label and --rep-col")
        adata, cols = ad.read_h5ad(a.input), (a.context_col, a.pert_col, a.control_label, a.rep_col)
    ctrl = tuple(None if x == 0 else x for x in a.control_sizes) if a.control_sizes else (None,)
    grid = DesignGridParams(part_sizes=tuple(a.part_sizes), control_sizes=ctrl, n_seeds=a.seeds, seed=a.seed, bootstrap_draws=a.draws)
    params = _audit_params(a)
    try:
        table = grid_2d_audit(adata, *cols, grid=grid, params=params, batch_col=a.batch_col)
        if table.empty:
            ap.error("no grid point has a record; use larger part sizes or lower --min-cells")
        rules = grid_thresholds(table, grid)
        strata = (effect_size_strata(adata, *cols, grid=grid, params=params, batch_col=a.batch_col, effect_source=a.effect_source)
                  if a.strata else None)
    except ValueError as e:
        _fail(ap, e)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "grid_2d.tsv", sep="\t", index=False, float_format="%.4g")
    rules.to_csv(out / "grid_thresholds.tsv", sep="\t", index=False)
    show = ["m", "n_ctrl", "seeds", "records", "gap_interp_wmse_mean", "gap_interp_wmse_hi95", "gap_interp_nir_hi95", "zero_sig_half_mean", "N_samp_over_E_pooled"]
    print(f"== grid_2d\n{table[[c for c in show if c in table]].round(3).to_string(index=False)}")
    if strata is not None:
        strata["strata"].to_csv(out / "effect_strata.tsv", sep="\t", index=False, float_format="%.4g")
        print(f"== effect_strata\n{strata['strata'].round(3).to_string(index=False)}")
        print(strata["reading"].to_string(index=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="purbt-audit", description="Audit of unseen-context perturbation benchmarks: controls, cell numbers, metrics and "
                                 "context shifts.")
    ap.add_argument("--version", action="version", version=f"purbt-audit {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    h = sub.add_parser("h5ad", help="audit a raw-count .h5ad")
    h.add_argument("--input", required=True)
    _columns(h, True)
    h.add_argument("--out", default="purbt_audit")
    h.add_argument("--genes-file", default=None, help="text file, one gene per line (or a CSV with a 'gene' column): use these genes")
    _add_params(h)
    h.set_defaults(func=cmd_h5ad)

    b = sub.add_parser("bundle", help="audit arrays prepared elsewhere (an .npz bundle and a records CSV)")
    b.add_argument("bundle", help=".npz with truth, neg and optionally mu_score, half, rep, weights, padj_half, padj_rep; "
                   "optional resid_a, resid_b, dmso_a, dmso_b for the shift decomposition")
    b.add_argument("records", help="CSV with context, compound and optionally n_cells, n_cells_rep, n_dmso")
    b.add_argument("--out", default="purbt_audit")
    _add_params(b, draws=10_000)
    b.set_defaults(func=cmd_bundle)

    d = sub.add_parser("demo", help="audit the bundled toy datasets (a few seconds)")
    d.add_argument("--out", default="purbt_audit_demo")
    d.add_argument("--dataset", nargs="*", help="toy names (default: all)")
    d.add_argument("--seed", type=int, default=DEFAULT_SEED)
    d.add_argument("--draws", type=int, default=2000)
    d.add_argument("--n-genes", type=int, default=2000)
    d.set_defaults(func=cmd_demo)

    g = sub.add_parser("grid", help="cell-number grid, design thresholds and effect-size strata")
    g.add_argument("--dataset", default=None, help="a bundled toy name instead of --input")
    g.add_argument("--input", default=None)
    _columns(g, False)
    g.add_argument("--out", default="purbt_grid")
    g.add_argument("--part-sizes", type=int, nargs="+", default=[16, 32, 64, 128], help="cells per scored part")
    g.add_argument("--control-sizes", type=int, nargs="*", default=None, help="control cells (0 for all)")
    g.add_argument("--seeds", type=int, default=3, help="repeated draws per grid point")
    g.add_argument("--strata", action="store_true", help="also stratify by effect size")
    g.add_argument("--effect-source", choices=["out-of-context", "replicate"], default="out-of-context",
                   help="effect size of the strata: out-of-context (mean response in the other contexts, not circular) or "
                   "replicate (replicate-side norm of 0.1.x)")
    _add_params(g, draws=1000)
    g.set_defaults(func=cmd_grid)
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    return a.func(a, ap)


if __name__ == "__main__":
    raise SystemExit(main())
