# Changelog

## 0.2.0 (2026-12-11)

Effect-size strata are no longer circular by default, and the documentation uses the terms of the manuscript in preparation. The
outputs of `audit_from_adata`, `audit_card`, `downsample_curve` and `grid_2d_audit` are unchanged (`tests/test_equivalence_v010.py`
passes against the stored 0.1.0 outputs without edits).

* `effect_size_strata` takes `effect_source=` (keyword only). The default, `"out-of-context"`, measures a record's effect as the norm
  of the perturbation's mean response in all other contexts averaged over the scored and the replicate unit
  (`norm((neg + mu_score) / 2)`), which uses no cell of the record's own context. Records without a finite effect are left out before
  the strata are formed (their `stratum` is missing in `records`). It needs several contexts and raises `ValueError` with
  `negative_control="other-perturbations"`. `effect_source="replicate"` keeps the replicate-side norm of 0.1.x, which shares the
  replicate control with every gap. Any other value raises `ValueError`. **Behavior change:** the default strata differ from 0.1.x;
  pass `effect_source="replicate"` to reproduce them.
* Command line: `purbt-audit grid --strata` takes `--effect-source {out-of-context,replicate}` (default `out-of-context`).
* Terminology: Context-Shift Decomposition (CSD, `E = R + N + T`) with the readouts control-noise share `N/E` and reproducible shift
  bound `R/E` (plus `N_samp/E` and `N_excess/E`); unseen-context perturbation benchmarks; the four pre-ranking checks (positive control
  ceiling, cell depth and detection power, control interpolation, context shifts and CSD). LS is the line-specific score (the README
  called it the line-shift score). Function, parameter and column names are unchanged.
* Documentation: the README explains why to audit a benchmark before ranking models (same-sample ceiling distortion, control-driven
  context shifts, summary-scale and cell-depth sensitivity), gives installation routes, four runnable Python examples and a
  subcommand reference, and summarizes a ten-item pre-ranking reporting checklist. The new `docs/CONCEPTS_AND_CHECKLIST.md` defines
  the two-anchor calibration, LS and centered LS, the Context-Shift Decomposition and the design grid, and gives interpretation rules
  and table pointers for each checklist item. No code changed.

## 0.1.1 (2026-12-08)

Faster and leaner on large inputs; the numbers do not change. Every output of 0.1.0 is reproduced (on the bundled toy datasets,
float32, float64 and dense inputs, capped parts, the seeded split, batches, one context and the design grids the sums are bit for
bit the same, as the summation order is kept; `tests/test_equivalence_v010.py` checks the stored 0.1.0 outputs within
`rtol=1e-10, atol=1e-12`). No formula, threshold, default or random stream changed.

* Group sums without indicator matrices: `audit_from_adata` gathers the stored entries of the chosen cells and adds them per group
  and gene in increasing cell index (the order of the former sparse product), in passes of bounded size. `_Cells.sums` takes
  `need=` so that only the requested sums (`lin`, `log`, `log2`) are formed.
* Less memory: only the counts per 10,000 on the gene panel and their `log1p` values (sharing one index) are kept; the squared
  `log1p` values are formed while summing. `select_genes` stops once the panel is chosen.
* Fewer passes: the truth half of every treated group is summed once per audit (it does not depend on the replicate unit), so its
  DEG weights are computed once per context and unit; the half-cell and replicate parts of all contexts are summed in one pass per
  ordered pair of units.
* The per-record arrays are allocated once at their final size and filled pair by pair, instead of joined at the end (which held
  two copies).
* Designs normalize once: `downsample_curve` and `grid_2d_audit` build the normalized cells once and redraw only the seeded cell
  orders for each run, the same orders a fresh `audit_from_adata` with that seed draws.

## 0.1.0 (2026-12-06)

Initial release.

* `purbt_audit.audit`: array audit, raw-count AnnData audit (every ordered pair of replicate units), four-flag audit card, `.npz` bundles.
* `purbt_audit.metrics`, `inference`, `shift`: fold changes, DEG weights, WMSE, NIR, LS and centered LS, Dynamic Range Fraction,
  cluster bootstraps, jackknife, inflation verdict, paired contrasts, shift energy decomposition.
* `purbt_audit.design`: downsampling curves, `(m, n_ctrl)` grid audit with design thresholds, effect-size strata.
* `purbt_audit.probes`: closed-form probes (line template, per-drug ridge, per-task ridge, reduced rank) and cross-validated evaluation.
* Command line `purbt-audit` with `h5ad`, `bundle`, `demo` and `grid`.
* Two bundled CC BY 4.0 toy datasets (sci-Plex 3 and OP3 subsets), see `DATA_LICENSES.md`.
* Unified default seed 123456; all stochastic functions take an explicit seed.
