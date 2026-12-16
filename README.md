# purbt-audit

**A pre-ranking audit toolkit for unseen-context single-cell perturbation benchmarks.**

`purbt-audit` checks the yardstick before the models. Given a single-cell perturbation dataset with replicate units (plates, donors,
batches), it measures how much the positive control, the control cells, the metric and the cell numbers shape the score that a model
ranking would later rest on. It returns a four-flag audit card and the tables behind it, so that a benchmark can report these properties
next to its leaderboard.

* Repository: <https://github.com/zqzneptune/Purbt-Audit>
* Technical digest (December 16, 2026): <https://zqzneptune.github.io/cases/purbt-audit/>
* License: MIT for the code ([`LICENSE`](LICENSE)); the bundled toy data keep their upstream CC BY 4.0 licenses ([`DATA_LICENSES.md`](DATA_LICENSES.md))
* Python 3.11 or newer; depends on numpy, scipy, pandas and anndata
* Full specification: [`docs/CONCEPTS_AND_CHECKLIST.md`](docs/CONCEPTS_AND_CHECKLIST.md)

![Audit design, positive-control ceiling inflation, and the replicate-plate LS paradox](docs/assets/figure1_overview.png)
*Overview of the pre-ranking audit design comparing same-sample half-cell controls against independent biological replicates. For a concise walkthrough of findings across six multi-context perturbation atlases, read the [technical digest](https://zqzneptune.github.io/cases/purbt-audit/).*

## Contents

* [Why audit a benchmark before ranking models?](#why-audit-a-benchmark-before-ranking-models)
* [Core concepts](#core-concepts)
* [Installation](#installation)
* [Quickstart](#quickstart)
* [Python API examples](#python-api-examples)
* [Command line](#command-line)
* [Ten-item pre-ranking reporting checklist](#ten-item-pre-ranking-reporting-checklist)
* [The four-flag audit card](#the-four-flag-audit-card)
* [Module reference](#module-reference)
* [Bundled toy datasets](#bundled-toy-datasets), [Development](#development), [Citation](#citation)

## Why audit a benchmark before ranking models?

An **unseen-context** benchmark asks a model to predict the transcriptional response to a perturbation it has seen during training, in a
context it has not seen: a held-out cell line, primary cell type or donor. This is a different task from **unseen-perturbation**
prediction, where the context is fixed and the perturbation is new. In the unseen-context setting much of the response is often shared
across contexts, and the part that is specific to the held-out context is small and noisy. A score that looks like progress can then come
from the way the benchmark is built rather than from the model.

`purbt-audit` diagnoses three failure modes of this kind.

1. **Same-sample ceiling distortion.** Calibrated metrics place a model between a negative control (a floor) and a positive control (a
   ceiling). A common positive control is a *half-cell* split: half of the cells of a condition form the truth and the other half form
   the "ideal prediction". Both halves share the well, plate and control fluctuations of the same sample, so when there are enough cells
   to detect the response, the half-cell ceiling sits higher than any prediction from independent material can reach. When there are too
   few cells, gene-wise shrinkage toward the negative control (interpolation by adjusted p value) pulls the ceiling down onto the floor,
   and the calibrated range collapses. Either way, the ceiling describes the sample split, not attainable accuracy. The audit compares it
   with an independent biological replicate.
2. **Control-driven context shifts.** Each perturbation in a context is expressed as a fold change against that context's shared
   control pool. Any sampling error or drift of that pool is broadcast to every perturbation of the context as the same offset. An
   uncentered line-specific score (LS) rewards a prediction that reproduces such a per-context offset, even though the offset carries no
   information about the perturbation and may not reproduce on another plate or donor.
3. **Summary-scale and cell-depth sensitivity.** A pseudobulk fold change can be formed as the log of mean expression or as the mean of
   log expression, and models that output single cells are scored after one of these aggregations. The two scales can disagree enough to
   change a ranking. Likewise, the number of treated and control cells per condition sets the noise of the truth, the controls and the
   ceiling, and can move scores independently of model quality.

The audit quantifies each of these on your data and reports them as tables. It describes the benchmark; it does not rank models.

## Core concepts

A short overview; definitions, formulas and interpretation rules are in [`docs/CONCEPTS_AND_CHECKLIST.md`](docs/CONCEPTS_AND_CHECKLIST.md).

* **Record, unit, truth.** A record is one perturbation in one context. A unit is a replicate level (plate, donor, batch). For every
  ordered pair of units `(s, r)` the truth is half of the cells of unit `s`.
* **Two-anchor calibration and DRF.** Every score is placed between two anchors: the negative control (the mean response of the same
  perturbation in the other contexts; a zero prediction for LS) and a perfect score. The **Dynamic Range Fraction** `DRF` is the fraction
  of that range a candidate covers, clipped to `[-1, 1]`. The audit computes DRF for a half-cell positive control and for an independent
  replicate, with and without interpolation, on four metrics: weighted mean squared error (`WMSE`), the fraction of other records that a
  prediction beats (`NIR`), `LS` and `ls_centered`.
* **LS and centered LS.** `LS` is the correlation between the prediction's and the truth's deviation from the negative control.
  `ls_centered` subtracts each context's mean deviation first, so a prediction that only reproduces the per-context offset scores 0.
  The **offset share** is the share of the squared truth residual that is a per-context mean; `ls_minus_ls_centered` is how much of a
  score that offset accounts for.
* **Context-Shift Decomposition (CSD).** A context shift is the mean residual (truth minus negative control) over the records of a
  context. Across two units its energy splits exactly as **`E = R + N + T`**: `R` reproduces across units, `N` moves with the control
  term of the shift, and `T` is the remaining unit-specific treated variation. With control half-splits `N = N_samp + N_excess`
  (finite-cell sampling of the controls, and control drift beyond sampling). The two readouts are the **control-noise share `N/E`** and
  the **reproducible shift bound `R/E`**, the most of the shift that a prediction from the context alone could recover.

![Context-Shift Decomposition across multi-context perturbation datasets](docs/assets/figure3_csd.png)
*Exact Context-Shift Decomposition (`E = R + N + T`) partitioning per-context offsets into reproducible signal (`R`), control-pool noise (`N`), and treated variation (`T`). See the [technical digest](https://zqzneptune.github.io/cases/purbt-audit/) for the full cross-modal summary.*

## Installation

```bash
pip install purbt-audit                                                # from PyPI, once released there
pip install "git+https://github.com/zqzneptune/Purbt-Audit.git"        # latest version from GitHub
git clone https://github.com/zqzneptune/Purbt-Audit && cd Purbt-Audit
pip install -e ".[dev]"                                                # editable, with pytest, ruff, build and twine
```

Requires Python 3.11 or newer. Core dependencies: `numpy>=1.26`, `scipy>=1.11`, `pandas>=2.1`, `anndata>=0.10`. The command line entry
point `purbt-audit` is installed with the package.

## Quickstart

### Ten-second demo

```bash
purbt-audit demo --out purbt_audit_demo
```

The command audits the two bundled toy datasets (a sci-Plex 3 subset and an OP3 subset, a few thousand cells each) in about a second and
writes the tables and `audit_card.tsv` / `audit_card.json` for each. Output on the bundled data (bootstrap draws 2000, seed 123456):

```text
# op3_toy: OP3 PBMC (B, myeloid and T cells; donors 1 and 2; 24 h) (3060 cells x 400 genes, CC-BY-4.0)
                            flag  value status                                                                     note
      positive_control_inflation  0.119     no                             gaps are not inflation for both WMSE and NIR
low_power_interpolation_collapse  0.806    yes interpolated control falls back to the negative control for such records
     context_shift_contamination  0.382    yes                                                               N/E = 0.40
       summary_scale_sensitivity  0.530    yes                         the yardstick's LFC depends on the summary scale

# sciplex3_toy: sci-Plex 3 (A549, K562, MCF7; two replicates; 24 h; 10 uM) (2700 cells x 400 genes, CC-BY-4.0)
                            flag  value status                                                                     note
      positive_control_inflation -0.001     no                             gaps are not inflation for both WMSE and NIR
low_power_interpolation_collapse  0.944    yes interpolated control falls back to the negative control for such records
     context_shift_contamination  0.458    yes                                     mostly control noise (N/E above 0.5)
       summary_scale_sensitivity  0.448    yes                         the yardstick's LFC depends on the summary scale
```

The toys are deliberately small (a few dozen cells per condition), so the flags describe the toys, not the studies they come from. Read
the sci-Plex 3 card as a whole: the shift is large and mostly control noise, the fold change depends on the summary scale, and the
interpolated controls have collapsed onto the negative control, which is why the interpolated inflation gap is near zero (the plain gap
in the `drf` table is not).

### Your own data

```bash
purbt-audit h5ad --input data.h5ad --context-col cell_line --pert-col drug --control-label DMSO --rep-col plate --out my_audit
```

`X` must hold raw integer counts. The replicate column needs at least two levels.

## Python API examples

The examples below run as written, on the bundled toy data (Examples 1 and 3) or on small simulated arrays (Examples 2 and 4).

### Example 1: end-to-end audit from a raw-count AnnData

```python
import purbt_audit as pa

adata = pa.load_toy_adata("sciplex3_toy")              # or anndata.read_h5ad("your_counts.h5ad")
cols = pa.toy_columns("sciplex3_toy")                   # (context_col, pert_col, control_label, rep_col)
params = pa.AuditParams(bootstrap_draws=2000)           # seed 123456, inflation_threshold 0.05, min_cells 30, pseudocount 0.1
tables = pa.audit_from_adata(adata, *cols, params=params)

print(tables["audit_card"][["flag", "value", "status", "note"]])

drf = tables["drf"]                                     # DRF per metric and control, with 95% cluster-bootstrap intervals
print(drf[drf.quantity == "drf_gap"][["metric", "control", "mean", "lo95", "hi95", "reading"]])

cells = tables["cells"].set_index("item")               # cell numbers and detection power
print(cells.loc[["n_cells", "n_dmso", "half_records_zero_significant_genes"]])

shift = tables["shift"]                                 # offset share, LS, centered LS
print(shift[shift.item == "ls_minus_ls_centered"])

dec = tables["decomposition"]                           # Context-Shift Decomposition, per context and pooled
pooled = dec.set_index("context").loc["pooled"]
print(f"N/E = {pooled.N_share:.2f}  R/E = {pooled.R_share:.2f}  "
      f"N_samp/E = {pooled.N_samp_share:.2f}  N_excess/E = {pooled.N_excess_share:.2f}")

pa.write_tables(tables, "sciplex3_audit")              # one TSV per table, audit_card.json, audit.json
```

### Example 2: auditing precomputed pseudobulk arrays

If your pipeline already produces pseudobulk log2 fold changes, pass them as `(records, genes)` arrays. The arrays below are simulated
only to make the example runnable; in practice they come from your own pipeline.

```python
import numpy as np
import pandas as pd
import purbt_audit as pa

rng = np.random.default_rng(0)
contexts, drugs, n_genes = [f"line{i}" for i in range(6)], [f"drug{j}" for j in range(10)], 200
records = pd.DataFrame([(c, d) for c in contexts for d in drugs], columns=["context", "compound"])
ci = records.context.map({c: i for i, c in enumerate(contexts)}).to_numpy()
di = records.compound.map({d: j for j, d in enumerate(drugs)}).to_numpy()

shared = rng.normal(0, 1.0, (len(drugs), n_genes))          # response shared across contexts
specific = rng.normal(0, 0.3, (len(records), n_genes))      # context-specific response
ctrl = rng.normal(0, 0.2, (2, len(contexts), n_genes))      # control-pool error on units a and b, one per context
noise = lambda: rng.normal(0, 0.4, (len(records), n_genes))

truth = shared[di] + specific - ctrl[0][ci] + noise()       # scored half on unit a
half = shared[di] + specific - ctrl[0][ci] + noise()        # other half of the same cells: shares unit a's control
rep = shared[di] + specific - ctrl[1][ci] + noise()         # independent replicate on unit b
neg = shared[di] + rng.normal(0, 0.1, (len(records), n_genes))   # negative control: mean in the other contexts
padj = rng.uniform(0, 1, (len(records), n_genes)) ** 4      # gene-wise adjusted p values of the controls' own cells

tables = pa.audit(truth, neg, records, half=half, rep=rep, padj_half=padj, padj_rep=padj,
                  params=pa.AuditParams(bootstrap_draws=1000))
print(tables["drf"].query("quantity == 'drf_gap'")[["metric", "control", "mean", "lo95", "hi95", "reading"]])

# Context-Shift Decomposition from the residuals of two units and their control terms (residual = treated term - control term)
resid_a = truth - neg
resid_b = rep - neg
dec = pa.decompose_shift(resid_a, resid_b, ctrl[0][ci], ctrl[1][ci], records.context.to_numpy())
print(dec[["context", "E", "R", "N", "T", "R_share", "N_share"]].round(3))

# The same in one call, from a bundle dictionary (the content of an .npz file read with pa.load_bundle)
bundle = {"truth": truth, "neg": neg, "half": half, "rep": rep, "padj_half": padj, "padj_rep": padj,
          "resid_a": resid_a, "resid_b": resid_b, "dmso_a": ctrl[0][ci], "dmso_b": ctrl[1][ci]}
tables = pa.audit_bundle(bundle, records, params=pa.AuditParams(bootstrap_draws=1000))
print(pa.audit_card(tables)[["flag", "value", "status"]])
```

On arrays the summary-scale flag has no value (the check needs single cells), so its status reads `no`.

### Example 3: cell depth, the `(m, n_ctrl)` design grid and effect-size strata

```python
import purbt_audit as pa

adata = pa.load_toy_adata("sciplex3_toy")
cols = pa.toy_columns("sciplex3_toy")
# sizes chosen for the small toy; on real data use, e.g., part_sizes=(16, 32, 64, 128) and control_sizes=(None, 250, 1000)
grid = pa.DesignGridParams(part_sizes=(8, 16, 24), control_sizes=(None, 60), n_seeds=2, bootstrap_draws=500)

curve = pa.downsample_curve(adata, *cols, grid=grid)["curve"]     # audit quantities against cells per scored part
print(curve[["m", "gap_interp_wmse_mean", "zero_sig_half_mean", "N_samp_over_E_pooled"]])

table = pa.grid_2d_audit(adata, *cols, grid=grid)                 # one row per (m, n_ctrl) point
rules = pa.grid_thresholds(table, grid)                           # smallest design that meets each rule
print(rules[rules.rule == "safe_T1_T2_T3"])

strata = pa.effect_size_strata(adata, *cols, grid=grid)           # effect size measured out of context (default)
print(strata["strata"])
print(strata["reading"])
```

`effect_size_strata` measures a record's effect without any cell of its own context (the norm of the perturbation's mean response in the
other contexts), so the strata are not formed from the data the gaps are computed on. `effect_source="replicate"` gives the circular
replicate-side norm of 0.1.x, kept for comparison.

### Example 4: closed-form baseline probes

```python
import numpy as np
import purbt_audit as pa

rng = np.random.default_rng(1)
n_lines, n_drugs, n_genes, d = 12, 8, 60, 5
features = rng.normal(size=(n_lines, d))                          # per-line features, e.g. an embedding
loading = rng.normal(size=(d, n_drugs, n_genes)) * 0.2
truth = rng.normal(size=(n_drugs, n_genes))[None] + np.einsum("ld,dtg->ltg", features, loading)
truth += rng.normal(0, 0.3, truth.shape)                          # (lines, drugs, genes) log2 fold changes
mask = np.ones((n_lines, n_drugs), bool)                          # records present

for probe in ("drug_mean", "ridge"):
    out = pa.evaluate_probe_cv(truth, mask, features, probe=probe, params=pa.ProbeParams())   # leave one line out
    print(probe, out["summary"].round(3).to_dict("records"))
```

`probe` is one of `drug_mean`, `line_template`, `per_drug_ridge`, `ridge`. All fits are exact and penalties are chosen by exact
leave-one-line-out error. `out["records"]` has per-record WMSE, NIR, LS and centered LS, and `out["shift"]` the offset share of the truth
residual. A model that does not beat these probes on centered metrics has not shown context-specific skill.

## Command line

```text
purbt-audit h5ad    --input data.h5ad --context-col C --pert-col P --control-label L --rep-col R [--batch-col B] --out DIR
purbt-audit bundle  bundle.npz records.csv --out DIR
purbt-audit demo    [--dataset NAME ...] --out DIR
purbt-audit grid    (--dataset NAME | --input data.h5ad --context-col C ...) --part-sizes 16 32 64 --control-sizes 0 250 --seeds 3
                    [--strata [--effect-source out-of-context|replicate]] --out DIR
```

| Subcommand | What it does | Writes |
|---|---|---|
| `h5ad` | full audit of a raw-count `.h5ad` (every ordered pair of replicate units) | one TSV per table, `audit_card.tsv`, `audit_card.json`, `audit.json` |
| `bundle` | audit of precomputed arrays: an `.npz` with `truth`, `neg` and optionally `mu_score`, `half`, `rep`, `weights`, `padj_half`, `padj_rep`, `resid_a`, `resid_b`, `dmso_a`, `dmso_b`, plus a CSV with `context` and `compound` | the same tables |
| `demo` | audit of the bundled toy datasets | the same tables, one folder per toy |
| `grid` | `(m, n_ctrl)` design grid with design rules; `--strata` adds effect-size strata, `--effect-source` picks how the effect is measured | `grid_2d.tsv`, `grid_thresholds.tsv`, `effect_strata.tsv` |

Common options: `--seed` (123456), `--draws` (bootstrap draws), `--min-cells` (30), `--n-genes` (2000), `--pseudocount` (0.1),
`--gene-selection {hvg,variance}`, `--negative-control {other-contexts,other-perturbations}`, `--split {barcode,seeded}`. A control size
of `0` in `grid` means all control cells. Run `purbt-audit SUBCOMMAND --help` for the full list.

## Ten-item pre-ranking reporting checklist

Report these ten items for a benchmark before ranking any model on it. Each row says what to report and where `purbt-audit` provides it.
The detailed operational guidance, with interpretation rules and table and column pointers, is in
[`docs/CONCEPTS_AND_CHECKLIST.md`](docs/CONCEPTS_AND_CHECKLIST.md#ten-item-pre-ranking-reporting-checklist).

| Item | What to report before ranking | Handled by purbt-audit |
|---|---|---|
| 1. Positive control | Whether the ceiling is a half-cell split of the scored sample or an independent biological replicate, and the half-minus-replicate DRF gap | `drf` rows `half_minus_rep*`; flag `positive_control_inflation` |
| 2. Replicate independence | What the truth and the positive control share: wells, plates, layouts, control pools or donors | the replicate column defines the units; what they share is stated by the user |
| 3. Cell depth and detection power | Treated cells per scored part, control cells per context, and the share of records with no significant gene | `cells` table; `downsample_curve`, `grid_2d_audit`, `grid_thresholds` |
| 4. Control interpolation | Plain and shrunk (interpolated) scores side by side, and the shrinkage target | `drf` plain and `*_interp` rows; flag `low_power_interpolation_collapse` |
| 5. Negative control floor | Which floor anchors the scale: training-context mean, leave-one-out mean of other perturbations, or zero | `AuditParams.negative_control`; zero anchor for LS |
| 6. Context shifts and CSD | Uncentered LS, centered LS, offset share, `N/E`, `R/E`, and the score of a one-offset reference | `shift` and `decomposition` tables; flag `context_shift_contamination` |
| 7. Cell aggregation scale | For single-cell outputs, whether the fold change is log of mean or mean of logs, and how much the two agree | `scale_check` table; flag `summary_scale_sensitivity` |
| 8. Normalization and pseudocount | Library-size scaling, the pseudocount value, and whether conclusions hold when it changes | `AuditParams.pseudocount`; rerun at other values |
| 9. Statistical unit and uncertainty | Intervals that resample contexts and perturbations (two-way clusters), and estimates per replicate direction | `lo95`, `hi95`, `bootstrap` columns; `direction` in records |
| 10. Provenance | Which criteria were fixed before scoring and which diagnostics are exploratory | `AuditParams` thresholds are fixed conventions; `audit.json` keeps every table |

## The four-flag audit card

`audit_card` has the columns `flag`, `value`, `rule`, `status`, `note`. Thresholds are conventions of the tool and are parameters of
`AuditParams`; they are not findings.

| Flag | What it asks | `value` | Status `yes` when |
|---|---|---|---|
| `positive_control_inflation` | Does a half-cell positive control look better than a replicate? | mean half-minus-replicate DRF gap, interpolated WMSE | the interpolated gap is above the threshold for WMSE and NIR (`plain only`: only the plain gaps are) |
| `low_power_interpolation_collapse` | Do the controls have too few significant genes to interpolate? | share of records with no gene at adjusted p below `deg_alpha` in the half-cell control | share at least 0.5 |
| `context_shift_contamination` | Is the truth mostly a per-context offset? | share of the squared truth residual that is a context mean | share at least `offset_threshold` (0.10); the note reports `N/E` |
| `summary_scale_sensitivity` | Does the fold change depend on log of mean versus mean of logs? | median per-record Pearson correlation of the two | correlation below 0.9 |

With one context, use `negative_control="other-perturbations"`; the shift flag is then `not applicable`. The only inferential rule of
the audit is the inflation rule: a half-minus-replicate DRF gap whose 95% interval lies above `inflation_threshold` (0.05) is called
inflation. Everything else describes.

## Module reference

| Module | Contents |
|---|---|
| `params` | `AuditParams`, `DesignGridParams`, `ProbeParams` (frozen dataclasses), `DEFAULT_SEED` |
| `metrics` | `lfc`, `deg_one_vs_rest`, `deg_weights`, `seurat_hvg`, `select_hvg`, `bh`, `interpolate`, `wmse`, `nir`, `drf`, `line_mean`, `line_center`, `ls_score`, `ls_centered`, `rowcorr` |
| `inference` | `cluster_draws`, `cluster_bootstrap`, `interval`, `ratio_bootstrap`, `jackknife_ci`, `inflation_verdict`, `gain`, `verdict`, `paired_contrast_bootstrap`, `paired_contrasts` |
| `shift` | `offset_share`, `shift_energy`, `shift_energy_jackknife`, `decompose_shift` (Context-Shift Decomposition, `E = R + N + T`) |
| `audit` | `audit`, `audit_from_adata`, `audit_bundle`, `audit_card`, `load_bundle`, `select_genes`, `write_tables` |
| `design` | `downsample_curve`, `grid_2d_audit`, `grid_thresholds`, `effect_size_strata`, `effect_quartiles` |
| `probes` | `standardize`, `line_template`, `per_drug_ridge`, `ridge_per_task`, `reduced_rank_predict`, `derangement`, `evaluate_probe_cv` |
| `datasets` | `list_toy_datasets`, `load_toy_adata`, `get_toy_path`, `toy_info`, `toy_columns`, `verify_toy` |

Every name in the table is exported at package level (`import purbt_audit as pa`). Because `purbt_audit.audit` is both a module and a
function, `pa.audit(...)` is the function; import other members of that module explicitly, e.g. `from purbt_audit.audit import METRICS`.

Every function that draws random numbers takes `seed` (default `DEFAULT_SEED = 123456`) and builds its own `numpy.random.Generator`, so
results are reproducible.

## Bundled toy datasets

| Name | Source | Cells x genes | Size | License |
|---|---|---|---|---|
| `sciplex3_toy` | sci-Plex 3 (Srivatsan 2020) via scPerturb | 2700 x 400 | 0.49 MB | CC BY 4.0 |
| `op3_toy` | OP3 PBMC (Szalata 2024), GEO GSE279945 | 3060 x 400 | 0.82 MB | CC BY 4.0 |

Rebuild them from the public files with `python scripts/build_toy_datasets.py --input-dir DIR --output-dir DIR`. Details and sampling
rules are in `DATA_LICENSES.md`.

## Development

```bash
pip install -e ".[dev]"
pytest          # unit, golden-value, CLI, toy-data and sanitization tests
ruff check .
python -m build && twine check dist/*
```

## Citation

A manuscript describing the audit is in preparation. Until it is available, please cite the software release:

```text
Zhang Q. purbt-audit (version 0.2.0). https://github.com/zqzneptune/Purbt-Audit
```
