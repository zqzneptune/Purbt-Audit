# purbt-audit: concepts and the pre-ranking checklist

This guide explains what `purbt-audit` measures, how each quantity is defined, how to read it, and how the ten-item pre-ranking reporting
checklist maps onto the tables the package writes. It is self-contained; the [README](../README.md) has installation and runnable
examples.

Contents

1. [The setting: unseen-context benchmarks](#1-the-setting-unseen-context-benchmarks)
2. [Records, units and the three controls](#2-records-units-and-the-three-controls)
3. [Two-anchor calibration: metrics and DRF](#3-two-anchor-calibration-metrics-and-drf)
4. [Plain and interpolated controls](#4-plain-and-interpolated-controls)
5. [Context shifts, LS and centered LS](#5-context-shifts-ls-and-centered-ls)
6. [Context-Shift Decomposition (CSD)](#6-context-shift-decomposition-csd)
7. [Cell depth: downsampling and the (m, n_ctrl) design grid](#7-cell-depth-downsampling-and-the-m-n_ctrl-design-grid)
8. [Effect-size strata measured out of context](#8-effect-size-strata-measured-out-of-context)
9. [Uncertainty](#9-uncertainty)
10. [Ten-item pre-ranking reporting checklist](#ten-item-pre-ranking-reporting-checklist)
11. [Output tables at a glance](#output-tables-at-a-glance)

## 1. The setting: unseen-context benchmarks

In an unseen-context benchmark a model is trained on perturbations measured in some contexts (cell lines, primary cell types, donors)
and asked to predict the response to the same perturbations in a context held out of training. The quantity predicted here is a
population-averaged transcriptional change: a pseudobulk log2 fold change of the treated cells against the control cells of the same
context.

Two facts make this setting easy to over-read.

* **Most of the signal is shared.** The mean response of a perturbation across the training contexts is already a strong prediction for
  a new context. Progress means beating that mean on the part of the response that is specific to the new context.
* **The context-specific part is small, and it is measured against a shared control pool.** Every perturbation in a context is divided
  by the same control cells, so the noise of those cells enters every record of the context in the same way.

A benchmark score therefore depends on choices that have nothing to do with any model: which positive control sets the ceiling, how many
cells form the truth and the controls, how the fold change is summarized, and whether a metric rewards per-context offsets. The audit
measures these choices on the data before any model is scored.

## 2. Records, units and the three controls

* A **record** is one perturbation in one context.
* A **unit** is one level of the replicate column: a plate, a donor, a batch. The audit needs at least two.
* For every ordered pair of units `(s, r)` (the **direction** `s>r`) and every record present in both, the cells of the record on unit
  `s` are put in a seeded random order (by default the random keys are drawn by sorted barcode, `split="barcode"`, so the order of
  the file does not matter). The first half is the **truth**.

Three controls are scored against that truth:

| Control | Built from | What it represents |
|---|---|---|
| half-cell positive control (`half`) | the other half of the same cells on unit `s` | a ceiling that shares the sample, the well, the plate and the control pool with the truth |
| replicate positive control (`rep`) | cells of the same record on unit `r`, as many as the half-cell control has | a ceiling from independent material |
| negative control (`neg`) | the mean log2 fold change of the same perturbation in the other contexts (from the replicate side) | the floor: what is known without the held-out context |

Fold changes are formed on counts per 10,000 as `log2(mean_treated + eps) - log2(mean_control + eps)` with pseudocount `eps`
(`AuditParams.pseudocount`, default 0.1; `None` chooses half the median positive mean expression of the control groups). With one
context, use
`negative_control="other-perturbations"`: the floor is then the leave-one-out mean of the other perturbations of the same context and
unit, and the context-shift quantities do not apply.

Gene weights for `WMSE` come from a Welch t test of each treated condition against the other treated conditions of the same context
and unit, computed on the truth half: the absolute t values are min-max scaled, squared and normalized to sum to 1 per record, so that
the score emphasizes genes that respond in the truth.

## 3. Two-anchor calibration: metrics and DRF

Each prediction is scored per record with four metrics:

| Metric | Definition | Better |
|---|---|---|
| `WMSE` | `sum_g w_g (pred_g - truth_g)^2`, weights summing to 1 | lower |
| `NIR` | within a context (and direction), the fraction of the other records whose truth is farther from this prediction than this record's own truth (ties count one half) | higher |
| `LS` | Pearson correlation over genes of `pred - neg` and `truth - mu_score` (`mu_score` is the negative control from the scoring side) | higher |
| `ls_centered` | the same correlation after subtracting, from both deviations, their mean over the records of the context | higher |

A raw score is hard to compare across datasets, so each one is placed on a two-anchor scale. The lower anchor is the score of the
negative control on the same record; the upper anchor is a perfect score (0 for WMSE, 1 for the others). The **Dynamic Range Fraction**
is

```text
DRF = (score - score_neg) / (1 - score_neg)        for metrics where higher is better
DRF = (score_neg - score) / score_neg              for WMSE
```

clipped to `[-1, 1]`. For `LS` the lower anchor is a zero prediction (the negative control has no deviation from itself), and for
`ls_centered` it is 0.

The audit reports the mean DRF of each control with a 95% interval, and the **half-minus-replicate gap** of the DRF, record by record.
A positive gap means the half-cell ceiling is easier to reach than the replicate one. The only inferential rule of the package applies
here: a gap whose interval lies entirely above `inflation_threshold` (0.05) reads `inflation`; an interval entirely below reads
`no material inflation`; anything else reads `inconclusive`.

How to read it: if the half-cell control is inflated, a model scored against a half-cell ceiling will look farther from the ceiling than
it is from what independent material can reach, and DRF values from that benchmark should not be compared with DRF values computed
against replicates.

## 4. Plain and interpolated controls

Calibrated metrics often shrink the positive control gene by gene toward the negative control, using the control's own evidence:

```text
interp_g = alpha_g * control_g + (1 - alpha_g) * target_g,     alpha_g = 1 - padj_g
```

where `padj_g` is the Benjamini-Hochberg adjusted p value of gene `g` from the same one-against-the-rest Welch test, run on the
control's own cells, and the target is the negative
control (for `WMSE` and `NIR`) or zero (for `LS` and `ls_centered`). A gene with no evidence (`padj = 1`) is replaced by the target.

This behaves very differently with cell depth. With enough cells, many genes are significant and the interpolated control stays close to
the plain one. With few cells, no gene is significant, every gene is replaced by the target, and the interpolated control **becomes the
negative control**: its DRF is 0 by construction, the half-minus-replicate gap is 0, and the calibrated range has no width. A gap of zero
in that regime says nothing about inflation.

The audit reports both versions (`half`, `rep`, `half_interp`, `rep_interp` in the `drf` table) and the share of records whose half-cell
control has no gene below `deg_alpha` (`half_records_zero_significant_genes` in the `cells` table; flag
`low_power_interpolation_collapse` at 0.5 or more).

## 5. Context shifts, LS and centered LS

For a record `i` in context `c` let the **truth residual** be `y_i = truth_i - mu_score_i`, the part of the truth that the negative
control does not explain. The **context shift** is the mean residual over the records of the context (and direction):

```text
s_c = mean over i in c of y_i              (a vector over genes)
```

The **offset share** is the share of the squared truth residual that is this per-context mean:

```text
offset share = sum_i |s_c(i)|^2 / sum_i |y_i|^2
```

reported overall and per context in the `shift` table (`offset_share_of_truth_residual`). A large offset share means that a large part of
what is "context-specific" in the truth is one vector repeated across every perturbation of the context.

`LS` correlates deviations without centering them, so a prediction that only reproduces `s_c` (the same vector for every perturbation of
the context) earns a positive LS. `ls_centered` removes the per-context mean from both sides first, so that prediction scores 0. The
`shift` table reports, for each control, `ls_mean`, `ls_centered_mean` and their difference `ls_minus_ls_centered`, which is how much of
the score the offset accounts for.

**One-offset reference.** A useful number to report next to any LS is the score of the prediction "negative control plus the context's
mean residual". It uses the truth, so it is an oracle, not a model; it shows how much LS a benchmark grants for reproducing a single
offset per context. With the arrays the audit keeps:

```python
import purbt_audit as pa
from purbt_audit.shift import context_index

adata, cols = pa.load_toy_adata("sciplex3_toy"), pa.toy_columns("sciplex3_toy")
res = pa.audit_from_adata(adata, *cols, params=pa.AuditParams(bootstrap_draws=200), keep=True)
a = res["_arrays"]                                           # truth, neg, mu_score, ... and the records table
rec = a["records"]
by = context_index((rec.context.astype(str) + "||" + rec.direction.astype(str)).to_numpy())
resid = a["truth"] - a["mu_score"]
one_offset = a["neg"] + pa.line_mean(resid, by)              # one vector per context and direction
print("LS", pa.ls_score(one_offset, a["truth"], a["neg"], a["mu_score"]).mean())
print("centered LS", pa.ls_centered(one_offset, resid, a["neg"], by).mean())   # 0 up to rounding
```

## 6. Context-Shift Decomposition (CSD)

The offset share says how large the shift is; CSD says what it is made of. It needs the same records scored on two units, `a` and `b`.

### Definitions

For each context `c` and unit `u` in `{a, b}`, write the shift as a treated term minus a control term:

```text
s_u = t_u - d_u
```

where `d_u` is the context's own control pool on unit `u` relative to the control pools of the other contexts, averaged over the
records of the context. Then

```text
E = (|s_a|^2 + |s_b|^2) / 2                 shift energy, the mean over the two units
R = <s_a, s_b>                              cross-unit product: the part that reproduces
N = -<s_a - s_b, d_a - d_b> / 2             unit-specific part that moves with the control term
T = |s_a - s_b|^2 / 2 - N                   the rest: unit-specific treated variation
```

Because `(|s_a|^2 + |s_b|^2) / 2 = <s_a, s_b> + |s_a - s_b|^2 / 2`, the identity **`E = R + N + T`** holds exactly in every context, and
in the pooled row (sums over contexts). The two canonical readouts are

* **control-noise share** `N/E`: how much of the shift is noise or drift of the control pool it is measured against;
* **reproducible shift bound** `R/E`: the share that reproduces across units. Only this part could, in principle, be predicted from the
  context alone, so it bounds what any model can recover of the shift.

### Splitting N

When the control cells of each context and unit are split into two halves, their half-difference `h_u` (the difference of the two
halves' log means, divided by 2, relative to the same quantity in the other contexts) estimates the sampling noise of the control term.
The audit then adds

```text
N_samp   = (|h_a|^2 + |h_b|^2) / 2          finite-cell sampling noise of the controls, a lower bound on N
N_excess = N - N_samp                       control variation beyond sampling (drift, well or plate effects)
```

`audit_from_adata` always computes these. `N_samp/E` falls as control cells increase; `N_excess/E` does not, so the two point to
different remedies.

### Reading the shares

| Pattern | Reading | What to do |
|---|---|---|
| high `N/E`, mostly `N_samp` | the shift is mostly sampling noise of a small control pool | add control cells, or score with centered metrics; do not reward LS from the offset |
| high `N/E`, large `N_excess` | the control pool drifts between units beyond sampling | check plate layout and batches; consider controls matched by batch (`batch_col`) |
| high `R/E` | a real, reproducible context offset exists | uncentered LS may reward genuine context biology; still report centered LS next to it |
| large `T/E` | the treated response itself varies between units | the truth is noisy at this depth; read the cell-depth checks |

Shares are reported per context and pooled; per-context shares from few records are noisy. In the `decomposition` table the columns are
`E`, `R`, `N`, `T`, `N_samp`, `N_excess` and the shares `R_share`, `N_share`, `T_share`, `N_samp_share`, `N_excess_share`.
`decompose_shift` computes the same table from arrays. `shift_energy_jackknife` returns the same energies with one group left out at
a time (for example one perturbation), for delete-one-group jackknife intervals.

## 7. Cell depth: downsampling and the (m, n_ctrl) design grid

The number of cells per scored part (`m`, for the truth half and both positive controls) and the number of control cells per context
(`n_ctrl`) set the noise of every quantity above. Two functions rerun the audit on one fixed gene panel while capping them:

* `downsample_curve` varies `m` (`DesignGridParams.part_sizes`) over several seeds and returns `runs` and the mean `curve`.
* `grid_2d_audit` varies `m` and `n_ctrl` jointly (`control_sizes`; `None` means all control cells) and returns one row per grid point
  with the gaps and their bounds, `zero_sig_half_mean`, `N_samp_over_E_pooled`, the replicate's centered LS and its spread over seeds
  (`lsc_rep_sd_seeds`), and a `thin` flag when there are fewer than `thin_contexts` contexts.

`grid_thresholds` reads design rules from that table:

| Rule | Condition (parameter of `DesignGridParams`) |
|---|---|
| `T1_Nsamp_over_E_lt_max` | `N_samp/E` below `nsamp_over_energy_max` (0.20) |
| `T2_zero_sig_half_le_max`, `T2b_zero_sig_half_le_loose_max` | records with no significant gene at most `zero_significant_max` (0.05), `zero_significant_loose_max` (0.20) |
| `T3_interp_gap_hi_lt_max_wmse_and_nir`, `T4_plain_gap_hi_lt_max_wmse_and_nir` | upper bounds of the interpolated and plain gaps below `gap_upper_max` (0.05) for WMSE and NIR |
| `T5_lsc_sd_lt_max` | seed spread of centered LS below `centered_ls_sd_max` (0.01) |
| `safe_T1_T2_T3` | T1, T2 and T3 together |

For each rule it gives the smallest `n_ctrl` that meets it at each `m`, and the smallest `m` that meets it at each `n_ctrl` (the largest
for the gap rules T3 and T4, where more cells make inflation easier to detect). Read these as design guidance for the next experiment
or as the depth at which a benchmark's calibrated scores become interpretable. The thresholds are conventions of the tool; change them
in `DesignGridParams` if your study fixes others in advance.

## 8. Effect-size strata measured out of context

Inflation and collapse depend on how strong a perturbation is: strong responses are detected with few cells, weak ones are not.
`effect_size_strata` reports the gaps, the zero-significant share and the offset share within quartiles of effect size.

The effect size must not be measured on the cells the gaps are computed from, or the strata select on the outcome. The default,
`effect_source="out-of-context"`, uses the norm of the perturbation's mean response in the other contexts, averaged over the scored and
the replicate unit (`norm((neg + mu_score) / 2)`). No cell of the record's own context enters it. Perturbations seen in one context
only have no such effect and are left out of the strata. `effect_source="replicate"` uses the norm of the record's own replicate fold
change; since the replicate is one side of every gap, it is circular and kept only for comparison with 0.1.x.

The `reading` table states for each gap whether it grows with the effect size (`inflation grows with effect`), is confined to weak
effects (`inflation is a weak-effect phenomenon`), or shows `no ordering`; the first two also need the extreme stratum's lower bound
above 0.05.

## 9. Uncertainty

Records are not independent: records of one context share a control pool, and records of one perturbation share a mechanism. Intervals
therefore come from a **two-way cluster bootstrap** that resamples contexts and perturbations independently (`bootstrap` column:
`contexts and compounds`). With fewer than `min_contexts_to_resample` (10) contexts, resampling contexts is unreliable and only
perturbations are resampled (`bootstrap` column: `compounds`); the interval is then conditional on the contexts at hand, and should be
reported as such. The default number of draws is 10,000 (`AuditParams.bootstrap_draws`); every draw is seeded.

Each ordered pair of units is a direction (`s>r`, in the `direction` column of the records). The audit pools both directions; to show
that a conclusion does not depend on which unit is scored, compare the per-record scores (`keep=True` adds `_record_scores`) by direction.

## Ten-item pre-ranking reporting checklist

Report these items for a benchmark before ranking any model on it. Each item says what to report, how to read it, and where
`purbt-audit` provides it. Table names refer to the dictionary `audit_from_adata` returns and to the TSV files `write_tables` writes.

### 1. Positive control

**Report** whether the ceiling of every calibrated metric is a half-cell split of the scored sample or an independent biological
replicate, and the half-minus-replicate DRF gap with its interval.
**Read** a gap that reads `inflation` as a ceiling that independent material cannot reach; prefer the replicate ceiling, or report both.
A gap near zero only means something if item 3 shows enough detection power.
**Where:** `drf` rows with `control` `half_minus_rep` and `half_minus_rep_interp` (`quantity` `drf_gap`, columns `mean`, `lo95`, `hi95`,
`reading`); flag `positive_control_inflation`.

### 2. Replicate independence

**Report** what the truth and the positive control share: wells, plates, plate layouts, control pools, donors, sequencing libraries.
A "replicate" on the same plate shares more than one on another plate, and a donor replicate shares less than either.
**Read** the replicate column you pass (`rep_col`) as the unit of independence; the inflation gap is measured against it, so it is only
as independent as that unit.
**Where:** by design (the `rep_col` argument, and `batch_col` to match each treated group to the control cells of its own batch). What
the units share is a property of the experiment that the user states.

### 3. Cell depth and detection power

**Report** treated cells per scored part, control cells per context, and the share of records whose controls have no significant gene.
**Read** a high zero-significant share as a regime where interpolated metrics are not interpretable (item 4) and gaps are uninformative.
Use the design grid to state the depth at which the benchmark's calibrated scores become interpretable.
**Where:** `cells` table (`n_cells`, `n_cells_rep`, `n_dmso`, `n_dmso_min_context`, `half_records_zero_significant_genes`,
`rep_records_zero_significant_genes`); `downsample_curve`, `grid_2d_audit`, `grid_thresholds` (section 7).

### 4. Control interpolation

**Report** plain and interpolated (shrunk) scores side by side, the shrinkage rule and its target.
**Read** an interpolated DRF near 0 together with a high zero-significant share as collapse onto the negative control, not as a
finding about models or ceilings.
**Where:** `drf` rows `half`, `rep` (plain) and `half_interp`, `rep_interp`; flag `low_power_interpolation_collapse`.

### 5. Negative control floor

**Report** which floor anchors the scale: the mean response of the perturbation in the training contexts, the leave-one-out mean of the
other perturbations in the same context (single-context designs), or zero (no change). Report also whether the floor is computed on
the replicate side or the scoring side.
**Read** DRF as a fraction of the distance between this floor and a perfect score; a different floor gives a different DRF.
**Where:** `AuditParams.negative_control` (`other-contexts` or `other-perturbations`); the floor is `neg`, its scoring-side counterpart
`mu_score`; LS uses a zero prediction as its floor.

### 6. Context shifts and CSD

**Report** uncentered LS and centered LS for every model and control, the offset share of the truth residual, `N/E` and `R/E` (pooled,
with per-context values in a supplement), and the LS of the one-offset reference (section 5).
**Read** a large `ls_minus_ls_centered` as score from the per-context offset. If `N/E` is high, that offset is mostly control noise and
rewarding it rewards noise; if `R/E` is high, the offset is reproducible and may be biology, but centered LS is still the measure of
perturbation-specific skill. `R/E` bounds what a context-only prediction can recover of the shift.
**Where:** `shift` table (`offset_share_of_truth_residual`, `ls_mean`, `ls_centered_mean`, `ls_minus_ls_centered`); `decomposition`
table (`N_share`, `R_share`, `N_samp_share`, `N_excess_share`); flag `context_shift_contamination`.

### 7. Cell aggregation scale

**Report**, for models that output single cells, whether predicted and observed cells are summarized as the log of the mean or the mean
of the logs before the fold change is formed, and use the same scale for truth and prediction.
**Read** a low correlation between the two scales as a benchmark whose ranking can change with this choice alone.
**Where:** `scale_check` table (`median_record_pearson_log_of_mean_vs_mean_of_log`); flag `summary_scale_sensitivity` (below 0.9).

### 8. Normalization and pseudocount

**Report** the library-size scaling (counts per 10,000 in the audit), the pseudocount, the gene panel, and whether the audit's
conclusions hold at other pseudocounts.
**Read** a flag that changes with the pseudocount as fragile; small pseudocounts amplify low-expression genes in log fold changes.
**Where:** `AuditParams.pseudocount` (command line `--pseudocount`), `n_hvg` and `gene_selection` (`--n-genes`, `--gene-selection`);
rerun the audit at two or three values and compare the cards.

### 9. Statistical unit and uncertainty

**Report** intervals that respect the dependence between records (two-way clusters over contexts and perturbations), say when there
are too few contexts to resample them, and give estimates per replicate direction.
**Read** an interval marked `compounds` as conditional on the contexts in the dataset.
**Where:** `lo95`, `hi95` and `bootstrap` columns of the `drf` table; `direction` in the records (`keep=True`); `AuditParams.seed` and
`bootstrap_draws` (section 9).

### 10. Provenance

**Report** which criteria were fixed before any model was scored (metrics, controls, thresholds, splits) and which diagnostics were added
after looking at results.
**Read** the card thresholds as conventions of the tool, fixed in `AuditParams` and `DesignGridParams` before the data are seen; a
threshold changed after seeing the card is an exploratory analysis and should be labelled as one.
**Where:** the parameter dataclasses (frozen; record the values you use); `audit.json`, which keeps every table of a run; the fixed
default seed `123456`.

## Output tables at a glance

| Table | One row per | Key columns |
|---|---|---|
| `audit_card` | flag | `flag`, `value`, `rule`, `status`, `note` |
| `drf` | metric, control and quantity | `metric`, `control`, `quantity` (`drf` or `drf_gap`), `mean`, `lo95`, `hi95`, `reading`, `bootstrap` |
| `cells` | item | `item`, `unit`, `n`, `q25_or_value`, `median`, `q75` |
| `shift` | item and scope | `item`, `scope`, `value` |
| `decomposition` | context, plus `pooled` | `E`, `R`, `N`, `T`, `N_samp`, `N_excess`, `*_share` |
| `scale_check` | item | `item`, `value` |
| `notes` | note | `note` |
| `grid_2d` (`grid_2d_audit`) | `(m, n_ctrl)` point | gaps and bounds, `zero_sig_half_mean`, `N_samp_over_E_pooled`, `lsc_rep_sd_seeds`, `thin` |
| `grid_thresholds` | rule and reading | `rule`, `reads`, `at`, `value`, `grid_points_meeting`, `grid_points`, `thin_flag` |
| `effect_strata` (`effect_size_strata`) | stratum | `stratum`, `records`, gaps and bounds, `zero_sig_half`, `offset_share` |
