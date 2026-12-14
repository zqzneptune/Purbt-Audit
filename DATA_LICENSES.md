# Data licenses and provenance of the bundled toy datasets

The package code is released under the MIT License (see `LICENSE`). The two toy datasets in `src/purbt_audit/data/` are small
random subsets of public datasets and keep the license of their upstream source. Both are distributed under
**Creative Commons Attribution 4.0 International (CC BY 4.0)**, which allows redistribution and adaptation with attribution.
License text: <https://creativecommons.org/licenses/by/4.0/>.

If you use a toy dataset, cite the upstream publication and the collection named below, and state that the data were subsampled.

## sciplex3_toy

| Item | Value |
|---|---|
| Upstream study | Srivatsan SR et al. Massively multiplex chemical transcriptomics at single-cell resolution. Science 367:45-51 (2020). doi:10.1126/science.aax6234 |
| Distributed through | scPerturb, Peidli S et al. Nat Methods 21:531-540 (2024), doi:10.1038/s41592-023-02144-y |
| Record | Zenodo 13350497, doi:10.5281/zenodo.13350497, file `SrivatsanTrapnell2020_sciplex3.h5ad` |
| License of the record | CC BY 4.0, read from the Zenodo record metadata (`license.id = cc-by-4.0`) on 2026-12-06 |
| Regime shown | chemical perturbation, sparse counts, two replicates, three cancer cell lines |

Subsampling rules (`scripts/build_toy_datasets.py`, seed 123456):

* cells with `time == 24`, `dose_value == 10000` (10 uM) for treated cells, vehicle cells (`perturbation == "control"`) for controls;
* contexts: A549, K562, MCF7; replicate units: `rep1`, `rep2`;
* six compounds: Triamcinolone Acetonide, Sodium Phenylbutyrate, Valproic acid sodium salt (Sodium valproate), Roscovitine
  (Seliciclib,CYC202), Disulfiram, Tubastatin A HCl;
* 55 treated cells per (context, replicate, compound) and 120 control cells per (context, replicate), drawn without replacement from
  the sorted cell names with `numpy.random.default_rng(123456)`;
* genes: 300 Seurat highly variable genes of the control cells plus the 100 further genes whose group means of log1p counts per 10,000
  vary most, 400 in total;
* raw integer counts of the kept genes; `obs` reduced to `context`, `perturbation`, `replicate`.

## op3_toy

| Item | Value |
|---|---|
| Upstream study | Szalata A et al. A benchmark for prediction of transcriptomic responses to chemical perturbations across cell types. NeurIPS 2024 Datasets and Benchmarks Track (Open Problems perturbation prediction, "OP3") |
| Record | NCBI GEO series GSE279945, file `GSE279945_sc_counts_processed.h5ad` |
| License | CC BY 4.0, as stated by the authors in the dataset documentation of the NeurIPS paper ("The dataset will be distributed under a Creative Commons license (CC BY 4.0)"). GEO itself does not attach a license to the series page |
| Regime shown | primary-cell (PBMC) chemical perturbation, donor replicates, few cells per condition |

Subsampling rules (`scripts/build_toy_datasets.py`, seed 123456):

* contexts: B cells, Myeloid cells, T cells (NK cells have too few cells); replicate units: Donor 1, Donor 2;
* vehicle cells (`sm_name == "Dimethyl Sulfoxide"`, relabeled `control`) for controls; the two positive-control compounds of the study
  are not used;
* the six compounds with the most cells in every (context, donor) group, each with at least 40 cells (AT 7867, BMS-265246,
  Buspirone, CC-401, HMN-214, SLx-2119);
* up to 60 treated cells per (context, donor, compound) and 150 control cells per (context, donor), drawn as for the first toy;
* the processed object stores log1p of counts per 10,000. Integer counts were recovered exactly per cell by dividing the
  de-logged values by their smallest non-zero value (cells where this was not exact to 1e-3 are dropped; none were);
* genes: as for the first toy, 400 in total.

## Files

`src/purbt_audit/data/toy_manifest.json` lists for each toy the file name, number of cells and genes, size in bytes, SHA-256 checksum,
license and source. `purbt_audit.verify_toy(name)` compares an installed file with its checksum. Every `.h5ad` carries the same
information in `uns["purbt_toy_provenance"]`.

## Not bundled

Tahoe-100M (CC0 1.0) is a suitable third source for a multi-context, plate-replicate toy but is distributed as parquet shards rather than
`.h5ad`; it is not part of version 0.1.0.
