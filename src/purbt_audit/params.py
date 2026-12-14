"""Unified, immutable parameter sets and default constants.

Every stochastic function in the package takes an explicit ``seed`` (default :data:`DEFAULT_SEED`) and builds its own
``numpy.random.Generator`` from it, so no result depends on hidden global state.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_SEED: int = 123456

#: Penalty grids of the closed-form probes (multiples of a data-derived scale).
TEMPLATE_K_GRID: tuple[float, ...] = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
RIDGE_K_GRID: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
RIDGE_C_GRID: tuple[float, ...] = tuple(float(10.0**e) for e in np.arange(-3, 3.01, 0.5))

#: Fixed thresholds of the four-flag audit card. They are conventions of the tool, not findings.
ZERO_SIGNIFICANT_THRESHOLD: float = 0.5
NOISE_SHARE_THRESHOLD: float = 0.5
SCALE_CORRELATION_THRESHOLD: float = 0.9
MIN_CONTEXTS_TO_RESAMPLE: int = 10


@dataclass(frozen=True)
class AuditParams:
    """Parameters of the ceiling and calibration audit.

    ``pseudocount`` is added to linear (counts per 10,000) means before the log2 fold change. ``None`` selects the
    data-driven rule of the original analysis: half the median positive control mean.
    """

    seed: int = DEFAULT_SEED
    inflation_threshold: float = 0.05
    offset_threshold: float = 0.10
    bootstrap_draws: int = 10_000
    min_cells: int = 30
    deg_alpha: float = 0.05
    pseudocount: float | None = 0.1
    n_hvg: int = 2000
    hvg_min_detected_fraction: float = 0.01
    gene_selection: str = "hvg"
    split: str = "barcode"
    negative_control: str = "other-contexts"
    zero_significant_threshold: float = ZERO_SIGNIFICANT_THRESHOLD
    noise_share_threshold: float = NOISE_SHARE_THRESHOLD
    scale_correlation_threshold: float = SCALE_CORRELATION_THRESHOLD
    min_contexts_to_resample: int = MIN_CONTEXTS_TO_RESAMPLE

    def __post_init__(self):
        if self.gene_selection not in ("hvg", "variance"):
            raise ValueError("gene_selection must be 'hvg' or 'variance'")
        if self.split not in ("barcode", "seeded"):
            raise ValueError("split must be 'barcode' or 'seeded'")
        if self.negative_control not in ("other-contexts", "other-perturbations"):
            raise ValueError("negative_control must be 'other-contexts' or 'other-perturbations'")
        if self.bootstrap_draws < 1 or self.min_cells < 2 or self.n_hvg < 1:
            raise ValueError("bootstrap_draws, min_cells and n_hvg must be positive (min_cells at least 2)")


@dataclass(frozen=True)
class DesignGridParams:
    """Parameters of the cell-number designs: part sizes ``m``, control sizes ``n_ctrl`` and repeated draws.

    ``part_sizes`` cap the cells of each scored part (truth half, half-cell control, replicate control) of a treated group.
    ``control_sizes`` cap the control cells that define the reference. ``None`` in either means no cap. ``n_seeds`` draws use
    the seeds ``seed, seed + 1, ...``.
    """

    part_sizes: tuple[int, ...] = (16, 32, 64, 128)
    control_sizes: tuple[int | None, ...] = (None,)
    n_seeds: int = 3
    seed: int = DEFAULT_SEED
    bootstrap_draws: int = 2000
    thin_contexts: int = 20
    effect_strata: int = 4
    nsamp_over_energy_max: float = 0.20
    zero_significant_max: float = 0.05
    zero_significant_loose_max: float = 0.20
    gap_upper_max: float = 0.05
    centered_ls_sd_max: float = 0.01

    def __post_init__(self):
        if self.n_seeds < 1 or self.effect_strata < 2:
            raise ValueError("n_seeds must be at least 1 and effect_strata at least 2")
        if not self.part_sizes:
            raise ValueError("part_sizes must not be empty")

    def seeds(self) -> list[int]:
        return [self.seed + k for k in range(self.n_seeds)]


@dataclass(frozen=True)
class ProbeParams:
    """Parameters of the closed-form probes and their cross-validation."""

    seed: int = DEFAULT_SEED
    template_k_grid: tuple[float, ...] = TEMPLATE_K_GRID
    ridge_k_grid: tuple[float, ...] = RIDGE_K_GRID
    ridge_c_grid: tuple[float, ...] = RIDGE_C_GRID
    n_pc: int = 10
    standardize_floor: float = 0.05
    standardize_clip: float = 5.0
    folds: int | None = None  # None: leave one line out; an integer: that many folds over lines
