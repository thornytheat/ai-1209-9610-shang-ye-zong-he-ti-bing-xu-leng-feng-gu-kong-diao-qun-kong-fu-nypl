"""Contracts for arrival-order parity verification and streaming resource probing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class ParityCheckCase:
    """Measured output signature for one execution mode (full/single/micro/shuffled)."""

    mode_name: str
    active_count: int
    offline_count: int
    total_cooling_rt: float
    mean_cooling_rt: float
    variance_rt: float
    zone_digest: str
    cop_weight: float
    ice_melt_bias: float
    pump_head_gain: float


@dataclass(frozen=True)
class ParityReport:
    """Comparison across single-item, micro-batch, full-batch, and shuffled-shard paths."""

    all_equal: bool
    max_rt_delta: float
    max_var_delta: float
    max_param_delta: float
    modes: Tuple[ParityCheckCase, ...]
    mismatches: Tuple[str, ...]


@dataclass(frozen=True)
class ScaleSweepReport:
    """Verification report for large-offset, extreme-scale, zero-variance, and padding checks."""

    large_offset_exact: bool
    extreme_scale_finite: bool
    zero_variance_guarded: bool
    empty_bucket_guarded: bool
    offline_padding_invariant: bool
    all_passed: bool
    details: Dict[str, float]


@dataclass(frozen=True)
class MemoryLatencyProbe:
    """Streaming resource profile measured across increasing reading batch sizes."""

    sizes: Tuple[int, ...]
    wall_ms_by_size: Dict[int, float]
    peak_kib_by_size: Dict[int, float]
    max_per_item_us: float
    linear_scaling_ok: bool
    budget_items: int = 400
    budget_wall_ms: float = 150.0
    budget_peak_kib: float = 4096.0
    budget_wall_ms_actual: float = 0.0
    budget_peak_kib_actual: float = 0.0
    budget_ok: bool = True
