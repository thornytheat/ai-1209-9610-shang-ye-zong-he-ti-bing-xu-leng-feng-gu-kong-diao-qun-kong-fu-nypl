"""Contracts for cooling-tonnage scaling, maintenance zeroing, and scale-safe statistics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple


@dataclass(frozen=True)
class ZoneScalingPolicy:
    """Configuration for cooling-tonnage normalization and zero-variance guards."""

    variance_eps: float = 1e-12
    peak_weight: float = 1.35
    flat_weight: float = 1.00
    valley_weight: float = 0.72
    use_population_variance: bool = True

    def __post_init__(self) -> None:
        if self.variance_eps < 0.0 or not math.isfinite(self.variance_eps):
            raise ValueError("variance_eps must be finite and non-negative")
        for weight_name, val in (
            ("peak_weight", self.peak_weight),
            ("flat_weight", self.flat_weight),
            ("valley_weight", self.valley_weight),
        ):
            if val <= 0.0 or not math.isfinite(val):
                raise ValueError(f"{weight_name} must be positive and finite")

    def weight_for_period(self, tou_period: str) -> float:
        """Return tariff time-of-use weighting multiplier."""
        if tou_period == "PEAK":
            return self.peak_weight
        if tou_period == "VALLEY":
            return self.valley_weight
        return self.flat_weight


@dataclass(frozen=True)
class ScaledFloorSlot:
    """Scaled and masked per-floor cooling slot ready for cross-plant reduction."""

    plant_id: str
    floor_code: str
    unit_id: str
    interval_ts: int
    seq_no: int
    tariff_version: int
    tou_period: str
    raw_cooling_rt: float
    raw_chiller_kw: float
    normalized_rt: float
    normalized_kw: float
    tou_weighted_rt: float
    active_weight: float
    is_masked: bool

    def canonical_key(self) -> Tuple[int, int, str, str, str, int]:
        """Return deterministic total-order identity key."""
        return (
            self.tariff_version,
            self.interval_ts,
            self.plant_id,
            self.floor_code,
            self.unit_id,
            self.seq_no,
        )


@dataclass(frozen=True)
class ZoneScalingStats:
    """Scale-safe active zone statistics excluding maintenance-masked floors."""

    active_count: int
    masked_count: int
    anchor_rt: float
    mean_rt: float
    std_rt: float
    mean_kw: float
    std_kw: float
    max_abs_dev_rt: float
    is_degenerate: bool
    degenerate_reason: str = ""


@dataclass(frozen=True)
class MaskedScalingBatch:
    """Normalized batch pairing scaled floor slots with zone scaling statistics."""

    batch_id: str
    cutoff_ts: int
    slots: Tuple[ScaledFloorSlot, ...]
    stats: ZoneScalingStats
    period_counts: Dict[str, int]
