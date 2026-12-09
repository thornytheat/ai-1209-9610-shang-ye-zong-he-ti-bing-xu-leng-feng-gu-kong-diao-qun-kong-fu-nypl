"""Contracts for commercial complex chiller and ice-tank meter intake."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Tuple

VALID_TOU_PERIODS: Tuple[str, ...] = ("PEAK", "FLAT", "VALLEY")
DEFAULT_MISSING_SENTINEL: float = -9999.0


def is_finite_reading(value: float | None, sentinel: float = DEFAULT_MISSING_SENTINEL) -> bool:
    """Return True if a numeric meter value is finite and distinct from missing sentinel."""
    if value is None:
        return False
    if isinstance(value, bool):
        return False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(numeric):
        return False
    return abs(numeric - sentinel) > 1e-9


@dataclass(frozen=True)
class FeedPolicy:
    """Intake policy governing cutoff horizon, sentinel threshold, and capacity limits."""

    cutoff_ts: int
    missing_sentinel: float = DEFAULT_MISSING_SENTINEL
    max_abs_tonnage: float = 1e150
    allow_negative_cooling: bool = False
    dedup_canonical_keys: bool = True

    def __post_init__(self) -> None:
        if self.cutoff_ts < 0:
            raise ValueError("cutoff_ts must be non-negative")
        if self.max_abs_tonnage <= 0.0 or not math.isfinite(self.max_abs_tonnage):
            raise ValueError("max_abs_tonnage must be positive and finite")


@dataclass(frozen=True)
class MeterReading:
    """Raw 15-minute cooling telemetry record from a chiller or ice-storage heat exchanger."""

    plant_id: str
    floor_code: str
    unit_id: str
    interval_ts: int
    seq_no: int
    tariff_version: int
    tou_period: str
    cooling_rt: float | None
    chiller_kw: float | None
    ice_melt_ratio: float = 0.0
    is_offline: bool = False

    def __post_init__(self) -> None:
        if not self.plant_id or not self.floor_code or not self.unit_id:
            raise ValueError("plant_id, floor_code, and unit_id are required")
        if self.interval_ts < 0 or self.seq_no < 0:
            raise ValueError("interval_ts and seq_no must be non-negative")
        if self.tariff_version < 1:
            raise ValueError("tariff_version must be >= 1")
        if self.tou_period not in VALID_TOU_PERIODS:
            raise ValueError(f"unsupported tou_period: {self.tou_period}")

    def canonical_key(self) -> Tuple[int, int, str, str, str, int]:
        """Return deterministic total-order key independent of arrival permutation."""
        return (
            self.tariff_version,
            self.interval_ts,
            self.plant_id,
            self.floor_code,
            self.unit_id,
            self.seq_no,
        )


@dataclass(frozen=True)
class SanitizedSlot:
    """Normalized meter slot with explicit active mask and canonical sort identity."""

    plant_id: str
    floor_code: str
    unit_id: str
    interval_ts: int
    seq_no: int
    tariff_version: int
    tou_period: str
    cooling_rt: float
    chiller_kw: float
    ice_melt_ratio: float
    active_weight: float
    is_masked: bool
    mask_reason: str = ""

    def canonical_key(self) -> Tuple[int, int, str, str, str, int]:
        """Return canonical ordering key matching MeterReading."""
        return (
            self.tariff_version,
            self.interval_ts,
            self.plant_id,
            self.floor_code,
            self.unit_id,
            self.seq_no,
        )


@dataclass(frozen=True)
class FeedBatch:
    """Canonicalized intake batch separating active/masked slots from quarantined future records."""

    batch_id: str
    cutoff_ts: int
    slots: Tuple[SanitizedSlot, ...]
    future_quarantined: Tuple[MeterReading, ...] = field(default_factory=tuple)
    duplicate_dropped: int = 0


@dataclass(frozen=True)
class ZoneIntakeReport:
    """Summary counts and canonical fingerprint for an intake batch."""

    batch_id: str
    total_received: int
    active_count: int
    offline_masked_count: int
    sentinel_masked_count: int
    future_quarantined_count: int
    duplicate_dropped: int
    feed_digest: str
