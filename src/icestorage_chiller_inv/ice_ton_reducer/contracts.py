"""Contracts for order-invariant cross-plant cooling tonnage reduction and retraction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class ExactMomentPair:
    """High-precision decimal representation of active cooling-load moments."""

    active_count: int
    offline_count: int
    sum_rt_str: str
    sum_kw_str: str
    sum_weighted_rt_str: str
    mean_rt_str: str
    m2_rt_str: str
    mean_kw_str: str
    m2_kw_str: str


@dataclass(frozen=True)
class PlantShardContribution:
    """Canonicalized shard contribution from a chiller plant or micro-batch."""

    shard_id: str
    zone_key: str
    tariff_version: int
    min_key: Tuple[int, int, str, str, str, int]
    max_key: Tuple[int, int, str, str, str, int]
    moments: ExactMomentPair
    slot_keys: Tuple[Tuple[int, int, str, str, str, int], ...] = field(default_factory=tuple)
    is_retracted: bool = False


@dataclass(frozen=True)
class ReducedZoneLoad:
    """Deterministic zone reduction output invariant to arrival order and batch splitting."""

    zone_key: str
    tariff_version: int
    shard_count: int
    active_count: int
    offline_count: int
    total_cooling_rt: float
    total_chiller_kw: float
    total_weighted_rt: float
    mean_cooling_rt: float
    variance_rt: float
    mean_chiller_kw: float
    variance_kw: float
    digest: str
    moments: ExactMomentPair


@dataclass(frozen=True)
class RetractionResult:
    """Outcome of retracting a late or erroneous plant shard."""

    shard_id: str
    tariff_version: int
    retracted: bool
    remaining_shards: int
    updated_zone: ReducedZoneLoad
