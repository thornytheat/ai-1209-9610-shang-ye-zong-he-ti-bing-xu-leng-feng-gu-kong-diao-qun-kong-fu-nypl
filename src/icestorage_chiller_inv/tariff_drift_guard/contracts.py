"""Contracts for peak/valley tariff schedules, thermal spike damping, and version fencing."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Tuple


class StaleTariffFenceError(RuntimeError):
    """Raised when incoming cooling loads carry a stale or mismatched tariff version."""


@dataclass(frozen=True)
class TariffSchedule:
    """Commercial complex time-of-use electricity tariff and chiller capacity bounds."""

    version: int
    peak_rate_cny: float = 1.32
    flat_rate_cny: float = 0.78
    valley_rate_cny: float = 0.31
    ice_melt_priority: float = 0.68
    max_zone_tonnage_rt: float = 4800.0
    spike_softcap_rt: float = 6500.0
    max_anomaly_score: float = 8.0

    def __post_init__(self) -> None:
        if self.version < 1:
            raise ValueError("version must be >= 1")
        if self.max_zone_tonnage_rt <= 0.0 or self.spike_softcap_rt <= 0.0:
            raise ValueError("capacity limits must be positive")
        if not (0.0 <= self.ice_melt_priority <= 1.0):
            raise ValueError("ice_melt_priority must be in [0.0, 1.0]")

    def rule_digest(self) -> str:
        """Return deterministic SHA-256 fingerprint of this tariff schedule."""
        payload = (
            f"v={self.version}|peak={self.peak_rate_cny:.6f}|flat={self.flat_rate_cny:.6f}|"
            f"valley={self.valley_rate_cny:.6f}|melt={self.ice_melt_priority:.6f}|"
            f"max_rt={self.max_zone_tonnage_rt:.6f}|cap_rt={self.spike_softcap_rt:.6f}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class DriftVerdict:
    """Guard decision for a zone cooling reduction and model parameter state."""

    zone_key: str
    tariff_version: int
    active_version: int
    rule_digest: str
    allowed: bool
    fenced_stale_version: bool
    spike_damped: bool
    anomaly_score: float
    damped_tonnage_rt: float
    estimated_tariff_cost_cny: float
    reason: str


@dataclass(frozen=True)
class GuardAuditEvent:
    """Immutable audit log entry recorded by the tariff drift guard."""

    seq: int
    event_type: str
    tariff_version: int
    zone_key: str
    allowed: bool
    anomaly_score: float
    detail: str
