"""Contracts for shift-handover parameter adoption adjudication."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Sequence, Tuple

from icestorage_chiller_inv.load_decay_accum.contracts import LoadModelParams
from icestorage_chiller_inv.ice_ton_reducer.contracts import ReducedZoneLoad


@dataclass(frozen=True)
class HandoverPolicy:
    """Rules the system uses to decide which calibration results are adoptable.

    Coverage is evaluated per shared chiller group ``(plant_id, unit_id)`` against
    a floor roster. ``coverage_ratio`` is the ratio of distinct floors that
    reported active metering on the group to the rostered floor count.
    """

    min_active_meters: int = 1
    min_floor_coverage_ratio: float = 0.5
    min_unit_coverage_ratio: float = 0.5
    require_committed: bool = True
    require_current_tariff: bool = True
    require_allowed_verdict: bool = True
    allow_partial_adoption: bool = True
    best_effort_fallback: bool = True
    coverage_weights: Tuple[float, float] = (1.0, 0.0)
    # (active-floor coverage weight, accounted-floor coverage weight)

    def __post_init__(self) -> None:
        if self.min_active_meters < 0:
            raise ValueError("min_active_meters must be non-negative")
        for name in ("min_floor_coverage_ratio", "min_unit_coverage_ratio"):
            value = getattr(self, name)
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be within [0, 1]")
        if not all(w >= 0.0 for w in self.coverage_weights):
            raise ValueError("coverage_weights must be non-negative")


@dataclass(frozen=True)
class ChillerCoverage:
    """Floor-level reporting coverage for one shared chiller/heat-exchanger unit."""

    plant_id: str
    unit_id: str
    expected_floors: Tuple[str, ...]
    active_floors: Tuple[str, ...]
    offline_floors: Tuple[str, ...]
    accounted_floors: Tuple[str, ...]
    missing_floors: Tuple[str, ...]

    @property
    def group_key(self) -> str:
        return f"{self.plant_id}|{self.unit_id}"

    @property
    def active_coverage_ratio(self) -> float:
        if not self.expected_floors:
            return 1.0
        return len(set(self.active_floors) & set(self.expected_floors)) / len(self.expected_floors)

    @property
    def accounted_coverage_ratio(self) -> float:
        if not self.expected_floors:
            return 1.0
        return len(set(self.accounted_floors) & set(self.expected_floors)) / len(self.expected_floors)

    @property
    def complete(self) -> bool:
        return not self.missing_floors and self.accounted_coverage_ratio >= 1.0


@dataclass(frozen=True)
class HandoverCandidate:
    """One candidate calibration result that may supply group-control parameters."""

    candidate_id: str
    tariff_version: int
    zone_key: str
    params: LoadModelParams
    active_count: int
    total_cooling_rt: float
    status: str = "FINALIZED"
    verdict_allowed: bool = True
    step_index: int = 0
    coverages: Tuple[ChillerCoverage, ...] = ()
    source: str = "round"
    reduced: ReducedZoneLoad | None = None

    @property
    def coverage_ratio(self) -> float:
        """Weighted mean active coverage across the candidate's shared chiller groups."""
        if not self.coverages:
            return 1.0
        return sum(c.active_coverage_ratio for c in self.coverages) / len(self.coverages)

    @property
    def accounted_coverage_ratio(self) -> float:
        if not self.coverages:
            return 1.0
        return sum(c.accounted_coverage_ratio for c in self.coverages) / len(self.coverages)

    @property
    def incomplete_unit_count(self) -> int:
        return sum(1 for c in self.coverages if c.missing_floors)


@dataclass(frozen=True)
class CandidateDecision:
    """Adjudication verdict for a single candidate."""

    candidate_id: str
    adoptable: bool
    score: float
    coverage_ratio: float
    accounted_coverage_ratio: float
    incomplete_unit_count: int
    reasons: Tuple[str, ...]
    params: LoadModelParams | None


@dataclass(frozen=True)
class HandoverReport:
    """System adjudication of which calibration results are usable at shift handover."""

    shift_id: str
    tariff_version: int
    policy: HandoverPolicy
    candidates: Tuple[HandoverCandidate, ...]
    decisions: Tuple[CandidateDecision, ...]
    selected_candidate_id: str | None
    selected_params: LoadModelParams | None
    has_usable_params: bool
    adjudication_digest: str
    roster: Dict[str, Tuple[str, ...]] = field(default_factory=dict)

    def decision_for(self, candidate_id: str) -> CandidateDecision | None:
        for decision in self.decisions:
            if decision.candidate_id == candidate_id:
                return decision
        return None
