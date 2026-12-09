"""Shift-handover adjudication: system decides which partial shared-chiller results are usable."""

from __future__ import annotations

from .contracts import (
    CandidateDecision,
    ChillerCoverage,
    HandoverCandidate,
    HandoverPolicy,
    HandoverReport,
)
from .service import (
    HandoverAdjudicator,
    HandoverService,
    ShiftHandoverAdjudicator,
    ShiftHandoverService,
    coverages_from_readings,
    coverage_for_group,
    normalize_roster,
    roster_key,
)

__all__ = [
    "CandidateDecision",
    "ChillerCoverage",
    "HandoverAdjudicator",
    "HandoverCandidate",
    "HandoverPolicy",
    "HandoverReport",
    "HandoverService",
    "ShiftHandoverAdjudicator",
    "ShiftHandoverService",
    "coverages_from_readings",
    "coverage_for_group",
    "normalize_roster",
    "roster_key",
]
