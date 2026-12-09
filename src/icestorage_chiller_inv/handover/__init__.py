"""Compatibility alias package for shift_handover adjudication."""

from __future__ import annotations

from icestorage_chiller_inv.shift_handover import (
    CandidateDecision,
    ChillerCoverage,
    HandoverAdjudicator,
    HandoverCandidate,
    HandoverPolicy,
    HandoverReport,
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
