"""System adjudication of which incomplete shared-chiller results are handover-usable."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from .contracts import (
    CandidateDecision,
    ChillerCoverage,
    HandoverCandidate,
    HandoverPolicy,
    HandoverReport,
)


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def roster_key(plant_id: str, unit_id: str) -> str:
    return f"{plant_id}|{unit_id}"


def normalize_roster(roster: Mapping[str, Sequence[str]] | None) -> dict[str, tuple[str, ...]]:
    """Accept flat ``"PLANT|UNIT" -> floors`` or nested ``plant -> unit -> floors``."""
    normalized: dict[str, tuple[str, ...]] = {}
    if not roster:
        return normalized
    for key, value in roster.items():
        if "|" in str(key):
            plant, unit = str(key).split("|", 1)
            normalized[roster_key(plant, unit)] = tuple(str(f) for f in value)
        else:
            plant = str(key)
            for unit, floors in value.items():  # type: ignore[union-attr]
                normalized[roster_key(plant, str(unit))] = tuple(str(f) for f in floors)
    return normalized


def _observation_state(obs: Any) -> tuple[bool, bool]:
    """Return (accounted_present, active) for one meter observation."""
    is_offline = bool(_attr(obs, "is_offline", False))
    mask_reason = str(_attr(obs, "mask_reason", "") or "")
    active_weight = float(_attr(obs, "active_weight", 1.0) or 0.0)
    cooling_rt = _attr(obs, "cooling_rt", None)
    if is_offline or mask_reason == "offline_floor":
        return True, False
    if active_weight <= 0.0:
        return True, False
    if cooling_rt is None:
        return True, False
    return True, True


def coverage_for_group(
    plant_id: str,
    unit_id: str,
    observations: Sequence[Any],
    roster: Mapping[str, Sequence[str]] | None = None,
) -> ChillerCoverage:
    """Build floor coverage for one shared chiller group from meter observations."""
    key = roster_key(plant_id, unit_id)
    roster_map = normalize_roster(roster) if roster else {}
    rostered = tuple(str(f) for f in (roster_map.get(key) or ()))
    active_floors: set[str] = set()
    offline_floors: set[str] = set()
    accounted_floors: set[str] = set()
    for obs in observations:
        if str(_attr(obs, "plant_id", "")) != plant_id or str(_attr(obs, "unit_id", "")) != unit_id:
            continue
        floor = str(_attr(obs, "floor_code", ""))
        if not floor:
            continue
        accounted, active = _observation_state(obs)
        if accounted:
            accounted_floors.add(floor)
        if active:
            active_floors.add(floor)
        elif bool(_attr(obs, "is_offline", False)) or str(_attr(obs, "mask_reason", "") or "") == "offline_floor":
            offline_floors.add(floor)
    expected = tuple(sorted(set(rostered) if rostered else accounted_floors))
    missing = tuple(sorted(set(expected) - accounted_floors))
    return ChillerCoverage(
        plant_id=plant_id,
        unit_id=unit_id,
        expected_floors=expected,
        active_floors=tuple(sorted(active_floors & set(expected))),
        offline_floors=tuple(sorted(offline_floors & set(expected))),
        accounted_floors=tuple(sorted(accounted_floors & set(expected))),
        missing_floors=missing,
    )


def coverages_from_readings(
    readings: Sequence[Any],
    roster: Mapping[str, Sequence[str]] | None = None,
) -> tuple[ChillerCoverage, ...]:
    """Compute coverage for every ``(plant, unit)`` group touched by readings."""
    groups = sorted({
        (str(_attr(r, "plant_id", "")), str(_attr(r, "unit_id", "")))
        for r in readings
        if _attr(r, "plant_id") and _attr(r, "unit_id")
    })
    return tuple(coverage_for_group(plant, unit, readings, roster) for plant, unit in groups)


class HandoverAdjudicator:
    """Deterministic, policy-driven adoption verdict for shift-handover parameters."""

    def build_candidate(
        self,
        candidate_id: str,
        params: Any,
        readings: Sequence[Any] | None = None,
        *,
        tariff_version: int | None = None,
        zone_key: str = "zone-all",
        active_count: int | None = None,
        total_cooling_rt: float = 0.0,
        status: str = "FINALIZED",
        verdict_allowed: bool = True,
        roster: Mapping[str, Sequence[str]] | None = None,
        coverages: Sequence[ChillerCoverage] | None = None,
        source: str = "round",
        reduced: Any = None,
        step_index: int | None = None,
    ) -> HandoverCandidate:
        """Construct a candidate, deriving shared-chiller coverage from readings."""
        readings = list(readings or ())
        cov = tuple(coverages) if coverages is not None else coverages_from_readings(readings, roster)
        if tariff_version is None:
            tariff_version = int(getattr(params, "tariff_version", 1))
        if step_index is None:
            step_index = int(getattr(params, "step_index", 0))
        if active_count is None:
            active_count = sum(1 for r in readings if _observation_state(r)[1])
        return HandoverCandidate(
            candidate_id=str(candidate_id), tariff_version=int(tariff_version), zone_key=str(zone_key),
            params=params, active_count=int(active_count), total_cooling_rt=float(total_cooling_rt),
            status=str(status), verdict_allowed=bool(verdict_allowed), step_index=int(step_index),
            coverages=cov, source=source, reduced=reduced,
        )

    def evaluate_candidate(
        self,
        candidate: HandoverCandidate,
        policy: HandoverPolicy,
        active_tariff_version: int | None = None,
    ) -> CandidateDecision:
        """Return the adopt/reject verdict and deterministic ranking score."""
        reasons: list[str] = []
        status = candidate.status.upper()
        if policy.require_committed and status not in ("COMMITTED", "FINALIZED"):
            reasons.append(f"status_{status.lower()}_not_committed")
        if (
            active_tariff_version is not None and policy.require_current_tariff
            and candidate.tariff_version != int(active_tariff_version)
        ):
            reasons.append(f"stale_tariff_version={candidate.tariff_version}!={active_tariff_version}")
        if policy.require_allowed_verdict and not candidate.verdict_allowed:
            reasons.append("drift_verdict_not_allowed")
        if candidate.active_count < policy.min_active_meters:
            reasons.append(f"active_count_{candidate.active_count}_below_{policy.min_active_meters}")

        coverage = candidate.coverage_ratio
        accounted = candidate.accounted_coverage_ratio
        if candidate.coverages:
            if coverage + 1e-12 < policy.min_floor_coverage_ratio:
                reasons.append(
                    f"floor_coverage_{coverage:.3f}_below_{policy.min_floor_coverage_ratio:.3f}"
                )
            weak_units = [
                c.group_key for c in candidate.coverages
                if c.active_coverage_ratio + 1e-12 < policy.min_unit_coverage_ratio
            ]
            if weak_units:
                reasons.append("shared_unit_coverage_below_threshold:" + ",".join(sorted(weak_units)))
        elif policy.min_floor_coverage_ratio > 0.0:
            reasons.append("missing_shared_chiller_coverage")

        adoptable = not reasons
        score = (
            coverage * 1000.0
            + accounted * 100.0 * policy.coverage_weights[1]
            + min(candidate.active_count, 10000) * 0.01
            + candidate.step_index * 0.001
            - candidate.incomplete_unit_count * 0.5
        )
        return CandidateDecision(
            candidate_id=candidate.candidate_id, adoptable=adoptable, score=round(score, 6),
            coverage_ratio=round(coverage, 9), accounted_coverage_ratio=round(accounted, 9),
            incomplete_unit_count=candidate.incomplete_unit_count,
            reasons=tuple(reasons) if reasons else ("accepted",),
            params=candidate.params if adoptable else None,
        )

    @staticmethod
    def _winner_key(candidate: HandoverCandidate, decision: CandidateDecision) -> tuple:
        return (
            -decision.coverage_ratio,
            -candidate.active_count,
            -candidate.step_index,
            -decision.score,
            candidate.candidate_id,
        )

    def adjudicate(
        self,
        candidates: Sequence[HandoverCandidate],
        policy: HandoverPolicy | None = None,
        shift_id: str = "shift-open",
        active_tariff_version: int | None = None,
        roster: Mapping[str, Sequence[str]] | None = None,
    ) -> HandoverReport:
        """Adjudicate all candidates and select the best adoptable parameter vector."""
        cfg = policy or HandoverPolicy()
        roster_norm = normalize_roster(roster)
        decisions = [self.evaluate_candidate(c, cfg, active_tariff_version) for c in candidates]
        by_id = {d.candidate_id: d for d in decisions}

        adoptable_pairs = [
            (c, by_id[c.candidate_id]) for c in candidates if by_id[c.candidate_id].adoptable
        ]
        selected_decision: CandidateDecision | None = None
        if adoptable_pairs:
            winner_candidate, selected_decision = min(
                adoptable_pairs, key=lambda pair: self._winner_key(pair[0], pair[1])
            )
        elif cfg.best_effort_fallback and candidates:
            best_candidate = min(candidates, key=lambda c: (-by_id[c.candidate_id].score, c.candidate_id))
            original = by_id[best_candidate.candidate_id]
            selected_decision = CandidateDecision(
                candidate_id=original.candidate_id, adoptable=False,
                score=original.score, coverage_ratio=original.coverage_ratio,
                accounted_coverage_ratio=original.accounted_coverage_ratio,
                incomplete_unit_count=original.incomplete_unit_count,
                reasons=original.reasons + ("best_effort_fallback",),
                params=best_candidate.params,
            )
            decisions = [
                selected_decision if d.candidate_id == selected_decision.candidate_id else d
                for d in decisions
            ]

        selected_id = selected_decision.candidate_id if selected_decision is not None else None
        selected_params = selected_decision.params if selected_decision is not None else None
        has_usable = bool(selected_decision is not None and selected_decision.adoptable)

        digest_payload = {
            "shift_id": shift_id,
            "policy": {
                "min_active_meters": cfg.min_active_meters,
                "min_floor_coverage_ratio": cfg.min_floor_coverage_ratio,
                "min_unit_coverage_ratio": cfg.min_unit_coverage_ratio,
                "require_committed": cfg.require_committed,
                "require_current_tariff": cfg.require_current_tariff,
                "require_allowed_verdict": cfg.require_allowed_verdict,
                "allow_partial_adoption": cfg.allow_partial_adoption,
                "best_effort_fallback": cfg.best_effort_fallback,
            },
            "decisions": [
                {"id": d.candidate_id, "adoptable": d.adoptable, "score": d.score, "reasons": list(d.reasons)}
                for d in decisions
            ],
            "selected": selected_id,
            "usable": has_usable,
        }
        digest = hashlib.sha256(
            json.dumps(digest_payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        ).hexdigest()

        return HandoverReport(
            shift_id=str(shift_id),
            tariff_version=int(active_tariff_version or (candidates[0].tariff_version if candidates else 1)),
            policy=cfg, candidates=tuple(candidates), decisions=tuple(decisions),
            selected_candidate_id=selected_id, selected_params=selected_params,
            has_usable_params=has_usable, adjudication_digest=digest, roster=roster_norm,
        )


# Service-name aliases for callers that prefer the subsystem-style naming.
ShiftHandoverService = HandoverAdjudicator
HandoverService = HandoverAdjudicator
ShiftHandoverAdjudicator = HandoverAdjudicator
