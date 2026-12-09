"""Overflow-safe thermal spike damping and stale tariff-version fencing."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from icestorage_chiller_inv.chiller_meter_feed.contracts import FeedBatch
from icestorage_chiller_inv.ice_ton_reducer.contracts import ReducedZoneLoad
from icestorage_chiller_inv.load_decay_accum.contracts import LoadModelParams

from .contracts import (
    DriftVerdict,
    GuardAuditEvent,
    StaleTariffFenceError,
    TariffSchedule,
)


class TariffDriftGuardService:
    """Enforces tariff version fencing and overflow-safe thermal anomaly damping."""

    def __init__(self, initial_schedule: TariffSchedule | None = None) -> None:
        self._active_schedule: TariffSchedule = initial_schedule or TariffSchedule(version=1)
        self._audit_events: List[GuardAuditEvent] = []
        self._seq: int = 0

    @property
    def active_schedule(self) -> TariffSchedule:
        """Return currently enforced tariff schedule."""
        return self._active_schedule

    def update_schedule(self, schedule: TariffSchedule) -> None:
        """Activate a new tariff schedule version."""
        self._active_schedule = schedule
        self._record_event(
            event_type="schedule_activated",
            tariff_version=schedule.version,
            zone_key="*",
            allowed=True,
            anomaly_score=0.0,
            detail=f"digest={schedule.rule_digest()}",
        )

    def reset_to_schedule(self, schedule: TariffSchedule) -> int:
        """Rollback active tariff fence to target schedule and prune superseded audit states."""
        kept = [ev for ev in self._audit_events if ev.tariff_version <= schedule.version]
        pruned_count = len(self._audit_events) - len(kept)
        self._audit_events = kept
        self._active_schedule = schedule
        self._record_event(
            event_type="schedule_rollback",
            tariff_version=schedule.version,
            zone_key="*",
            allowed=True,
            anomaly_score=0.0,
            detail=f"pruned={pruned_count}|digest={schedule.rule_digest()}",
        )
        return pruned_count

    def audit_log(self) -> Tuple[GuardAuditEvent, ...]:
        """Return immutable snapshot of guard audit events."""
        return tuple(self._audit_events)

    def _record_event(
        self,
        event_type: str,
        tariff_version: int,
        zone_key: str,
        allowed: bool,
        anomaly_score: float,
        detail: str,
    ) -> None:
        self._seq += 1
        self._audit_events.append(
            GuardAuditEvent(
                seq=self._seq,
                event_type=event_type,
                tariff_version=tariff_version,
                zone_key=zone_key,
                allowed=allowed,
                anomaly_score=anomaly_score,
                detail=detail,
            )
        )

    def max_shifted_gate_score(self, scores: Sequence[float]) -> float:
        """Compute max-shifted exponential gate score safely across extreme magnitudes."""
        if not scores:
            return 0.0
        finite_scores = [float(s) for s in scores if math.isfinite(s)]
        if not finite_scores:
            return self._active_schedule.max_anomaly_score
        peak = max(finite_scores)
        shifted_sum = sum(math.exp(max(-700.0, s - peak)) for s in finite_scores)
        return peak + math.log(max(1e-300, shifted_sum))

    def damp_tonnage_spike(self, raw_tonnage_rt: float, schedule: TariffSchedule) -> Tuple[float, bool]:
        """Smoothly compress thermal spikes above spike_softcap_rt without overflow."""
        if not math.isfinite(raw_tonnage_rt):
            return schedule.spike_softcap_rt, True
        abs_rt = abs(raw_tonnage_rt)
        cap = schedule.spike_softcap_rt
        if abs_rt <= cap:
            return raw_tonnage_rt, False
        excess = abs_rt - cap
        damped_mag = cap + cap * math.log1p(excess / cap)
        if not math.isfinite(damped_mag):
            damped_mag = cap * 20.0
        return math.copysign(damped_mag, raw_tonnage_rt), True

    def verify_batch_tariff_fence(
        self,
        batch: FeedBatch,
        expected_digest: str | None = None,
        strict: bool = True,
    ) -> bool:
        """Ensure every active slot in FeedBatch matches the active tariff version fence."""
        active_ver = self._active_schedule.version
        active_digest = self._active_schedule.rule_digest()
        if expected_digest is not None and expected_digest != active_digest:
            self._record_event(
                event_type="digest_mismatch",
                tariff_version=active_ver,
                zone_key=batch.batch_id,
                allowed=False,
                anomaly_score=0.0,
                detail=f"expected={expected_digest}|active={active_digest}",
            )
            if strict:
                raise StaleTariffFenceError(
                    f"tariff digest mismatch: expected={expected_digest}, active={active_digest}"
                )
            return False

        bad_versions = sorted(
            {s.tariff_version for s in batch.slots if not s.is_masked and s.tariff_version != active_ver}
        )
        if bad_versions:
            self._record_event(
                event_type="stale_tariff_fence",
                tariff_version=bad_versions[0],
                zone_key=batch.batch_id,
                allowed=False,
                anomaly_score=0.0,
                detail=f"bad_versions={bad_versions}|active={active_ver}",
            )
            if strict:
                raise StaleTariffFenceError(
                    f"batch {batch.batch_id} carries non-active tariff versions {bad_versions} != {active_ver}"
                )
            return False
        return True

    def evaluate_zone_drift(
        self,
        reduced: ReducedZoneLoad,
        params: LoadModelParams,
        period_counts: Dict[str, int] | None = None,
        strict_fence: bool = False,
    ) -> DriftVerdict:
        """Evaluate reduced zone load against tariff fence and overflow-safe spike gate."""
        sched = self._active_schedule
        digest = sched.rule_digest()

        if reduced.tariff_version != sched.version or params.tariff_version != sched.version:
            reason = (
                f"stale_tariff_version: zone={reduced.tariff_version}, "
                f"params={params.tariff_version}, active={sched.version}"
            )
            self._record_event(
                event_type="stale_tariff_fence",
                tariff_version=reduced.tariff_version,
                zone_key=reduced.zone_key,
                allowed=False,
                anomaly_score=0.0,
                detail=reason,
            )
            if strict_fence:
                raise StaleTariffFenceError(reason)
            return DriftVerdict(
                zone_key=reduced.zone_key,
                tariff_version=reduced.tariff_version,
                active_version=sched.version,
                rule_digest=digest,
                allowed=False,
                fenced_stale_version=True,
                spike_damped=False,
                anomaly_score=0.0,
                damped_tonnage_rt=0.0,
                estimated_tariff_cost_cny=0.0,
                reason=reason,
            )

        damped_mean_rt, spike_damped = self.damp_tonnage_spike(reduced.mean_cooling_rt, sched)

        cap_ratio = abs(reduced.mean_cooling_rt) / sched.max_zone_tonnage_rt
        cop_ratio = abs(params.cop_weight) + abs(params.pump_head_gain)
        logit_load = min(100.0, math.log1p(cap_ratio))
        logit_var = min(100.0, math.log1p(math.sqrt(max(0.0, reduced.variance_rt)) / sched.max_zone_tonnage_rt))
        logit_param = min(100.0, 0.25 * cop_ratio)
        anomaly_score = self.max_shifted_gate_score((logit_load, logit_var, logit_param))

        counts = period_counts or {"PEAK": 1, "FLAT": 1, "VALLEY": 1}
        total_slots = max(1, sum(counts.values()))
        blended_rate = (
            counts.get("PEAK", 0) * sched.peak_rate_cny
            + counts.get("FLAT", 0) * sched.flat_rate_cny
            + counts.get("VALLEY", 0) * sched.valley_rate_cny
        ) / total_slots
        ice_discount = 1.0 - 0.18 * sched.ice_melt_priority
        est_cost = max(0.0, reduced.total_chiller_kw) * blended_rate * ice_discount

        allowed = anomaly_score <= sched.max_anomaly_score
        reason = "ok" if allowed else f"anomaly_score_exceeded:{anomaly_score:.4f}>{sched.max_anomaly_score:.4f}"
        if spike_damped and allowed:
            reason = "ok_spike_damped"

        self._record_event(
            event_type="drift_evaluated",
            tariff_version=sched.version,
            zone_key=reduced.zone_key,
            allowed=allowed,
            anomaly_score=anomaly_score,
            detail=reason,
        )
        return DriftVerdict(
            zone_key=reduced.zone_key,
            tariff_version=reduced.tariff_version,
            active_version=sched.version,
            rule_digest=digest,
            allowed=allowed,
            fenced_stale_version=False,
            spike_damped=spike_damped,
            anomaly_score=anomaly_score,
            damped_tonnage_rt=damped_mean_rt,
            estimated_tariff_cost_cny=est_cost,
            reason=reason,
        )
