"""Deterministic meter intake, offline padding masking, and horizon isolation."""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, List, Sequence

from .contracts import (
    FeedBatch,
    FeedPolicy,
    MeterReading,
    SanitizedSlot,
    ZoneIntakeReport,
    is_finite_reading,
)


class ChillerMeterFeedService:
    """Processes raw chiller/ice-tank readings into canonical, horizon-safe batches."""

    def _masked_slot(self, reading: MeterReading, reason: str) -> SanitizedSlot:
        return SanitizedSlot(
            reading.plant_id, reading.floor_code, reading.unit_id, reading.interval_ts,
            reading.seq_no, reading.tariff_version, reading.tou_period,
            0.0, 0.0, 0.0, 0.0, True, reason,
        )

    def sanitize_reading(self, reading: MeterReading, policy: FeedPolicy) -> SanitizedSlot:
        """Convert one raw meter reading into a masked or active SanitizedSlot."""
        if reading.is_offline:
            return self._masked_slot(reading, "offline_floor")

        if not is_finite_reading(reading.cooling_rt, policy.missing_sentinel) or not is_finite_reading(reading.chiller_kw, policy.missing_sentinel):
            return self._masked_slot(reading, "missing_sentinel")

        rt_val = float(reading.cooling_rt)  # type: ignore[arg-type]
        kw_val = float(reading.chiller_kw)  # type: ignore[arg-type]

        if not policy.allow_negative_cooling and (rt_val < 0.0 or kw_val < 0.0):
            return self._masked_slot(reading, "negative_clamp")
        if abs(rt_val) > policy.max_abs_tonnage or abs(kw_val) > policy.max_abs_tonnage:
            return self._masked_slot(reading, "range_exceeded")

        melt_ratio = reading.ice_melt_ratio if math.isfinite(reading.ice_melt_ratio) else 0.0
        melt_ratio = max(0.0, min(1.0, float(melt_ratio)))
        return SanitizedSlot(
            reading.plant_id, reading.floor_code, reading.unit_id, reading.interval_ts,
            reading.seq_no, reading.tariff_version, reading.tou_period,
            rt_val, kw_val, melt_ratio, 1.0, False, "",
        )

    def _dedup_slots(self, slots: Sequence[SanitizedSlot]) -> tuple[List[SanitizedSlot], int]:
        deduped: List[SanitizedSlot] = []
        seen = set()
        dropped = 0
        for slot in slots:
            key = slot.canonical_key()
            if key in seen:
                dropped += 1
                continue
            seen.add(key)
            deduped.append(slot)
        return deduped, dropped

    def intake_readings(
        self, readings: Iterable[MeterReading], policy: FeedPolicy, batch_id: str = "batch-default"
    ) -> FeedBatch:
        """Ingest unordered readings, quarantine future intervals, and sort canonically."""
        sanitized: List[SanitizedSlot] = []
        future: List[MeterReading] = []
        for item in readings:
            if item.interval_ts > policy.cutoff_ts:
                future.append(item)
            else:
                sanitized.append(self.sanitize_reading(item, policy))

        sanitized.sort(key=lambda s: s.canonical_key())
        future.sort(key=lambda r: r.canonical_key())

        dup_dropped = 0
        if policy.dedup_canonical_keys and sanitized:
            sanitized, dup_dropped = self._dedup_slots(sanitized)

        return FeedBatch(batch_id, policy.cutoff_ts, tuple(sanitized), tuple(future), dup_dropped)

    def split_micro_batches(self, batch: FeedBatch, max_items_per_batch: int) -> tuple[FeedBatch, ...]:
        """Partition a canonical FeedBatch into deterministic micro-batches."""
        if max_items_per_batch < 1:
            raise ValueError("max_items_per_batch must be >= 1")
        if not batch.slots:
            return (FeedBatch(f"{batch.batch_id}#0", batch.cutoff_ts, (), batch.future_quarantined, batch.duplicate_dropped),)
        chunks: List[FeedBatch] = []
        for idx in range(0, len(batch.slots), max_items_per_batch):
            future = batch.future_quarantined if idx == 0 else ()
            dup = batch.duplicate_dropped if idx == 0 else 0
            chunks.append(FeedBatch(f"{batch.batch_id}#{idx // max_items_per_batch}", batch.cutoff_ts, batch.slots[idx : idx + max_items_per_batch], future, dup))
        return tuple(chunks)

    def merge_feed_batches(
        self, batches: Sequence[FeedBatch], merged_batch_id: str = "batch-merged", dedup_keys: bool = True
    ) -> FeedBatch:
        """Merge unordered micro-batches back into one canonical FeedBatch."""
        if not batches:
            return FeedBatch(merged_batch_id, 0, ())
        cutoff_ts = min(b.cutoff_ts for b in batches)
        all_slots: List[SanitizedSlot] = []
        all_future: List[MeterReading] = []
        dup_dropped = sum(b.duplicate_dropped for b in batches)
        for batch in batches:
            all_slots.extend(s for s in batch.slots if s.interval_ts <= cutoff_ts)
            all_future.extend(batch.future_quarantined)
        all_slots.sort(key=lambda s: s.canonical_key())
        all_future.sort(key=lambda r: r.canonical_key())
        if dedup_keys and all_slots:
            all_slots, extra_dup = self._dedup_slots(all_slots)
            dup_dropped += extra_dup
        return FeedBatch(merged_batch_id, cutoff_ts, tuple(all_slots), tuple(all_future), dup_dropped)

    def compute_feed_digest(self, batch: FeedBatch) -> str:
        """Compute deterministic SHA-256 digest over canonicalized slots."""
        hasher = hashlib.sha256()
        hasher.update(f"cutoff={batch.cutoff_ts};".encode("utf-8"))
        for s in batch.slots:
            line = f"{s.tariff_version}|{s.interval_ts}|{s.plant_id}|{s.floor_code}|{s.unit_id}|{s.seq_no}|{s.cooling_rt!r}|{s.chiller_kw!r}|{s.active_weight!r}|{s.is_masked}\n"
            hasher.update(line.encode("utf-8"))
        return hasher.hexdigest()

    def summarize_intake(self, batch: FeedBatch) -> ZoneIntakeReport:
        """Build an intake audit report distinguishing active, offline, and sentinel counts."""
        active = offline = sentinel = 0
        for s in batch.slots:
            if not s.is_masked and s.active_weight > 0.0:
                active += 1
            elif s.mask_reason == "offline_floor":
                offline += 1
            else:
                sentinel += 1
        total = len(batch.slots) + len(batch.future_quarantined) + batch.duplicate_dropped
        return ZoneIntakeReport(
            batch.batch_id, total, active, offline, sentinel,
            len(batch.future_quarantined), batch.duplicate_dropped, self.compute_feed_digest(batch),
        )
