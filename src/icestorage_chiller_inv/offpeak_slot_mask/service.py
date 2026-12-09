"""Scale-safe tonnage normalization and zero-contribution maintenance masking."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Dict, List, Sequence, Tuple

from icestorage_chiller_inv.chiller_meter_feed.contracts import FeedBatch, SanitizedSlot

from .contracts import (
    MaskedScalingBatch,
    ScaledFloorSlot,
    ZoneScalingPolicy,
    ZoneScalingStats,
)

_HIGH_PRECISION_DIGITS = 56


class OffpeakSlotMaskService:
    """Applies maintenance slot zeroing and cancellation-safe scaling to meter slots."""

    def _canonical_slots(self, slots: Sequence[SanitizedSlot]) -> List[SanitizedSlot]:
        return sorted(slots, key=lambda s: s.canonical_key())

    def compute_zone_stats(
        self,
        slots: Sequence[SanitizedSlot],
        policy: ZoneScalingPolicy | None = None,
    ) -> ZoneScalingStats:
        """Compute scaling statistics across active slots without producing normalized vectors."""
        cfg = policy or ZoneScalingPolicy()
        ordered = self._canonical_slots(slots)
        active_rts = [s.cooling_rt for s in ordered if not s.is_masked and s.active_weight > 0.0]
        active_kws = [s.chiller_kw for s in ordered if not s.is_masked and s.active_weight > 0.0]
        anchor_rt, mean_rt, std_rt, max_dev_rt, deg_rt, _ = self._compute_normalized_vector(
            active_rts, cfg.variance_eps, cfg.use_population_variance
        )
        _, mean_kw, std_kw, _, deg_kw, _ = self._compute_normalized_vector(
            active_kws, cfg.variance_eps, cfg.use_population_variance
        )
        active_count = len(active_rts)
        masked_count = len(ordered) - active_count
        is_deg = active_count == 0 or deg_rt
        reason = "empty_active_bucket" if active_count == 0 else (
            "zero_variance_tonnage" if deg_rt else ("zero_variance_kw" if deg_kw else "")
        )
        return ZoneScalingStats(
            active_count=active_count,
            masked_count=masked_count,
            anchor_rt=anchor_rt,
            mean_rt=mean_rt,
            std_rt=std_rt,
            mean_kw=mean_kw,
            std_kw=std_kw,
            max_abs_dev_rt=max_dev_rt,
            is_degenerate=is_deg,
            degenerate_reason=reason,
        )

    def _compute_normalized_vector(
        self,
        values: Sequence[float],
        variance_eps: float,
        population: bool,
    ) -> Tuple[float, float, float, float, bool, List[float]]:
        """Compute moments and normalized vector in one high-precision pass."""
        count = len(values)
        if count == 0:
            return 0.0, 0.0, 0.0, 0.0, True, []

        with localcontext() as ctx:
            ctx.prec = _HIGH_PRECISION_DIGITS
            dec_vals = [Decimal(str(v)) for v in values]
            anchor_dec = dec_vals[0]
            shifted = [v - anchor_dec for v in dec_vals]
            mean_shift = sum(shifted, Decimal(0)) / Decimal(count)
            mean_dec = anchor_dec + mean_shift

            centered = [d - mean_shift for d in shifted]
            max_abs_dec = max(abs(c) for c in centered)
            if max_abs_dec == Decimal(0):
                return (
                    float(anchor_dec),
                    float(mean_dec),
                    0.0,
                    0.0,
                    True,
                    [0.0] * count,
                )

            scaled = [c / max_abs_dec for c in centered]
            denom = Decimal(count if population else max(1, count - 1))
            scaled_var = sum((s * s for s in scaled), Decimal(0)) / denom
            scaled_std = scaled_var.sqrt()
            std_dec = max_abs_dec * scaled_std

            eps_dec = Decimal(str(variance_eps))
            is_deg = scaled_std == Decimal(0) or (
                max_abs_dec <= eps_dec and std_dec <= eps_dec
            )
            if is_deg:
                norms = [0.0] * count
                std_out = 0.0 if scaled_std == Decimal(0) else float(std_dec)
            else:
                norms = [float(s / scaled_std) for s in scaled]
                std_out = float(std_dec)

            return (
                float(anchor_dec),
                float(mean_dec),
                std_out,
                float(max_abs_dec),
                is_deg,
                norms,
            )

    def normalize_batch(
        self,
        batch: FeedBatch,
        policy: ZoneScalingPolicy | None = None,
    ) -> MaskedScalingBatch:
        """Mask maintenance slots to zero and standardize active cooling tonnage."""
        cfg = policy or ZoneScalingPolicy()
        ordered = self._canonical_slots(batch.slots)

        active_indices: List[int] = []
        active_rts: List[float] = []
        active_kws: List[float] = []
        period_counts: Dict[str, int] = {"PEAK": 0, "FLAT": 0, "VALLEY": 0}

        for idx, slot in enumerate(ordered):
            if not slot.is_masked and slot.active_weight > 0.0:
                active_indices.append(idx)
                active_rts.append(slot.cooling_rt)
                active_kws.append(slot.chiller_kw)
                period_counts[slot.tou_period] = period_counts.get(slot.tou_period, 0) + 1

        anchor_rt, mean_rt, std_rt, max_dev_rt, deg_rt, norm_rts = self._compute_normalized_vector(
            active_rts,
            cfg.variance_eps,
            cfg.use_population_variance,
        )
        _, mean_kw, std_kw, _, deg_kw, norm_kws = self._compute_normalized_vector(
            active_kws,
            cfg.variance_eps,
            cfg.use_population_variance,
        )

        active_pos_map = {slot_idx: pos for pos, slot_idx in enumerate(active_indices)}
        scaled_slots: List[ScaledFloorSlot] = []

        for idx, slot in enumerate(ordered):
            if idx not in active_pos_map:
                scaled_slots.append(
                    ScaledFloorSlot(
                        plant_id=slot.plant_id,
                        floor_code=slot.floor_code,
                        unit_id=slot.unit_id,
                        interval_ts=slot.interval_ts,
                        seq_no=slot.seq_no,
                        tariff_version=slot.tariff_version,
                        tou_period=slot.tou_period,
                        raw_cooling_rt=0.0,
                        raw_chiller_kw=0.0,
                        normalized_rt=0.0,
                        normalized_kw=0.0,
                        tou_weighted_rt=0.0,
                        active_weight=0.0,
                        is_masked=True,
                    )
                )
            else:
                pos = active_pos_map[idx]
                period_w = cfg.weight_for_period(slot.tou_period)
                weighted_rt = slot.cooling_rt * period_w
                if not math.isfinite(weighted_rt):
                    weighted_rt = math.copysign(1e300, slot.cooling_rt)
                scaled_slots.append(
                    ScaledFloorSlot(
                        plant_id=slot.plant_id,
                        floor_code=slot.floor_code,
                        unit_id=slot.unit_id,
                        interval_ts=slot.interval_ts,
                        seq_no=slot.seq_no,
                        tariff_version=slot.tariff_version,
                        tou_period=slot.tou_period,
                        raw_cooling_rt=slot.cooling_rt,
                        raw_chiller_kw=slot.chiller_kw,
                        normalized_rt=norm_rts[pos],
                        normalized_kw=norm_kws[pos],
                        tou_weighted_rt=weighted_rt,
                        active_weight=slot.active_weight,
                        is_masked=False,
                    )
                )

        active_count = len(active_indices)
        masked_count = len(ordered) - active_count
        is_degenerate = active_count == 0 or deg_rt
        deg_reason = ""
        if active_count == 0:
            deg_reason = "empty_active_bucket"
        elif deg_rt:
            deg_reason = "zero_variance_tonnage"
        elif deg_kw:
            deg_reason = "zero_variance_kw"

        stats = ZoneScalingStats(
            active_count=active_count,
            masked_count=masked_count,
            anchor_rt=anchor_rt,
            mean_rt=mean_rt,
            std_rt=std_rt,
            mean_kw=mean_kw,
            std_kw=std_kw,
            max_abs_dev_rt=max_dev_rt,
            is_degenerate=is_degenerate,
            degenerate_reason=deg_reason,
        )
        return MaskedScalingBatch(
            batch_id=batch.batch_id,
            cutoff_ts=batch.cutoff_ts,
            slots=tuple(scaled_slots),
            stats=stats,
            period_counts=period_counts,
        )
