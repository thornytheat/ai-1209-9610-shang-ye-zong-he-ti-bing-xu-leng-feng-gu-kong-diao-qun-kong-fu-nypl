"""Order-invariant thermal-load reduction, shard folding, and late-shard retraction."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
from typing import Dict, Iterable, List, Sequence, Tuple

from icestorage_chiller_inv.offpeak_slot_mask.contracts import (
    MaskedScalingBatch,
    ScaledFloorSlot,
)

from .contracts import (
    ExactMomentPair,
    PlantShardContribution,
    ReducedZoneLoad,
    RetractionResult,
)

_REDUCER_PREC = 80
_ZERO_KEY: Tuple[int, int, str, str, str, int] = (0, 0, "", "", "", 0)


class IceTonReducerService:
    """Deterministic cross-plant load reducer supporting canonical folding and retraction."""

    def __init__(self) -> None:
        self._registry: Dict[int, Dict[str, PlantShardContribution]] = {}
        self._retracted_ids: Dict[int, set[str]] = {}

    def clear(self) -> None:
        """Reset all in-memory shard registries."""
        self._registry.clear()
        self._retracted_ids.clear()

    def _empty_moments(self, offline_count: int = 0) -> ExactMomentPair:
        return ExactMomentPair(0, offline_count, "0", "0", "0", "0", "0", "0", "0")

    def summarize_slots(
        self,
        slots: Sequence[ScaledFloorSlot],
        shard_id: str = "shard-0",
        zone_key: str = "zone-all",
        tariff_version: int = 1,
    ) -> PlantShardContribution:
        """Build an exact canonicalized PlantShardContribution from scaled floor slots."""
        ordered = sorted(slots, key=lambda s: s.canonical_key())
        if not ordered:
            return PlantShardContribution(shard_id, zone_key, tariff_version, _ZERO_KEY, _ZERO_KEY, self._empty_moments(0), ())

        with localcontext() as ctx:
            ctx.prec = _REDUCER_PREC
            active_count = offline_count = 0
            sum_rt = sum_kw = sum_w_rt = mean_rt = m2_rt = mean_kw = m2_kw = Decimal(0)

            for slot in ordered:
                if slot.is_masked or slot.active_weight <= 0.0:
                    offline_count += 1
                    continue
                active_count += 1
                rt_d = Decimal(str(slot.raw_cooling_rt))
                kw_d = Decimal(str(slot.raw_chiller_kw))
                sum_rt += rt_d
                sum_kw += kw_d
                sum_w_rt += Decimal(str(slot.tou_weighted_rt))

                n_d = Decimal(active_count)
                d_rt = rt_d - mean_rt
                mean_rt += d_rt / n_d
                m2_rt += d_rt * (rt_d - mean_rt)
                d_kw = kw_d - mean_kw
                mean_kw += d_kw / n_d
                m2_kw += d_kw * (kw_d - mean_kw)

            moments = ExactMomentPair(
                active_count, offline_count, str(sum_rt), str(sum_kw), str(sum_w_rt),
                str(mean_rt), str(m2_rt), str(mean_kw), str(m2_kw),
            )

        keys = tuple(s.canonical_key() for s in ordered)
        return PlantShardContribution(shard_id, zone_key, tariff_version, keys[0], keys[-1], moments, keys)

    def summarize_masked_batch(
        self,
        batch: MaskedScalingBatch,
        shard_id: str | None = None,
        zone_key: str = "zone-all",
        tariff_version: int | None = None,
    ) -> PlantShardContribution:
        """Convert a MaskedScalingBatch into a PlantShardContribution."""
        sid = shard_id or batch.batch_id
        t_ver = tariff_version if tariff_version is not None else (batch.slots[0].tariff_version if batch.slots else 1)
        return self.summarize_slots(batch.slots, shard_id=sid, zone_key=zone_key, tariff_version=t_ver)

    def merge_moments(self, left: ExactMomentPair, right: ExactMomentPair) -> ExactMomentPair:
        """Associatively merge two high-precision moment pairs."""
        tot_off = left.offline_count + right.offline_count
        if left.active_count == 0 and right.active_count == 0:
            return self._empty_moments(tot_off)
        if left.active_count == 0:
            return ExactMomentPair(
                right.active_count, tot_off, right.sum_rt_str, right.sum_kw_str,
                right.sum_weighted_rt_str, right.mean_rt_str, right.m2_rt_str, right.mean_kw_str, right.m2_kw_str,
            )
        if right.active_count == 0:
            return ExactMomentPair(
                left.active_count, tot_off, left.sum_rt_str, left.sum_kw_str,
                left.sum_weighted_rt_str, left.mean_rt_str, left.m2_rt_str, left.mean_kw_str, left.m2_kw_str,
            )

        with localcontext() as ctx:
            ctx.prec = _REDUCER_PREC
            na, nb = Decimal(left.active_count), Decimal(right.active_count)
            n_tot = na + nb
            sum_rt = Decimal(left.sum_rt_str) + Decimal(right.sum_rt_str)
            sum_kw = Decimal(left.sum_kw_str) + Decimal(right.sum_kw_str)
            sum_w = Decimal(left.sum_weighted_rt_str) + Decimal(right.sum_weighted_rt_str)

            ma_rt, mb_rt = Decimal(left.mean_rt_str), Decimal(right.mean_rt_str)
            d_rt = mb_rt - ma_rt
            mean_rt = ma_rt + d_rt * (nb / n_tot)
            m2_rt = Decimal(left.m2_rt_str) + Decimal(right.m2_rt_str) + (d_rt * d_rt) * (na * nb / n_tot)

            ma_kw, mb_kw = Decimal(left.mean_kw_str), Decimal(right.mean_kw_str)
            d_kw = mb_kw - ma_kw
            mean_kw = ma_kw + d_kw * (nb / n_tot)
            m2_kw = Decimal(left.m2_kw_str) + Decimal(right.m2_kw_str) + (d_kw * d_kw) * (na * nb / n_tot)

            return ExactMomentPair(
                left.active_count + right.active_count, tot_off, str(sum_rt), str(sum_kw), str(sum_w),
                str(mean_rt), str(m2_rt), str(mean_kw), str(m2_kw),
            )

    def _finalize_reduced_zone(
        self, zone_key: str, tariff_version: int, shard_count: int, moments: ExactMomentPair
    ) -> ReducedZoneLoad:
        with localcontext() as ctx:
            ctx.prec = _REDUCER_PREC
            active = moments.active_count
            tot_rt = float(Decimal(moments.sum_rt_str))
            tot_kw = float(Decimal(moments.sum_kw_str))
            tot_w = float(Decimal(moments.sum_weighted_rt_str))
            mean_rt = float(Decimal(moments.mean_rt_str)) if active > 0 else 0.0
            mean_kw = float(Decimal(moments.mean_kw_str)) if active > 0 else 0.0
            var_rt = float(Decimal(moments.m2_rt_str) / Decimal(active)) if active > 0 else 0.0
            var_kw = float(Decimal(moments.m2_kw_str) / Decimal(active)) if active > 0 else 0.0

        payload = f"{zone_key}|{tariff_version}|{active}|{moments.offline_count}|{tot_rt:.12g}|{tot_kw:.12g}|{tot_w:.12g}|{mean_rt:.12g}|{var_rt:.12g}"
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return ReducedZoneLoad(
            zone_key, tariff_version, shard_count, active, moments.offline_count,
            tot_rt, tot_kw, tot_w, mean_rt, var_rt, mean_kw, var_kw, digest, moments,
        )

    def reduce_shards(
        self, shards: Iterable[PlantShardContribution], zone_key: str = "zone-all", tariff_version: int = 1
    ) -> ReducedZoneLoad:
        """Fold unordered plant shards in deterministic canonical order."""
        active_shards = sorted((s for s in shards if not s.is_retracted), key=lambda s: (s.min_key, s.max_key, s.shard_id))
        acc = self._empty_moments(0)
        for shard in active_shards:
            acc = self.merge_moments(acc, shard.moments)
        return self._finalize_reduced_zone(zone_key, tariff_version, len(active_shards), acc)

    def reduce_slots_single_item(
        self, slots: Sequence[ScaledFloorSlot], zone_key: str = "zone-all", tariff_version: int = 1
    ) -> ReducedZoneLoad:
        """Stream one slot at a time in canonical order and fold into ReducedZoneLoad."""
        ordered = sorted(slots, key=lambda s: s.canonical_key())
        single_shards = [
            self.summarize_slots((slot,), shard_id=f"item-{i}", zone_key=zone_key, tariff_version=tariff_version)
            for i, slot in enumerate(ordered)
        ]
        return self.reduce_shards(single_shards, zone_key=zone_key, tariff_version=tariff_version)

    def register_shard(self, shard: PlantShardContribution) -> ReducedZoneLoad:
        """Register or update a shard in the active version registry and return reduced load."""
        ver = shard.tariff_version
        self._retracted_ids.setdefault(ver, set()).discard(shard.shard_id)
        bucket = self._registry.setdefault(ver, {})
        bucket[shard.shard_id] = shard
        return self.reduce_shards(bucket.values(), zone_key=shard.zone_key, tariff_version=ver)

    def retract_shard(self, tariff_version: int, shard_id: str, zone_key: str = "zone-all") -> RetractionResult:
        """Retract a late or erroneous shard without residual floating-point drift."""
        bucket = self._registry.setdefault(tariff_version, {})
        existed = shard_id in bucket
        if existed:
            bucket.pop(shard_id)
            self._retracted_ids.setdefault(tariff_version, set()).add(shard_id)
        updated = self.reduce_shards(bucket.values(), zone_key=zone_key, tariff_version=tariff_version)
        return RetractionResult(shard_id, tariff_version, existed, len(bucket), updated)

    def isolate_tariff_version(self, target_version: int) -> List[int]:
        """Purge shard registries for versions strictly newer than target_version during rollback."""
        purged = [ver for ver in list(self._registry.keys()) if ver > target_version]
        for ver in purged:
            self._registry.pop(ver, None)
            self._retracted_ids.pop(ver, None)
        return sorted(purged)
