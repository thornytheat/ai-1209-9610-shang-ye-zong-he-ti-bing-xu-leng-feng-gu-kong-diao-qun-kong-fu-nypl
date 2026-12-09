"""Order/split/scale invariance verifier and O(N) streaming memory/latency probe."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Any, Dict, List, Sequence

from icestorage_chiller_inv.chiller_meter_feed import (
    ChillerMeterFeedService,
    FeedPolicy,
    MeterReading,
)
from icestorage_chiller_inv.ice_ton_reducer import IceTonReducerService
from icestorage_chiller_inv.load_decay_accum import (
    DecayPolicy,
    LoadDecayAccumService,
    LoadModelParams,
)
from icestorage_chiller_inv.offpeak_slot_mask import (
    OffpeakSlotMaskService,
    ZoneScalingPolicy,
)

from .contracts import (
    MemoryLatencyProbe,
    ParityCheckCase,
    ParityReport,
    ScaleSweepReport,
)


class ChillOrderProbeService:
    """Verifies strict order/split/scale parity and measures linear streaming performance."""

    def __init__(self) -> None:
        self._feed = ChillerMeterFeedService()
        self._mask = OffpeakSlotMaskService()
        self._reducer = IceTonReducerService()
        self._accum = LoadDecayAccumService()

    def generate_synthetic_readings(
        self,
        count: int,
        seed: int = 9610,
        tariff_version: int = 1,
        cutoff_ts: int = 1_700_000_900,
        include_offline: bool = True,
        include_future: bool = False,
    ) -> List[MeterReading]:
        """Generate deterministic multi-floor ice-storage telemetry readings."""
        rng = random.Random(seed)
        plants = ("PLAZA-EAST", "PLAZA-WEST")
        floors = ("B2", "B1", "F01", "F03", "F06", "F10", "F14", "F18")
        units = ("CH-01", "CH-02", "ICE-01", "ICE-02")
        periods = ("VALLEY", "FLAT", "PEAK")

        readings: List[MeterReading] = []
        base_ts = cutoff_ts - 3600
        for idx in range(count):
            unit = units[(idx // 3) % len(units)]
            slot_ts = cutoff_ts + 900 if (include_future and idx % 17 == 16) else base_ts + ((idx % 4) * 900)
            is_offline = include_offline and (idx % 11 == 5)
            base_rt = 420.0 + (idx % 9) * 35.0 + rng.uniform(-12.5, 12.5)
            kw = base_rt * (0.21 + 0.03 * (idx % 3))
            readings.append(
                MeterReading(
                    plant_id=plants[idx % len(plants)],
                    floor_code=floors[(idx // 2) % len(floors)],
                    unit_id=unit,
                    interval_ts=slot_ts,
                    seq_no=idx,
                    tariff_version=tariff_version,
                    tou_period=periods[(idx // 5) % len(periods)],
                    cooling_rt=None if (include_offline and idx % 23 == 19) else base_rt,
                    chiller_kw=kw,
                    ice_melt_ratio=0.65 if "ICE" in unit else 0.15,
                    is_offline=is_offline,
                )
            )
        return readings

    def _run_mode(
        self,
        mode_name: str,
        readings: Sequence[MeterReading],
        policy: FeedPolicy,
        params: LoadModelParams,
        scaling_policy: ZoneScalingPolicy,
        decay_policy: DecayPolicy,
        micro_batch_size: int,
        shuffle_seed: int | None,
        shard_split: int,
    ) -> ParityCheckCase:
        items = list(readings)
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(items)

        if shard_split > 1:
            step = max(1, math.ceil(len(items) / shard_split))
            sub_feeds = [
                self._feed.intake_readings(items[i : i + step], policy=policy, batch_id=f"{mode_name}-sub-{i}")
                for i in range(0, len(items), step)
            ]
            feed_batch = self._feed.merge_feed_batches(sub_feeds, merged_batch_id=mode_name)
        else:
            feed_batch = self._feed.intake_readings(items, policy=policy, batch_id=mode_name)

        masked = self._mask.normalize_batch(feed_batch, policy=scaling_policy)
        slots = masked.slots

        if micro_batch_size == 1:
            reduced = self._reducer.reduce_slots_single_item(slots, zone_key="zone-all", tariff_version=params.tariff_version)
            grad_shards = [self._accum.compute_gradient_shard((slot,), params=params, shard_id=f"g-{i}") for i, slot in enumerate(slots)]
        elif 0 < micro_batch_size < max(1, len(slots)):
            plant_shards = [
                self._reducer.summarize_slots(slots[i : i + micro_batch_size], shard_id=f"mb-{i}", zone_key="zone-all", tariff_version=params.tariff_version)
                for i in range(0, len(slots), micro_batch_size)
            ]
            grad_shards = [
                self._accum.compute_gradient_shard(slots[i : i + micro_batch_size], params=params, shard_id=f"g-{i}")
                for i in range(0, len(slots), micro_batch_size)
            ]
            if shuffle_seed is not None:
                rng = random.Random(shuffle_seed + 1)
                rng.shuffle(plant_shards)
                rng.shuffle(grad_shards)
            reduced = self._reducer.reduce_shards(plant_shards, zone_key="zone-all", tariff_version=params.tariff_version)
        else:
            shard = self._reducer.summarize_masked_batch(masked, shard_id=f"{mode_name}-full", zone_key="zone-all", tariff_version=params.tariff_version)
            reduced = self._reducer.reduce_shards((shard,), zone_key="zone-all", tariff_version=params.tariff_version)
            grad_shards = [self._accum.compute_batch_gradient(masked, params=params)]

        up = self._accum.fold_and_apply(grad_shards, params=params, policy=decay_policy).updated_params
        return ParityCheckCase(
            mode_name, reduced.active_count, reduced.offline_count,
            reduced.total_cooling_rt, reduced.mean_cooling_rt, reduced.variance_rt,
            reduced.digest, up.cop_weight, up.ice_melt_bias, up.pump_head_gain,
        )

    def verify_order_and_split_parity(
        self,
        readings: Sequence[MeterReading],
        policy: FeedPolicy,
        params: LoadModelParams,
        micro_batch_size: int = 5,
        seed: int = 42,
    ) -> ParityReport:
        """Compare full-batch, single-item, micro-batch, and shuffled multi-shard paths."""
        scaling_cfg, decay_cfg = ZoneScalingPolicy(), DecayPolicy()
        mb = max(1, micro_batch_size)
        modes = (
            self._run_mode("full_batch", readings, policy, params, scaling_cfg, decay_cfg, 0, None, 1),
            self._run_mode("single_item", readings, policy, params, scaling_cfg, decay_cfg, 1, None, 1),
            self._run_mode("micro_batch", readings, policy, params, scaling_cfg, decay_cfg, mb, None, 1),
            self._run_mode("shuffled_multi_shard", readings, policy, params, scaling_cfg, decay_cfg, mb, seed, 3),
        )
        ref = modes[0]
        mismatches: List[str] = []
        max_rt_delta = max_var_delta = max_param_delta = 0.0
        for case in modes[1:]:
            rt_d = abs(case.total_cooling_rt - ref.total_cooling_rt)
            var_d = abs(case.variance_rt - ref.variance_rt)
            p_d = max(abs(case.cop_weight - ref.cop_weight), abs(case.ice_melt_bias - ref.ice_melt_bias), abs(case.pump_head_gain - ref.pump_head_gain))
            max_rt_delta, max_var_delta, max_param_delta = max(max_rt_delta, rt_d), max(max_var_delta, var_d), max(max_param_delta, p_d)
            if case.zone_digest != ref.zone_digest:
                mismatches.append(f"{case.mode_name}:digest_mismatch")
            if rt_d > 1e-12 or var_d > 1e-12 or p_d > 1e-12:
                mismatches.append(f"{case.mode_name}:numeric_delta")
        return ParityReport(len(mismatches) == 0, max_rt_delta, max_var_delta, max_param_delta, modes, tuple(mismatches))

    def verify_scale_and_offset_sweep(self, tariff_version: int = 1, cutoff_ts: int = 1_700_000_900) -> ScaleSweepReport:
        """Verify cancellation resistance, extreme-scale stability, degenerate guards, and padding."""
        policy = FeedPolicy(cutoff_ts=cutoff_ts)
        offset_readings = [
            MeterReading("P1", f"F0{i}", "CH-1", cutoff_ts, i, tariff_version, "PEAK", 1e12 + d, 100.0 + d)
            for i, d in enumerate((0.25, 0.75, 1.25))
        ]
        offset_masked = self._mask.normalize_batch(self._feed.intake_readings(offset_readings, policy))
        expected_std = math.sqrt(1.0 / 6.0)
        large_offset_ok = (not offset_masked.stats.is_degenerate) and abs(offset_masked.stats.std_rt - expected_std) < 1e-9

        tiny_readings = [MeterReading("P1", f"F0{i}", "CH-1", cutoff_ts, i, tariff_version, "VALLEY", v, v) for i, v in enumerate((1e-120, 2e-120, 3e-120))]
        huge_readings = [MeterReading("P1", f"F0{i}", "CH-1", cutoff_ts, i, tariff_version, "PEAK", v, v) for i, v in enumerate((1e120, 2e120, 3e120))]
        tiny_masked = self._mask.normalize_batch(self._feed.intake_readings(tiny_readings, policy), ZoneScalingPolicy(variance_eps=0.0))
        huge_masked = self._mask.normalize_batch(self._feed.intake_readings(huge_readings, policy))
        extreme_ok = (
            not tiny_masked.stats.is_degenerate and not huge_masked.stats.is_degenerate
            and all(math.isfinite(s.normalized_rt) for s in tiny_masked.slots + huge_masked.slots)
            and abs(tiny_masked.slots[0].normalized_rt - huge_masked.slots[0].normalized_rt) < 1e-9
        )

        const_readings = [MeterReading("P1", f"F0{i}", "CH-1", cutoff_ts, i, tariff_version, "FLAT", 350.0, 75.0) for i in range(3)]
        const_masked = self._mask.normalize_batch(self._feed.intake_readings(const_readings, policy))
        zero_var_ok = const_masked.stats.is_degenerate and all(s.normalized_rt == 0.0 for s in const_masked.slots)

        empty_readings = [MeterReading("P1", "F01", "CH-1", cutoff_ts, 0, tariff_version, "FLAT", 350.0, 75.0, is_offline=True)]
        empty_masked = self._mask.normalize_batch(self._feed.intake_readings(empty_readings, policy))
        empty_ok = empty_masked.stats.is_degenerate and empty_masked.stats.active_count == 0

        padded = offset_readings + [
            MeterReading("P1", f"PAD{i}", "CH-9", cutoff_ts, 100 + i, tariff_version, "FLAT", 99999.0, 99999.0, is_offline=True)
            for i in range(8)
        ]
        padded_masked = self._mask.normalize_batch(self._feed.intake_readings(padded, policy))
        padding_ok = (
            padded_masked.stats.active_count == offset_masked.stats.active_count
            and padded_masked.stats.mean_rt == offset_masked.stats.mean_rt
            and padded_masked.stats.std_rt == offset_masked.stats.std_rt
        )
        all_ok = large_offset_ok and extreme_ok and zero_var_ok and empty_ok and padding_ok
        return ScaleSweepReport(
            large_offset_ok, extreme_ok, zero_var_ok, empty_ok, padding_ok, all_ok,
            {"offset_std_rt": offset_masked.stats.std_rt, "expected_offset_std": expected_std, "tiny_norm_0": tiny_masked.slots[0].normalized_rt, "huge_norm_0": huge_masked.slots[0].normalized_rt},
        )

    def run_memory_latency_probe(self, item_counts: Sequence[int] = (100, 300, 600), seed: int = 9610) -> MemoryLatencyProbe:
        """Measure wall time and peak tracemalloc footprint across increasing batch sizes."""
        wall_ms: Dict[int, float] = {}
        peak_kib: Dict[int, float] = {}
        cutoff = 1_700_000_900
        policy, params = FeedPolicy(cutoff_ts=cutoff), LoadModelParams(tariff_version=1, step_index=0)
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            for count in item_counts:
                readings = self.generate_synthetic_readings(count, seed=seed, cutoff_ts=cutoff)
                tracemalloc.reset_peak()
                t0 = time.perf_counter()
                batch = self._feed.intake_readings(readings, policy=policy, batch_id=f"probe-{count}")
                masked = self._mask.normalize_batch(batch)
                shard = self._reducer.summarize_masked_batch(masked)
                self._reducer.reduce_shards((shard,))
                grad = self._accum.compute_batch_gradient(masked, params=params)
                self._accum.fold_and_apply((grad,), params=params)
                wall_ms[count] = round((time.perf_counter() - t0) * 1000.0, 3)
                peak_kib[count] = round(tracemalloc.get_traced_memory()[1] / 1024.0, 2)
        finally:
            if not was_tracing:
                tracemalloc.stop()
        per_item_us = max((wall_ms[n] * 1000.0 / max(1, n)) for n in item_counts)
        budget_n = self._budget_size(item_counts, 400)
        budget_wall = wall_ms.get(budget_n, max(wall_ms.values()))
        budget_peak = peak_kib.get(budget_n, max(peak_kib.values()))
        budget_ok = budget_wall <= 150.0 and budget_peak <= 4096.0
        return MemoryLatencyProbe(
            tuple(item_counts), wall_ms, peak_kib, round(per_item_us, 2), per_item_us < 5000.0,
            budget_items=400, budget_wall_ms=150.0, budget_peak_kib=4096.0,
            budget_wall_ms_actual=budget_wall, budget_peak_kib_actual=budget_peak, budget_ok=budget_ok,
        )

    @staticmethod
    def _budget_size(item_counts: Sequence[int], target: int) -> int:
        counts = tuple(item_counts)
        if target in counts:
            return target
        return max(counts)

    def run_full_calibration_budget(
        self, items: int = 400, seed: int = 9610, db_path: str | None = None
    ) -> Dict[str, Any]:
        """Measure end-to-end coordinator round calibration (WAL + meter ledger).

        Enforces the task budget: 400 meters within 150 ms wall time and 4 MiB
        tracemalloc peak. Uses a temporary file-backed SQLite store when no path
        is supplied so persistence cost is included.
        """
        import tempfile
        from pathlib import Path

        from icestorage_chiller_inv.coordinator import ChillerCalibrationCoordinator

        cutoff = 1_700_000_900
        readings = self.generate_synthetic_readings(
            items, seed=seed, tariff_version=1, cutoff_ts=cutoff, include_offline=True, include_future=True
        )
        tmpdir = None
        if db_path is None:
            tmpdir = tempfile.TemporaryDirectory(prefix="budget-")
            db_path = str(Path(tmpdir.name) / "budget_wal.sqlite3")
        coordinator = ChillerCalibrationCoordinator(db_path=db_path)
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            t0 = time.perf_counter()
            result = coordinator.calibrate_round(
                readings, cutoff, round_id="budget-round", zone_key="zone-all",
                expected_lock_rev=1, idempotency_key="budget-key",
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            _, peak = tracemalloc.get_traced_memory()
            peak_kib = peak / 1024.0
        finally:
            if not was_tracing:
                tracemalloc.stop()
            coordinator.close()
            if tmpdir is not None:
                tmpdir.cleanup()
        return {
            "items": items,
            "wall_ms": round(wall_ms, 3),
            "peak_kib": round(peak_kib, 2),
            "budget_wall_ms": 150.0,
            "budget_peak_kib": 4096.0,
            "wall_ok": wall_ms <= 150.0,
            "memory_ok": peak_kib <= 4096.0,
            "budget_ok": wall_ms <= 150.0 and peak_kib <= 4096.0,
            "total_cooling_rt": result["reduced"]["total_cooling_rt"],
            "active_count": result["reduced"]["active_count"],
        }
