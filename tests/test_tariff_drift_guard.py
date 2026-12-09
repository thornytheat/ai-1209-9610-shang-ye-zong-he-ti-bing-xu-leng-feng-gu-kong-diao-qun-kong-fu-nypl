"""Unit tests for M5 tariff_drift_guard."""

from __future__ import annotations

import math
import unittest

from icestorage_chiller_inv.chiller_meter_feed import (
    ChillerMeterFeedService,
    FeedPolicy,
    MeterReading,
)
from icestorage_chiller_inv.ice_ton_reducer import IceTonReducerService
from icestorage_chiller_inv.load_decay_accum import LoadModelParams
from icestorage_chiller_inv.offpeak_slot_mask import OffpeakSlotMaskService
from icestorage_chiller_inv.tariff_drift_guard import (
    StaleTariffFenceError,
    TariffDriftGuardService,
    TariffSchedule,
)


class TestTariffDriftGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = ChillerMeterFeedService()
        self.mask = OffpeakSlotMaskService()
        self.reducer = IceTonReducerService()
        self.sched_v1 = TariffSchedule(version=1)
        self.guard = TariffDriftGuardService(initial_schedule=self.sched_v1)
        self.cutoff = 1_700_000_900

    def _reduce_readings(self, readings: list[MeterReading], tariff_version: int = 1):
        batch = self.feed.intake_readings(readings, FeedPolicy(cutoff_ts=self.cutoff))
        masked = self.mask.normalize_batch(batch)
        shard = self.reducer.summarize_masked_batch(masked, tariff_version=tariff_version)
        return batch, masked, self.reducer.reduce_shards((shard,), tariff_version=tariff_version)

    def test_max_shifted_gate_score_resists_extreme_positive_and_negative_logits(self) -> None:
        high = self.guard.max_shifted_gate_score((1200.0, 1199.0, 50.0))
        low = self.guard.max_shifted_gate_score((-1200.0, -1201.0))
        self.assertTrue(math.isfinite(high))
        self.assertTrue(math.isfinite(low))
        self.assertAlmostEqual(high, 1200.0 + math.log(1.0 + math.exp(-1.0)), places=9)

    def test_thermal_spike_damping_compresses_sensor_faults_without_overflow(self) -> None:
        spike_readings = [
            MeterReading("P1", "F01", "CH-1", self.cutoff, 0, 1, "PEAK", 1e12, 200.0),
            MeterReading("P1", "F02", "CH-2", self.cutoff, 1, 1, "PEAK", 500.0, 100.0),
        ]
        _, masked, reduced = self._reduce_readings(spike_readings, tariff_version=1)
        verdict = self.guard.evaluate_zone_drift(
            reduced=reduced,
            params=LoadModelParams(tariff_version=1, step_index=1),
            period_counts=masked.period_counts,
        )
        self.assertTrue(verdict.spike_damped)
        self.assertTrue(math.isfinite(verdict.damped_tonnage_rt))
        self.assertLess(verdict.damped_tonnage_rt, 1e6)
        self.assertTrue(math.isfinite(verdict.anomaly_score))

    def test_stale_tariff_version_fenced_on_feed_batch_and_zone_eval(self) -> None:
        v2_sched = TariffSchedule(version=2, peak_rate_cny=1.55)
        self.guard.update_schedule(v2_sched)
        stale_readings = [
            MeterReading("P1", "F01", "CH-1", self.cutoff, 0, 1, "PEAK", 400.0, 80.0)
        ]
        batch, masked, reduced = self._reduce_readings(stale_readings, tariff_version=1)

        with self.assertRaises(StaleTariffFenceError):
            self.guard.verify_batch_tariff_fence(batch, strict=True)

        verdict = self.guard.evaluate_zone_drift(
            reduced=reduced,
            params=LoadModelParams(tariff_version=1, step_index=0),
            period_counts=masked.period_counts,
            strict_fence=False,
        )
        self.assertFalse(verdict.allowed)
        self.assertTrue(verdict.fenced_stale_version)
        self.assertEqual(verdict.active_version, 2)

    def test_rule_digest_mismatch_blocked_by_fence(self) -> None:
        readings = [MeterReading("P1", "F01", "CH-1", self.cutoff, 0, 1, "FLAT", 350.0, 70.0)]
        batch = self.feed.intake_readings(readings, FeedPolicy(cutoff_ts=self.cutoff))
        with self.assertRaises(StaleTariffFenceError):
            self.guard.verify_batch_tariff_fence(batch, expected_digest="0000bad0000", strict=True)

    def test_peak_valley_tariff_cost_weighting_and_ice_discount(self) -> None:
        peak_r = [MeterReading("P1", "F01", "CH-1", self.cutoff, 0, 1, "PEAK", 400.0, 100.0)]
        valley_r = [MeterReading("P1", "F01", "CH-1", self.cutoff, 0, 1, "VALLEY", 400.0, 100.0)]
        _, mp, rp = self._reduce_readings(peak_r)
        _, mv, rv = self._reduce_readings(valley_r)
        vp = self.guard.evaluate_zone_drift(rp, LoadModelParams(1, 0), mp.period_counts)
        vv = self.guard.evaluate_zone_drift(rv, LoadModelParams(1, 0), mv.period_counts)
        self.assertTrue(vp.allowed and vv.allowed)
        self.assertGreater(vp.estimated_tariff_cost_cny, vv.estimated_tariff_cost_cny)

    def test_reset_to_schedule_prunes_superseded_audit_events(self) -> None:
        v2 = TariffSchedule(version=2, peak_rate_cny=1.60)
        self.guard.update_schedule(v2)
        readings = [MeterReading("P1", "F01", "CH-1", self.cutoff, 0, 2, "PEAK", 400.0, 80.0)]
        _, masked, reduced = self._reduce_readings(readings, tariff_version=2)
        self.guard.evaluate_zone_drift(reduced, LoadModelParams(2, 0), masked.period_counts)

        pruned = self.guard.reset_to_schedule(self.sched_v1)
        self.assertGreaterEqual(pruned, 2)
        self.assertEqual(self.guard.active_schedule.version, 1)
        self.assertTrue(all(ev.tariff_version <= 1 for ev in self.guard.audit_log()))


if __name__ == "__main__":
    unittest.main()
