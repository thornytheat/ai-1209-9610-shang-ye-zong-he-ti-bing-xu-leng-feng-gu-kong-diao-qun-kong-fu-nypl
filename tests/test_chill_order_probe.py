"""Unit tests for M7 chill_order_probe."""

from __future__ import annotations

import unittest

from icestorage_chiller_inv.chill_order_probe import ChillOrderProbeService
from icestorage_chiller_inv.chiller_meter_feed import FeedPolicy, MeterReading
from icestorage_chiller_inv.coordinator import ChillerCalibrationCoordinator
from icestorage_chiller_inv.load_decay_accum import LoadModelParams
from icestorage_chiller_inv.tariff_drift_guard import TariffSchedule


class TestChillOrderProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.probe = ChillOrderProbeService()
        self.cutoff = 1_700_000_900

    def test_order_and_split_parity_across_all_four_execution_modes(self) -> None:
        readings = self.probe.generate_synthetic_readings(
            count=36, seed=9610, tariff_version=1, cutoff_ts=self.cutoff, include_offline=True, include_future=True
        )
        rep = self.probe.verify_order_and_split_parity(
            readings=readings,
            policy=FeedPolicy(cutoff_ts=self.cutoff),
            params=LoadModelParams(tariff_version=1, step_index=0),
            micro_batch_size=5,
            seed=77,
        )
        self.assertTrue(rep.all_equal, msg=f"mismatches={rep.mismatches}")
        self.assertEqual(len(rep.modes), 4)
        self.assertLessEqual(rep.max_rt_delta, 1e-12)
        self.assertLessEqual(rep.max_param_delta, 1e-12)

    def test_scale_and_offset_sweep_passes_all_numerical_guards(self) -> None:
        sweep = self.probe.verify_scale_and_offset_sweep(tariff_version=1, cutoff_ts=self.cutoff)
        self.assertTrue(sweep.large_offset_exact)
        self.assertTrue(sweep.extreme_scale_finite)
        self.assertTrue(sweep.zero_variance_guarded)
        self.assertTrue(sweep.empty_bucket_guarded)
        self.assertTrue(sweep.offline_padding_invariant)
        self.assertTrue(sweep.all_passed)

    def test_synthetic_generator_deterministic_across_repeated_calls(self) -> None:
        r1 = self.probe.generate_synthetic_readings(count=24, seed=1234, cutoff_ts=self.cutoff)
        r2 = self.probe.generate_synthetic_readings(count=24, seed=1234, cutoff_ts=self.cutoff)
        self.assertEqual(r1, r2)

    def test_parity_verifier_handles_empty_and_all_offline_batches(self) -> None:
        offline = [
            MeterReading("P1", f"F0{i}", "CH-1", self.cutoff, i, 1, "FLAT", 250.0, 50.0, is_offline=True)
            for i in range(4)
        ]
        rep = self.probe.verify_order_and_split_parity(
            readings=offline,
            policy=FeedPolicy(cutoff_ts=self.cutoff),
            params=LoadModelParams(1, 0),
        )
        self.assertTrue(rep.all_equal)
        self.assertEqual(rep.modes[0].active_count, 0)
        self.assertEqual(rep.modes[0].total_cooling_rt, 0.0)

    def test_memory_latency_probe_reports_bounded_linear_profile(self) -> None:
        mem_probe = self.probe.run_memory_latency_probe(item_counts=(50, 150, 300), seed=9610)
        self.assertEqual(mem_probe.sizes, (50, 150, 300))
        self.assertTrue(mem_probe.linear_scaling_ok)
        self.assertTrue(all(v > 0.0 for v in mem_probe.peak_kib_by_size.values()))

    def test_coordinator_parity_probe_respects_active_tariff_version(self) -> None:
        coord = ChillerCalibrationCoordinator(db_path=":memory:")
        try:
            coord.publish_tariff(TariffSchedule(version=2, peak_rate_cny=1.52), expected_lock_rev=1, idempotency_key="p2")
            out = coord.run_parity_probe(item_count=20, seed=55)
            self.assertTrue(out["parity"]["all_equal"])
            self.assertTrue(out["scale_sweep"]["all_passed"])
        finally:
            coord.close()


if __name__ == "__main__":
    unittest.main()
