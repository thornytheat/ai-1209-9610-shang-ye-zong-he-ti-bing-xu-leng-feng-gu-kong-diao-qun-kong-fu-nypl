"""Unit tests for M2 offpeak_slot_mask."""

from __future__ import annotations

import math
import random
import unittest

from icestorage_chiller_inv.chiller_meter_feed import (
    ChillerMeterFeedService,
    FeedPolicy,
    MeterReading,
)
from icestorage_chiller_inv.offpeak_slot_mask import (
    OffpeakSlotMaskService,
    ZoneScalingPolicy,
)


class TestOffpeakSlotMask(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = ChillerMeterFeedService()
        self.mask = OffpeakSlotMaskService()
        self.cutoff = 1_700_000_900
        self.policy = FeedPolicy(cutoff_ts=self.cutoff)

    def test_maintenance_floor_zero_contribution_to_mean_and_std(self) -> None:
        active = [
            MeterReading("P1", "F01", "CH-1", self.cutoff, 0, 1, "PEAK", 200.0, 40.0),
            MeterReading("P1", "F02", "CH-1", self.cutoff, 1, 1, "VALLEY", 400.0, 80.0),
        ]
        padded = active + [
            MeterReading("P1", "F03", "CH-9", self.cutoff, 2, 1, "FLAT", 10000.0, 5000.0, is_offline=True),
            MeterReading("P1", "F04", "CH-9", self.cutoff, 3, 1, "FLAT", None, 5000.0),
        ]
        m_active = self.mask.normalize_batch(self.feed.intake_readings(active, self.policy))
        m_padded = self.mask.normalize_batch(self.feed.intake_readings(padded, self.policy))

        self.assertEqual(m_active.stats.mean_rt, m_padded.stats.mean_rt)
        self.assertEqual(m_active.stats.std_rt, m_padded.stats.std_rt)
        self.assertEqual(m_padded.stats.masked_count, 2)
        for slot in m_padded.slots:
            if slot.is_masked:
                self.assertEqual(slot.active_weight, 0.0)
                self.assertEqual(slot.normalized_rt, 0.0)
                self.assertEqual(slot.tou_weighted_rt, 0.0)

    def test_large_offset_cancellation_protection_preserves_subtonnage_variance(self) -> None:
        readings = [
            MeterReading("P1", "F01", "CH-1", self.cutoff, 0, 1, "PEAK", 1e12 + 0.25, 100.0 + 0.1),
            MeterReading("P1", "F02", "CH-1", self.cutoff, 1, 1, "PEAK", 1e12 + 0.75, 100.0 + 0.3),
            MeterReading("P1", "F03", "CH-1", self.cutoff, 2, 1, "PEAK", 1e12 + 1.25, 100.0 + 0.5),
        ]
        masked = self.mask.normalize_batch(self.feed.intake_readings(readings, self.policy))
        self.assertFalse(masked.stats.is_degenerate)
        expected_std = math.sqrt(1.0 / 6.0)
        self.assertAlmostEqual(masked.stats.std_rt, expected_std, places=10)
        self.assertAlmostEqual(masked.slots[0].normalized_rt, -math.sqrt(1.5), places=9)
        self.assertAlmostEqual(masked.slots[1].normalized_rt, 0.0, places=9)
        self.assertAlmostEqual(masked.slots[2].normalized_rt, math.sqrt(1.5), places=9)

    def test_extreme_scale_overflow_and_underflow_resistance(self) -> None:
        tiny = [
            MeterReading("P1", f"F0{i}", "CH-1", self.cutoff, i, 1, "VALLEY", v, v)
            for i, v in enumerate((1e-120, 2e-120, 3e-120))
        ]
        huge = [
            MeterReading("P1", f"F0{i}", "CH-1", self.cutoff, i, 1, "PEAK", v, v)
            for i, v in enumerate((1e120, 2e120, 3e120))
        ]
        m_tiny = self.mask.normalize_batch(
            self.feed.intake_readings(tiny, self.policy),
            policy=ZoneScalingPolicy(variance_eps=0.0),
        )
        m_huge = self.mask.normalize_batch(self.feed.intake_readings(huge, self.policy))

        self.assertFalse(m_tiny.stats.is_degenerate)
        self.assertFalse(m_huge.stats.is_degenerate)
        for s_t, s_h in zip(m_tiny.slots, m_huge.slots):
            self.assertTrue(math.isfinite(s_t.normalized_rt))
            self.assertTrue(math.isfinite(s_h.normalized_rt))
            self.assertAlmostEqual(s_t.normalized_rt, s_h.normalized_rt, places=9)

    def test_zero_variance_bucket_emits_degenerate_zero_scores(self) -> None:
        const = [
            MeterReading("P1", f"F0{i}", "CH-1", self.cutoff, i, 1, "FLAT", 450.0, 90.0)
            for i in range(4)
        ]
        masked = self.mask.normalize_batch(self.feed.intake_readings(const, self.policy))
        self.assertTrue(masked.stats.is_degenerate)
        self.assertEqual(masked.stats.degenerate_reason, "zero_variance_tonnage")
        self.assertTrue(all(s.normalized_rt == 0.0 and s.normalized_kw == 0.0 for s in masked.slots))

    def test_empty_active_bucket_returns_safe_degenerate_stats(self) -> None:
        offline_only = [
            MeterReading("P1", "F01", "CH-1", self.cutoff, 0, 1, "FLAT", 300.0, 60.0, is_offline=True)
        ]
        masked = self.mask.normalize_batch(self.feed.intake_readings(offline_only, self.policy))
        self.assertTrue(masked.stats.is_degenerate)
        self.assertEqual(masked.stats.active_count, 0)
        self.assertEqual(masked.stats.degenerate_reason, "empty_active_bucket")

    def test_normalization_invariant_to_slot_arrival_shuffle(self) -> None:
        readings = [
            MeterReading("P1", f"F0{i}", "CH-1", self.cutoff, i, 1, "PEAK", 300.0 + i * 17.3, 60.0 + i * 3.1)
            for i in range(8)
        ]
        shuffled = list(readings)
        random.Random(31).shuffle(shuffled)
        m1 = self.mask.normalize_batch(self.feed.intake_readings(readings, self.policy))
        m2 = self.mask.normalize_batch(self.feed.intake_readings(shuffled, self.policy))
        self.assertEqual(m1.stats, m2.stats)
        self.assertEqual(m1.slots, m2.slots)


if __name__ == "__main__":
    unittest.main()
