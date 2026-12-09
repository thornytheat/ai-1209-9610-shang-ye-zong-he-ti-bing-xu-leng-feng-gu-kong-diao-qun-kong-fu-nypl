"""Unit tests for M1 chiller_meter_feed."""

from __future__ import annotations

import math
import random
import unittest

from icestorage_chiller_inv.chiller_meter_feed import (
    ChillerMeterFeedService,
    FeedPolicy,
    MeterReading,
)


class TestChillerMeterFeed(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ChillerMeterFeedService()
        self.cutoff = 1_700_000_900
        self.policy = FeedPolicy(cutoff_ts=self.cutoff)

    def _sample_readings(self) -> list[MeterReading]:
        return [
            MeterReading("P1", "F03", "CH-02", 1_700_000_000, 1, 1, "PEAK", 410.5, 92.1, 0.2),
            MeterReading("P1", "F01", "CH-01", 1_700_000_000, 0, 1, "VALLEY", 300.0, 62.4, 0.7),
            MeterReading("P2", "F05", "ICE-01", 1_700_000_900, 2, 1, "FLAT", 280.25, 51.0, 0.85),
            MeterReading("P2", "B1", "CH-03", 1_700_000_900, 3, 1, "PEAK", 512.75, 118.5, 0.1),
        ]

    def test_canonical_ordering_independent_of_arrival_permutation(self) -> None:
        base = self._sample_readings()
        b1 = self.svc.intake_readings(base, self.policy, batch_id="ord")
        shuffled = list(base)
        random.Random(17).shuffle(shuffled)
        b2 = self.svc.intake_readings(shuffled, self.policy, batch_id="ord")
        self.assertEqual(b1.slots, b2.slots)
        self.assertEqual(self.svc.compute_feed_digest(b1), self.svc.compute_feed_digest(b2))

    def test_offline_floor_padding_zero_weight_and_reason(self) -> None:
        readings = self._sample_readings() + [
            MeterReading("P1", "F12", "CH-09", 1_700_000_000, 9, 1, "PEAK", 9999.0, 8888.0, is_offline=True)
        ]
        batch = self.svc.intake_readings(readings, self.policy)
        offline_slots = [s for s in batch.slots if s.floor_code == "F12"]
        self.assertEqual(len(offline_slots), 1)
        slot = offline_slots[0]
        self.assertTrue(slot.is_masked)
        self.assertEqual(slot.active_weight, 0.0)
        self.assertEqual(slot.cooling_rt, 0.0)
        self.assertEqual(slot.chiller_kw, 0.0)
        self.assertEqual(slot.mask_reason, "offline_floor")

    def test_missing_sentinel_nan_inf_none_masked(self) -> None:
        bad = [
            MeterReading("P1", "F01", "CH-01", self.cutoff, 0, 1, "FLAT", None, 40.0),
            MeterReading("P1", "F02", "CH-01", self.cutoff, 1, 1, "FLAT", float("nan"), 40.0),
            MeterReading("P1", "F03", "CH-01", self.cutoff, 2, 1, "FLAT", 200.0, float("inf")),
            MeterReading("P1", "F04", "CH-01", self.cutoff, 3, 1, "FLAT", -9999.0, 40.0),
            MeterReading("P1", "F05", "CH-01", self.cutoff, 4, 1, "FLAT", 250.0, 50.0),
        ]
        batch = self.svc.intake_readings(bad, self.policy)
        rep = self.svc.summarize_intake(batch)
        self.assertEqual(rep.active_count, 1)
        self.assertEqual(rep.sentinel_masked_count, 4)
        for slot in batch.slots:
            self.assertTrue(math.isfinite(slot.cooling_rt))
            self.assertTrue(math.isfinite(slot.chiller_kw))

    def test_future_interval_quarantine_prevents_horizon_leakage(self) -> None:
        readings = self._sample_readings() + [
            MeterReading("P1", "F09", "CH-01", self.cutoff + 900, 10, 1, "PEAK", 700.0, 150.0)
        ]
        batch = self.svc.intake_readings(readings, self.policy)
        self.assertEqual(len(batch.slots), 4)
        self.assertEqual(len(batch.future_quarantined), 1)
        self.assertEqual(batch.future_quarantined[0].floor_code, "F09")

    def test_micro_batch_split_and_merge_roundtrip_digest_invariant(self) -> None:
        batch = self.svc.intake_readings(self._sample_readings(), self.policy, batch_id="rt")
        chunks = self.svc.split_micro_batches(batch, max_items_per_batch=2)
        self.assertEqual(len(chunks), 2)
        merged = self.svc.merge_feed_batches(list(reversed(chunks)), merged_batch_id="rt")
        self.assertEqual(merged.slots, batch.slots)
        self.assertEqual(self.svc.compute_feed_digest(merged), self.svc.compute_feed_digest(batch))

    def test_duplicate_canonical_keys_deduplicated_deterministically(self) -> None:
        dup = [
            MeterReading("P1", "F01", "CH-01", self.cutoff, 0, 1, "PEAK", 300.0, 60.0),
            MeterReading("P1", "F01", "CH-01", self.cutoff, 0, 1, "PEAK", 300.0, 60.0),
        ]
        batch = self.svc.intake_readings(dup, self.policy)
        self.assertEqual(len(batch.slots), 1)
        self.assertEqual(batch.duplicate_dropped, 1)


if __name__ == "__main__":
    unittest.main()
