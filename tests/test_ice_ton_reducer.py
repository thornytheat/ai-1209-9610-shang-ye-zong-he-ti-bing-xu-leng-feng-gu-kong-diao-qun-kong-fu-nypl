"""Unit tests for M3 ice_ton_reducer."""

from __future__ import annotations

import random
import unittest

from icestorage_chiller_inv.chiller_meter_feed import (
    ChillerMeterFeedService,
    FeedPolicy,
    MeterReading,
)
from icestorage_chiller_inv.ice_ton_reducer import IceTonReducerService
from icestorage_chiller_inv.offpeak_slot_mask import OffpeakSlotMaskService


class TestIceTonReducer(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = ChillerMeterFeedService()
        self.mask = OffpeakSlotMaskService()
        self.reducer = IceTonReducerService()
        self.cutoff = 1_700_000_900
        self.policy = FeedPolicy(cutoff_ts=self.cutoff)

    def _build_slots(self, readings: list[MeterReading]):
        batch = self.feed.intake_readings(readings, self.policy)
        return self.mask.normalize_batch(batch).slots

    def _readings(self, n: int = 12) -> list[MeterReading]:
        return [
            MeterReading(
                plant_id="P1" if i % 2 == 0 else "P2",
                floor_code=f"F{i:02d}",
                unit_id="CH-1" if i % 3 else "ICE-1",
                interval_ts=self.cutoff - (i % 3) * 900,
                seq_no=i,
                tariff_version=1,
                tou_period=("VALLEY", "FLAT", "PEAK")[i % 3],
                cooling_rt=250.0 + i * 27.375,
                chiller_kw=52.0 + i * 5.625,
                is_offline=(i % 7 == 4),
            )
            for i in range(n)
        ]

    def test_single_item_micro_batch_full_batch_exact_equivalence(self) -> None:
        slots = self._build_slots(self._readings(15))
        full = self.reducer.reduce_shards(
            (self.reducer.summarize_slots(slots, shard_id="full"),)
        )
        single = self.reducer.reduce_slots_single_item(slots)

        micro_shards = [
            self.reducer.summarize_slots(slots[i : i + 4], shard_id=f"mb-{i}")
            for i in range(0, len(slots), 4)
        ]
        micro = self.reducer.reduce_shards(micro_shards)

        self.assertEqual(full.total_cooling_rt, single.total_cooling_rt)
        self.assertEqual(full.total_cooling_rt, micro.total_cooling_rt)
        self.assertEqual(full.variance_rt, single.variance_rt)
        self.assertEqual(full.variance_rt, micro.variance_rt)
        self.assertEqual(full.digest, single.digest)
        self.assertEqual(full.digest, micro.digest)

    def test_arbitrary_shuffle_and_multi_shard_tree_fold_parity(self) -> None:
        base = self._readings(16)
        slots_ref = self._build_slots(base)
        ref = self.reducer.reduce_shards((self.reducer.summarize_slots(slots_ref, shard_id="ref"),))

        shuffled = list(base)
        random.Random(99).shuffle(shuffled)
        slots_shuf = self._build_slots(shuffled)
        shards = [
            self.reducer.summarize_slots(slots_shuf[i : i + 3], shard_id=f"s-{i}")
            for i in range(0, len(slots_shuf), 3)
        ]
        random.Random(101).shuffle(shards)
        folded = self.reducer.reduce_shards(shards)

        self.assertEqual(ref.digest, folded.digest)
        self.assertEqual(ref.total_cooling_rt, folded.total_cooling_rt)
        self.assertEqual(ref.variance_rt, folded.variance_rt)

    def test_offline_padding_slots_leave_reduced_totals_and_digest_unchanged(self) -> None:
        base = [r for r in self._readings(8) if not r.is_offline]
        padded = base + [
            MeterReading("P9", f"PAD{i}", "CH-9", self.cutoff, 900 + i, 1, "PEAK", 50000.0, 9999.0, is_offline=True)
            for i in range(5)
        ]
        r_base = self.reducer.reduce_shards((self.reducer.summarize_slots(self._build_slots(base)),))
        r_pad = self.reducer.reduce_shards((self.reducer.summarize_slots(self._build_slots(padded)),))

        self.assertEqual(r_base.active_count, r_pad.active_count)
        self.assertEqual(r_base.total_cooling_rt, r_pad.total_cooling_rt)
        self.assertEqual(r_base.variance_rt, r_pad.variance_rt)
        self.assertEqual(r_pad.offline_count, 5)

    def test_large_offset_moments_stay_exact_across_shard_merges(self) -> None:
        offset_readings = [
            MeterReading("P1", f"F0{i}", "CH-1", self.cutoff, i, 1, "PEAK", 1e12 + d, 100.0)
            for i, d in enumerate((0.25, 0.75, 1.25, 1.75))
        ]
        slots = self._build_slots(offset_readings)
        shards = [self.reducer.summarize_slots((s,), shard_id=f"item-{i}") for i, s in enumerate(slots)]
        reduced = self.reducer.reduce_shards(shards)
        # Population variance of {0.25, 0.75, 1.25, 1.75} = 0.3125
        self.assertAlmostEqual(reduced.variance_rt, 0.3125, places=10)

    def test_late_shard_retraction_restores_exact_prior_state(self) -> None:
        slots = self._build_slots(self._readings(8))
        s1 = self.reducer.summarize_slots(slots[:4], shard_id="east-1", tariff_version=1)
        s2 = self.reducer.summarize_slots(slots[4:], shard_id="west-bad", tariff_version=1)

        prior = self.reducer.register_shard(s1)
        self.reducer.register_shard(s2)
        ret = self.reducer.retract_shard(tariff_version=1, shard_id="west-bad")

        self.assertTrue(ret.retracted)
        self.assertEqual(ret.remaining_shards, 1)
        self.assertEqual(ret.updated_zone.total_cooling_rt, prior.total_cooling_rt)
        self.assertEqual(ret.updated_zone.variance_rt, prior.variance_rt)
        self.assertEqual(ret.updated_zone.digest, prior.digest)

    def test_retracting_unknown_shard_is_safe_noop(self) -> None:
        ret = self.reducer.retract_shard(tariff_version=1, shard_id="missing-shard")
        self.assertFalse(ret.retracted)
        self.assertEqual(ret.updated_zone.active_count, 0)

    def test_isolate_tariff_version_purges_superseded_shards(self) -> None:
        slots_v1 = self._build_slots(self._readings(4))
        v2_readings = [
            MeterReading("P1", "F01", "CH-1", self.cutoff, 0, 2, "PEAK", 600.0, 120.0)
        ]
        slots_v2 = self._build_slots(v2_readings)
        self.reducer.register_shard(self.reducer.summarize_slots(slots_v1, shard_id="s1", tariff_version=1))
        self.reducer.register_shard(self.reducer.summarize_slots(slots_v2, shard_id="s2", tariff_version=2))

        purged = self.reducer.isolate_tariff_version(target_version=1)
        self.assertEqual(purged, [2])
        ret_v2 = self.reducer.retract_shard(tariff_version=2, shard_id="s2")
        self.assertFalse(ret_v2.retracted)


if __name__ == "__main__":
    unittest.main()
