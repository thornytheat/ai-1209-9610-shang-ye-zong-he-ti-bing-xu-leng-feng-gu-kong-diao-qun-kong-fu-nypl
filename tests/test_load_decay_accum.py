"""Unit tests for M4 load_decay_accum."""

from __future__ import annotations

import math
import random
import unittest

from icestorage_chiller_inv.chiller_meter_feed import (
    ChillerMeterFeedService,
    FeedPolicy,
    MeterReading,
)
from icestorage_chiller_inv.load_decay_accum import (
    DecayPolicy,
    LoadDecayAccumService,
    LoadModelParams,
    TariffMismatchError,
)
from icestorage_chiller_inv.offpeak_slot_mask import OffpeakSlotMaskService


class TestLoadDecayAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = ChillerMeterFeedService()
        self.mask = OffpeakSlotMaskService()
        self.accum = LoadDecayAccumService()
        self.cutoff = 1_700_000_900
        self.policy = FeedPolicy(cutoff_ts=self.cutoff)

    def _masked_batch(self, readings: list[MeterReading]):
        return self.mask.normalize_batch(self.feed.intake_readings(readings, self.policy))

    def _readings(self) -> list[MeterReading]:
        return [
            MeterReading("P1", f"F0{i}", "CH-1", self.cutoff, i, 1, ("VALLEY", "FLAT", "PEAK")[i % 3], 300.0 + i * 25.0, 60.0 + i * 7.5)
            for i in range(9)
        ]

    def test_micro_batch_gradient_accumulation_matches_full_batch(self) -> None:
        masked = self._masked_batch(self._readings())
        params = LoadModelParams(tariff_version=1, step_index=2)
        decay = DecayPolicy(learning_rate=0.03, decay_rate=0.005, max_grad_norm=10.0)

        full_grad = self.accum.compute_batch_gradient(masked, params=params, shard_id="full")
        full_step = self.accum.fold_and_apply((full_grad,), params=params, policy=decay)

        micro_grads = [
            self.accum.compute_gradient_shard(masked.slots[i : i + 2], params=params, shard_id=f"mb-{i}")
            for i in range(0, len(masked.slots), 2)
        ]
        micro_step = self.accum.fold_and_apply(micro_grads, params=params, policy=decay)

        self.assertEqual(full_step.updated_params, micro_step.updated_params)
        self.assertEqual(full_step.mean_loss, micro_step.mean_loss)

    def test_shuffled_gradient_shards_produce_identical_step_update(self) -> None:
        masked = self._masked_batch(self._readings())
        params = LoadModelParams(tariff_version=1, step_index=0)
        shards = [
            self.accum.compute_gradient_shard((slot,), params=params, shard_id=f"s-{i}")
            for i, slot in enumerate(masked.slots)
        ]
        res1 = self.accum.fold_and_apply(shards, params=params)
        shuffled = list(shards)
        random.Random(55).shuffle(shuffled)
        res2 = self.accum.fold_and_apply(shuffled, params=params)
        self.assertEqual(res1.updated_params, res2.updated_params)

    def test_exponent_scaled_norm_clipping_resists_extreme_magnitudes(self) -> None:
        clipped, raw_norm, clipped_norm, was_clipped = self.accum.scaled_norm_and_clip(
            (3e200, 4e200, 0.0), max_norm=12.0
        )
        self.assertTrue(was_clipped)
        self.assertEqual(clipped_norm, 12.0)
        self.assertTrue(all(math.isfinite(x) for x in clipped))
        self.assertAlmostEqual(math.hypot(*clipped), 12.0, places=9)
        self.assertTrue(math.isinf(raw_norm))

        tiny_vec, tiny_raw, tiny_clip, tiny_flag = self.accum.scaled_norm_and_clip(
            (3e-180, 4e-180, 0.0), max_norm=12.0
        )
        self.assertFalse(tiny_flag)
        self.assertAlmostEqual(tiny_raw, 5e-180, delta=1e-188)
        self.assertEqual(tiny_clip, tiny_raw)
        self.assertEqual(tiny_vec[0], 3e-180)

    def test_offline_masked_slots_contribute_zero_gradient(self) -> None:
        readings = self._readings()
        padded = readings + [
            MeterReading("P1", "PAD", "CH-9", self.cutoff, 99, 1, "PEAK", 8000.0, 2000.0, is_offline=True)
        ]
        m1 = self._masked_batch(readings)
        m2 = self._masked_batch(padded)
        params = LoadModelParams(tariff_version=1, step_index=0)
        r1 = self.accum.fold_and_apply((self.accum.compute_batch_gradient(m1, params),), params)
        r2 = self.accum.fold_and_apply((self.accum.compute_batch_gradient(m2, params),), params)
        self.assertEqual(r1.updated_params, r2.updated_params)

    def test_tariff_version_mismatch_rejected_before_step_update(self) -> None:
        masked = self._masked_batch(self._readings())
        params_v2 = LoadModelParams(tariff_version=2, step_index=0)
        with self.assertRaises(TariffMismatchError):
            self.accum.compute_batch_gradient(masked, params=params_v2)

    def test_rollback_to_checkpoint_purges_superseded_staged_shards(self) -> None:
        masked = self._masked_batch(self._readings())
        p1 = LoadModelParams(tariff_version=1, step_index=1, cop_weight=0.82)
        v2_readings = [MeterReading("P1", "F01", "CH-1", self.cutoff, 0, 2, "PEAK", 400.0, 80.0)]
        m_v2 = self._masked_batch(v2_readings)
        p2 = LoadModelParams(tariff_version=2, step_index=0)

        self.accum.stage_shard(self.accum.compute_batch_gradient(masked, p1, shard_id="v1"))
        self.accum.stage_shard(self.accum.compute_batch_gradient(m_v2, p2, shard_id="v2"))
        purged = self.accum.rollback_to_checkpoint(p1)
        self.assertEqual(purged, [2])
        self.assertEqual(self.accum.get_active_params(), p1)


if __name__ == "__main__":
    unittest.main()
