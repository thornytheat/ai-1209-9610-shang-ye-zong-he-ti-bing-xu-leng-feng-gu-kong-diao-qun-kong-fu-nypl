"""Unit tests for M6 bms_snapshot_wal and cross-module rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from icestorage_chiller_inv.bms_snapshot_wal import (
    BmsSnapshotWalService,
    OptimisticLockError,
    VersionConflictError,
)
from icestorage_chiller_inv.chiller_meter_feed import MeterReading
from icestorage_chiller_inv.coordinator import ChillerCalibrationCoordinator
from icestorage_chiller_inv.ice_ton_reducer import ExactMomentPair, ReducedZoneLoad
from icestorage_chiller_inv.load_decay_accum import LoadModelParams
from icestorage_chiller_inv.tariff_drift_guard import DriftVerdict, TariffSchedule


class TestBmsSnapshotWal(unittest.TestCase):
    def _dummy_reduced(self, tariff_version: int = 1, digest: str = "d1") -> ReducedZoneLoad:
        moments = ExactMomentPair(2, 0, "600", "120", "600", "300", "50", "60", "10")
        return ReducedZoneLoad(
            zone_key="zone-east",
            tariff_version=tariff_version,
            shard_count=1,
            active_count=2,
            offline_count=0,
            total_cooling_rt=600.0,
            total_chiller_kw=120.0,
            total_weighted_rt=600.0,
            mean_cooling_rt=300.0,
            variance_rt=25.0,
            mean_chiller_kw=60.0,
            variance_kw=5.0,
            digest=digest,
            moments=moments,
        )

    def _dummy_verdict(self, tariff_version: int = 1) -> DriftVerdict:
        return DriftVerdict(
            zone_key="zone-east",
            tariff_version=tariff_version,
            active_version=tariff_version,
            rule_digest="abc",
            allowed=True,
            fenced_stale_version=False,
            spike_damped=False,
            anomaly_score=1.2,
            damped_tonnage_rt=300.0,
            estimated_tariff_cost_cny=100.0,
            reason="ok",
        )

    def test_file_backed_sqlite_enables_wal_mode_and_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "bms.sqlite3"
            store = BmsSnapshotWalService(db_path=db_path)
            try:
                state = store.ensure_initialized()
                self.assertEqual(state.wal_mode.lower(), "wal")
                self.assertEqual(state.active_version, 1)
                self.assertEqual(state.lock_rev, 1)
            finally:
                store.close()

    def test_begin_immediate_optimistic_lock_rejects_stale_revision(self) -> None:
        store = BmsSnapshotWalService(":memory:")
        try:
            store.ensure_initialized()
            receipt = store.commit_calibration_step(
                shard_id="s1",
                reduced=self._dummy_reduced(1),
                new_params=LoadModelParams(1, 1, 0.84),
                verdict=self._dummy_verdict(1),
                expected_lock_rev=1,
                idempotency_key="k1",
            )
            self.assertEqual(receipt.new_lock_rev, 2)
            with self.assertRaises(OptimisticLockError):
                store.commit_calibration_step(
                    shard_id="s2",
                    reduced=self._dummy_reduced(1),
                    new_params=LoadModelParams(1, 2, 0.83),
                    verdict=self._dummy_verdict(1),
                    expected_lock_rev=1,
                    idempotency_key="k2",
                )
        finally:
            store.close()

    def test_idempotency_key_deduplicates_commit_without_double_step(self) -> None:
        store = BmsSnapshotWalService(":memory:")
        try:
            store.ensure_initialized()
            r1 = store.commit_calibration_step(
                shard_id="s1",
                reduced=self._dummy_reduced(1),
                new_params=LoadModelParams(1, 1, 0.84),
                verdict=self._dummy_verdict(1),
                expected_lock_rev=1,
                idempotency_key="idem-same",
            )
            r2 = store.commit_calibration_step(
                shard_id="s1",
                reduced=self._dummy_reduced(1),
                new_params=LoadModelParams(1, 1, 0.84),
                verdict=self._dummy_verdict(1),
                expected_lock_rev=1,
                idempotency_key="idem-same",
            )
            self.assertFalse(r1.deduplicated)
            self.assertTrue(r2.deduplicated)
            self.assertEqual(r1.new_lock_rev, r2.new_lock_rev)
            self.assertEqual(store.get_state().lock_rev, 2)
        finally:
            store.close()

    def test_idempotency_key_cross_operation_reuse_raises_conflict(self) -> None:
        store = BmsSnapshotWalService(":memory:")
        try:
            store.ensure_initialized()
            store.commit_calibration_step(
                shard_id="s1",
                reduced=self._dummy_reduced(1),
                new_params=LoadModelParams(1, 1),
                verdict=self._dummy_verdict(1),
                expected_lock_rev=1,
                idempotency_key="shared-key",
            )
            with self.assertRaises(VersionConflictError):
                store.retract_committed_shard("s1", 1, expected_lock_rev=2, idempotency_key="shared-key")
        finally:
            store.close()

    def test_late_shard_retraction_persisted_in_ledger_and_audit_trail(self) -> None:
        store = BmsSnapshotWalService(":memory:")
        try:
            store.ensure_initialized()
            store.commit_calibration_step(
                shard_id="s1",
                reduced=self._dummy_reduced(1),
                new_params=LoadModelParams(1, 1),
                verdict=self._dummy_verdict(1),
                expected_lock_rev=1,
                idempotency_key="k1",
            )
            ret = store.retract_committed_shard("s1", 1, expected_lock_rev=2, idempotency_key="ret-1")
            self.assertTrue(ret.existed)
            self.assertEqual(store.get_state().committed_shard_count, 0)
            events = [e.event_type for e in store.list_audit_trail()]
            self.assertIn("shard_retracted", events)
        finally:
            store.close()

    def test_tariff_version_rollback_marks_superseded_records_rolled_back(self) -> None:
        store = BmsSnapshotWalService(":memory:")
        try:
            store.ensure_initialized()
            p1 = LoadModelParams(1, 1, cop_weight=0.81)
            store.commit_calibration_step("s1", self._dummy_reduced(1), p1, self._dummy_verdict(1), 1, "k1")
            st2 = store.publish_tariff_version(TariffSchedule(version=2, peak_rate_cny=1.6), 2, "pub-2")
            store.commit_calibration_step("s2", self._dummy_reduced(2), LoadModelParams(2, 1, 0.77), self._dummy_verdict(2), st2.lock_rev, "k2")

            rb = store.rollback_tariff_version(target_version=1, expected_lock_rev=4, idempotency_key="rb-1")
            self.assertEqual(rb.from_version, 2)
            self.assertEqual(rb.to_version, 1)
            self.assertEqual(rb.rolled_back_shards, 1)
            self.assertEqual(rb.restored_params, p1)
            self.assertEqual(store.get_state().active_version, 1)
        finally:
            store.close()

    def test_coordinator_rollback_propagates_across_wal_guard_accum_and_reducer(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            coord = ChillerCalibrationCoordinator(db_path=Path(tmpdir) / "coord.sqlite3")
            try:
                cutoff = 1_700_000_900
                r_v1 = [
                    MeterReading("P1", "F01", "CH-1", cutoff, 0, 1, "PEAK", 300.0, 60.0),
                    MeterReading("P1", "F02", "CH-2", cutoff, 1, 1, "VALLEY", 400.0, 80.0),
                ]
                res_v1 = coord.calibrate_batch(r_v1, cutoff, "sh-v1", "zone-a", 1, "c-v1")
                st_v2 = coord.publish_tariff(TariffSchedule(version=2, peak_rate_cny=1.5), res_v1["receipt"]["new_lock_rev"], "p-v2")
                r_v2 = [
                    MeterReading("P1", "F01", "CH-1", cutoff, 2, 2, "PEAK", 500.0, 110.0),
                    MeterReading("P1", "F02", "CH-2", cutoff, 3, 2, "PEAK", 650.0, 140.0),
                ]
                res_v2 = coord.calibrate_batch(r_v2, cutoff, "sh-v2", "zone-a", st_v2.lock_rev, "c-v2")

                rb = coord.rollback_tariff(1, res_v2["receipt"]["new_lock_rev"], "rb-coord")
                iso = rb["propagated_isolation"]
                self.assertEqual(iso["accum_versions_purged"], [])
                self.assertEqual(iso["reducer_versions_purged"], [2])
                self.assertGreaterEqual(iso["guard_events_pruned"], 1)
                self.assertEqual(coord.guard_service.active_schedule.version, 1)
                self.assertEqual(coord.accum_service.get_active_params().tariff_version, 1)
                self.assertEqual(coord.accum_service.get_active_params().step_index, 1)
            finally:
                coord.close()


if __name__ == "__main__":
    unittest.main()
