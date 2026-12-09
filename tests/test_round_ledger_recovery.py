"""Regression tests for the restart-safe meter ledger, round split parity, recovery,
concurrent idempotent retry, and the 400-meter / 150 ms / 4 MiB budget."""

from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
import threading
import tracemalloc
import unittest

from icestorage_chiller_inv.bms_snapshot_wal import BmsSnapshotWalService
from icestorage_chiller_inv.chill_order_probe import ChillOrderProbeService
from icestorage_chiller_inv.chiller_meter_feed import MeterReading
from icestorage_chiller_inv.coordinator import ChillerCalibrationCoordinator
from icestorage_chiller_inv.http_api import ChillerHttpRouter
from icestorage_chiller_inv.shift_handover import HandoverPolicy


CUTOFF = 1_700_000_900


def _readings(count: int = 120, seed: int = 20261209) -> list[MeterReading]:
    return ChillOrderProbeService().generate_synthetic_readings(
        count, seed=seed, tariff_version=1, cutoff_ts=CUTOFF, include_offline=True, include_future=True
    )


class TestRoundSplitParity(unittest.TestCase):
    def test_shuffled_split_round_matches_full_batch_params_digest_and_ledger(self) -> None:
        readings = _readings(120)
        with tempfile.TemporaryDirectory() as tmpdir:
            ref = ChillerCalibrationCoordinator(db_path=Path(tmpdir) / "ref.sqlite3")
            try:
                full = ref.calibrate_batch(readings, CUTOFF, "full-shard", "zone-main", 1, "full-key")
            finally:
                ref.close()

            split = ChillerCalibrationCoordinator(db_path=Path(tmpdir) / "split.sqlite3")
            try:
                shuffled = list(readings)
                random.Random(4242).shuffle(shuffled)
                for idx in range(0, len(shuffled), 13):
                    split.receive_round_batch(
                        shuffled[idx : idx + 13], CUTOFF,
                        round_id="round-parity", batch_id=f"chunk-{idx}", zone_key="zone-main",
                        idempotency_key=f"receive-{idx}",
                    )
                result = split.finalize_round("round-parity", idempotency_key="finalize-key")

                self.assertEqual(result["updated_params"], full["updated_params"])
                self.assertEqual(result["reduced"]["digest"], full["reduced"]["digest"])
                self.assertEqual(result["reduced"]["total_cooling_rt"], full["reduced"]["total_cooling_rt"])
                self.assertAlmostEqual(
                    result["ledger"]["total_cooling_rt"], full["reduced"]["total_cooling_rt"], places=9
                )
                self.assertEqual(result["receipt"]["new_lock_rev"], 2)
                self.assertEqual(result["receipt"]["step_index"], 1)
            finally:
                split.close()

    def test_arbitrary_chunk_sizes_and_delivery_permutations_are_invariant(self) -> None:
        readings = _readings(80, seed=7)
        with tempfile.TemporaryDirectory() as tmpdir:
            reference = ChillerCalibrationCoordinator(db_path=Path(tmpdir) / "ref.sqlite3")
            try:
                ref_result = reference.calibrate_round(
                    readings, CUTOFF, round_id="one-shot", expected_lock_rev=1, idempotency_key="one"
                )
            finally:
                reference.close()

            for chunk_size, shuffle_seed in ((1, 1), (3, 2), (7, 3), (37, 4), (80, 5)):
                coord = ChillerCalibrationCoordinator(db_path=Path(tmpdir) / f"split-{chunk_size}-{shuffle_seed}.sqlite3")
                try:
                    items = list(readings)
                    random.Random(shuffle_seed).shuffle(items)
                    for idx in range(0, len(items), chunk_size):
                        coord.receive_round_batch(
                            items[idx : idx + chunk_size], CUTOFF,
                            round_id="r", batch_id=f"b-{chunk_size}-{idx}",
                        )
                    out = coord.finalize_round("r", idempotency_key=f"fin-{chunk_size}-{shuffle_seed}")
                    self.assertEqual(out["updated_params"], ref_result["updated_params"],
                                     msg=f"chunk={chunk_size} seed={shuffle_seed}")
                    self.assertEqual(out["reduced"]["digest"], ref_result["reduced"]["digest"])
                finally:
                    coord.close()

    def test_duplicate_canonical_meters_across_batches_are_booked_once(self) -> None:
        base = [
            MeterReading("P1", "F01", "CH-1", CUTOFF, 0, 1, "PEAK", 300.0, 60.0),
            MeterReading("P1", "F02", "CH-1", CUTOFF, 1, 1, "FLAT", 250.0, 50.0),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            coord = ChillerCalibrationCoordinator(db_path=Path(tmpdir) / "dup.sqlite3")
            try:
                coord.receive_round_batch(base, CUTOFF, round_id="dup-round", batch_id="b1")
                # Same meters delivered again in a later micro-batch (retried split).
                coord.receive_round_batch(base + [
                    MeterReading("P1", "F03", "CH-2", CUTOFF, 2, 1, "VALLEY", 200.0, 40.0)
                ], CUTOFF, round_id="dup-round", batch_id="b2")
                summary = coord.ledger_report(round_id="dup-round")
                # 3 distinct canonical meters; the two repeated keys are deduped by the ledger unique key.
                self.assertEqual(summary["meter_count"], 3)
                result = coord.finalize_round("dup-round", idempotency_key="fin-dup")
                self.assertAlmostEqual(result["reduced"]["total_cooling_rt"], 750.0, places=6)
            finally:
                coord.close()


class TestRestartLedgerAndRecovery(unittest.TestCase):
    def test_restart_after_legacy_calibration_keeps_reported_cold_tons(self) -> None:
        readings = ChillOrderProbeService().generate_synthetic_readings(
            40, seed=11, tariff_version=1, cutoff_ts=CUTOFF, include_offline=True, include_future=False
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "restart.sqlite3"
            first = ChillerCalibrationCoordinator(db_path=db_path)
            try:
                committed = first.calibrate_batch(readings, CUTOFF, "shard-legacy", "zone-main", 1, "k-legacy")
                expected_rt = committed["reduced"]["total_cooling_rt"]
            finally:
                first.close()

            restarted = ChillerCalibrationCoordinator(db_path=db_path)
            try:
                report = restarted.ledger_report()
                self.assertAlmostEqual(report["total_cooling_rt"], expected_rt, places=9)
                self.assertEqual(report["meter_count"], len(readings))
                self.assertEqual(restarted.current_state().lock_rev, 2)
                # The in-memory reducer registry is rebuilt too, so retraction still sees the shard.
                ret = restarted.retract_shard(
                    "shard-legacy", 1, restarted.current_state().lock_rev, "retract-after-restart", "zone-main"
                )
                self.assertEqual(ret["updated_total_cooling_rt"], 0.0)
            finally:
                restarted.close()

    def test_restart_after_split_round_keeps_ledger_and_finalizes_consistently(self) -> None:
        readings = _readings(60, seed=12)
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "round-restart.sqlite3"
            coord = ChillerCalibrationCoordinator(db_path=db_path)
            try:
                for idx in range(0, len(readings), 10):
                    coord.receive_round_batch(
                        readings[idx : idx + 10], CUTOFF, round_id="R", batch_id=f"b{idx}", zone_key="zone-main"
                    )
            finally:
                coord.close()

            resumed = ChillerCalibrationCoordinator(db_path=db_path)
            try:
                recovery = resumed.recover()
                self.assertIn("R", recovery["open_rounds"])
                ledger_before = resumed.ledger_report(round_id="R")
                self.assertGreater(ledger_before["total_cooling_rt"], 0.0)
                result = resumed.resume_round("R", idempotency_key="resume-fin")
                self.assertEqual(result["round_status"], "FINALIZED")
                self.assertAlmostEqual(
                    result["ledger"]["total_cooling_rt"], ledger_before["total_cooling_rt"], places=9
                )
            finally:
                resumed.close()

    def test_interrupted_receive_then_new_coordinator_recovers_confirmed_meters(self) -> None:
        readings = ChillOrderProbeService().generate_synthetic_readings(
            50, seed=13, tariff_version=1, cutoff_ts=CUTOFF, include_offline=True, include_future=False
        )[:40]
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "interrupt.sqlite3"
            crashed = ChillerCalibrationCoordinator(db_path=db_path)
            try:
                ack = crashed.receive_round_batch(
                    readings, CUTOFF, round_id="INT", batch_id="confirmed-0", zone_key="zone-main"
                )
                self.assertEqual(ack["ack"]["booked"], 40)
            finally:
                crashed.close()  # simulate process interruption

            recovered = ChillerCalibrationCoordinator(db_path=db_path)
            try:
                report = recovered.ledger_report(round_id="INT")
                self.assertEqual(report["meter_count"], 40)
                self.assertGreater(report["total_cooling_rt"], 0.0)
                rounds = recovered.wal_service.list_rounds(status="OPEN")
                self.assertEqual([r.round_id for r in rounds], ["INT"])
            finally:
                recovered.close()

    def test_retracted_round_meters_leave_active_ledger_totals(self) -> None:
        readings = _readings(20, seed=14)
        with tempfile.TemporaryDirectory() as tmpdir:
            coord = ChillerCalibrationCoordinator(db_path=Path(tmpdir) / "retract-ledger.sqlite3")
            try:
                result = coord.calibrate_round(
                    readings, CUTOFF, round_id="retract-me", expected_lock_rev=1, idempotency_key="rk"
                )
                rt = result["ledger"]["total_cooling_rt"]
                self.assertGreater(rt, 0.0)
                rev = result["receipt"]["new_lock_rev"]
                coord.retract_shard("retract-me", 1, rev, "retract-rk", "zone-all")
                summary = coord.ledger_report(round_id="retract-me")
                self.assertEqual(summary["total_cooling_rt"], 0.0)
                self.assertIn("RETRACTED", summary["status_counts"])
            finally:
                coord.close()


class TestConcurrentIdempotentRetry(unittest.TestCase):
    def test_concurrent_same_key_coordinator_calls_return_original_result(self) -> None:
        readings = _readings(30, seed=21)
        with tempfile.TemporaryDirectory() as tmpdir:
            coord = ChillerCalibrationCoordinator(db_path=Path(tmpdir) / "conc.sqlite3")
            try:
                outcomes: list[dict] = []
                errors: list[str] = []

                def worker() -> None:
                    try:
                        outcomes.append(coord.calibrate_batch(
                            readings, CUTOFF, "conc-shard", "zone-main", 1, "same-concurrent-key"
                        ))
                    except Exception as exc:  # pragma: no cover - recorded for assertion
                        errors.append(repr(exc))

                threads = [threading.Thread(target=worker) for _ in range(10)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=30)

                self.assertEqual(errors, [])
                self.assertEqual(len(outcomes), 10)
                self.assertEqual({o["receipt"]["new_lock_rev"] for o in outcomes}, {2})
                self.assertEqual({o["receipt"]["shard_id"] for o in outcomes}, {"conc-shard"})
                self.assertEqual(coord.current_state().lock_rev, 2)
                idem_count = coord.wal_service._read_one(
                    "SELECT COUNT(*) AS n FROM idempotency_ledger WHERE idempotency_key = ?",
                    ("same-concurrent-key",),
                )["n"]
                self.assertEqual(idem_count, 1)
            finally:
                coord.close()

    def test_concurrent_wal_commit_same_key_is_serialized_and_deduplicated(self) -> None:
        from icestorage_chiller_inv.ice_ton_reducer.contracts import ExactMomentPair, ReducedZoneLoad
        from icestorage_chiller_inv.load_decay_accum import LoadModelParams
        from icestorage_chiller_inv.tariff_drift_guard import DriftVerdict

        service = BmsSnapshotWalService(":memory:")
        try:
            service.ensure_initialized()
            moments = ExactMomentPair(2, 0, "600", "120", "600", "300", "50", "60", "10")
            reduced = ReducedZoneLoad("z", 1, 1, 2, 0, 600.0, 120.0, 600.0, 300.0, 25.0, 60.0, 5.0, "d", moments)
            verdict = DriftVerdict("z", 1, 1, "abc", True, False, False, 1.2, 300.0, 100.0, "ok")
            receipts: list = []
            errors: list[str] = []

            def worker() -> None:
                try:
                    receipts.append(service.commit_calibration_step(
                        "s", reduced, LoadModelParams(1, 1, 0.84), verdict, 1, "wal-same-key"
                    ))
                except Exception as exc:  # pragma: no cover
                    errors.append(repr(exc))

            threads = [threading.Thread(target=worker) for _ in range(12)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)

            self.assertEqual(errors, [])
            self.assertEqual(len(receipts), 12)
            self.assertEqual(sum(1 for r in receipts if r.deduplicated), 11)
            self.assertEqual({r.new_lock_rev for r in receipts}, {2})
        finally:
            service.close()

    def test_concurrent_round_finalize_only_commits_once(self) -> None:
        readings = _readings(50, seed=22)
        with tempfile.TemporaryDirectory() as tmpdir:
            coord = ChillerCalibrationCoordinator(db_path=Path(tmpdir) / "round-conc.sqlite3")
            try:
                coord.receive_round_batch(readings, CUTOFF, round_id="RC", batch_id="b0")
                outcomes: list[dict] = []
                errors: list[str] = []

                def worker() -> None:
                    try:
                        outcomes.append(coord.finalize_round("RC", idempotency_key="round-fin-key"))
                    except Exception as exc:  # pragma: no cover
                        errors.append(repr(exc))

                threads = [threading.Thread(target=worker) for _ in range(8)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=30)

                self.assertEqual(errors, [])
                self.assertEqual(len(outcomes), 8)
                self.assertEqual({o["receipt"]["new_lock_rev"] for o in outcomes}, {2})
                self.assertEqual(coord.wal_service.get_round("RC").status, "FINALIZED")
            finally:
                coord.close()


class TestRoundHttpAndCli(unittest.TestCase):
    def test_http_ledger_receive_finalize_rounds_recover_handover_budget(self) -> None:
        readings = _readings(60, seed=31)
        with tempfile.TemporaryDirectory() as tmpdir:
            coord = ChillerCalibrationCoordinator(db_path=Path(tmpdir) / "http-round.sqlite3")
            try:
                router = ChillerHttpRouter(coord)
                body = json.dumps({
                    "readings": [r.__dict__ for r in readings[:20]],
                    "cutoff_ts": CUTOFF, "round_id": "http-r", "zone_key": "zone-main",
                }).encode()
                code, ack = router.dispatch("POST", "/api/v1/meters/receive", body)
                self.assertEqual(code, 200)
                self.assertEqual(ack["ack"]["booked"], 20)

                body2 = json.dumps({
                    "readings": [r.__dict__ for r in readings[20:]],
                    "cutoff_ts": CUTOFF, "round_id": "http-r", "batch_id": "b2",
                }).encode()
                code, ack2 = router.dispatch("POST", "/api/v1/meters/receive", body2)
                self.assertEqual(code, 200)
                self.assertEqual(ack2["ack"]["booked"], 40)

                code, fin = router.dispatch("POST", "/api/v1/rounds/finalize",
                                            json.dumps({"round_id": "http-r", "idempotency_key": "http-fin"}).encode())
                self.assertEqual(code, 200)
                self.assertEqual(fin["receipt"]["new_lock_rev"], 2)

                code, ledger = router.dispatch("GET", "/api/v1/ledger?round_id=http-r")
                self.assertEqual(code, 200)
                self.assertAlmostEqual(ledger["total_cooling_rt"], fin["reduced"]["total_cooling_rt"], places=9)

                code, rounds = router.dispatch("GET", "/api/v1/rounds?round_id=http-r")
                self.assertEqual(code, 200)
                self.assertEqual(rounds["round"]["status"], "FINALIZED")

                code, recovered = router.dispatch("POST", "/api/v1/recover", b"{}")
                self.assertEqual(code, 200)
                self.assertGreaterEqual(recovered["recovered_groups"], 1)

                code, ho = router.dispatch("POST", "/api/v1/handover",
                                          json.dumps({"shift_id": "t", "policy": {"min_floor_coverage_ratio": 0.0}}).encode())
                self.assertEqual(code, 200)
                self.assertEqual(ho["selected_candidate_id"], "http-r")
                self.assertTrue(ho["has_usable_params"])

                code, budget = router.dispatch("GET", "/api/v1/probe/budget?items=400")
                self.assertEqual(code, 200)
                self.assertTrue(budget["budget"]["budget_ok"])
            finally:
                coord.close()

    def test_cli_round_replay_and_handover_commands_verify_all_guards(self) -> None:
        from icestorage_chiller_inv.cli import run_handover, run_round_replay

        handover = run_handover()
        self.assertTrue(handover["all_guards_verified"], msg=json.dumps(handover, ensure_ascii=False))
        replay = run_round_replay()
        self.assertTrue(replay["checks"]["all_narrative_checks_passed"], msg=json.dumps(replay, ensure_ascii=False))
        self.assertLessEqual(replay["checks"]["budget_wall_ms"], 150.0)
        self.assertLessEqual(replay["checks"]["budget_peak_kib"], 4096.0)


class Test400MeterBudget(unittest.TestCase):
    def test_full_round_calibration_of_400_meters_within_150ms_and_4mib(self) -> None:
        probe = ChillOrderProbeService()
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            budget = probe.run_full_calibration_budget(items=400)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertTrue(budget["budget_ok"], msg=json.dumps(budget))
        self.assertLessEqual(budget["wall_ms"], 150.0)
        self.assertLessEqual(budget["peak_kib"], 4096.0)
        self.assertLessEqual(peak / 1024.0, 4096.0)

    def test_streaming_probe_reports_budget_fields_for_400(self) -> None:
        report = ChillOrderProbeService().run_memory_latency_probe(item_counts=(400,), seed=9610)
        self.assertTrue(report.budget_ok)
        self.assertLessEqual(report.wall_ms_by_size[400], 150.0)
        self.assertLessEqual(report.peak_kib_by_size[400], 4096.0)


if __name__ == "__main__":
    unittest.main()
