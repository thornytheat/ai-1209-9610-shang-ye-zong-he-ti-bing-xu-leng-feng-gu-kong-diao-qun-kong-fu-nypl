"""Command-line entry point for demo, O(N) bench, fault replay, and HTTP server."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Dict, Sequence

from icestorage_chiller_inv.bms_snapshot_wal import OptimisticLockError
from icestorage_chiller_inv.chill_order_probe import ChillOrderProbeService
from icestorage_chiller_inv.chiller_meter_feed import FeedPolicy, MeterReading
from icestorage_chiller_inv.coordinator import ChillerCalibrationCoordinator
from icestorage_chiller_inv.http_api import create_http_server
from icestorage_chiller_inv.shift_handover import HandoverPolicy
from icestorage_chiller_inv.tariff_drift_guard import StaleTariffFenceError, TariffSchedule


def run_demo() -> Dict[str, Any]:
    """Execute end-to-end calibration, parity check, shard retraction, and rollback."""
    with tempfile.TemporaryDirectory() as tmpdir:
        coord = ChillerCalibrationCoordinator(db_path=Path(tmpdir) / "demo_wal.sqlite3")
        try:
            cutoff = 1_700_000_900
            probe = coord.run_parity_probe(item_count=36)
            v1_r = coord.probe_service.generate_synthetic_readings(12, seed=101, tariff_version=1, cutoff_ts=cutoff)
            cal_v1 = coord.calibrate_batch(v1_r, cutoff, "shard-v1-east", "zone-east", 1, "demo-v1-east")

            v2_sched = TariffSchedule(version=2, peak_rate_cny=1.48, flat_rate_cny=0.81, valley_rate_cny=0.28, ice_melt_priority=0.74)
            st_v2 = coord.publish_tariff(v2_sched, cal_v1["receipt"]["new_lock_rev"], "demo-pub-v2")
            v2_r = coord.probe_service.generate_synthetic_readings(8, seed=202, tariff_version=2, cutoff_ts=cutoff)
            cal_v2 = coord.calibrate_batch(v2_r, cutoff, "shard-v2-west", "zone-west", st_v2.lock_rev, "demo-v2-west")

            rb = coord.rollback_tariff(1, cal_v2["receipt"]["new_lock_rev"], "demo-rollback-v1")
            st = coord.current_state()
            return {
                "command": "demo",
                "parity_all_equal": probe["parity"]["all_equal"],
                "scale_sweep_passed": probe["scale_sweep"]["all_passed"],
                "v1_commit_step": cal_v1["receipt"]["step_index"],
                "v2_commit_step": cal_v2["receipt"]["step_index"],
                "rollback_to_version": rb["rollback_receipt"]["to_version"],
                "propagated_isolation": rb["propagated_isolation"],
                "final_active_version": st.active_version,
                "final_lock_rev": st.lock_rev,
            }
        finally:
            coord.close()


def run_bench(items: int) -> Dict[str, Any]:
    """Run O(N) streaming memory/latency probe up to `items` meter readings."""
    n = max(12, items)
    sizes = tuple(sorted({max(10, n // 4), max(20, n // 2), n}))
    probe = ChillOrderProbeService()
    result = probe.run_memory_latency_probe(item_counts=sizes, seed=9610)
    budget = probe.run_full_calibration_budget(items=max(400, n), seed=9610)
    return {"command": "bench", "items": n, "probe": asdict(result), "calibration_budget": budget}


def _shared_chiller_readings(cutoff: int, *, complete: bool, seed_shift: int = 0) -> list[MeterReading]:
    """Build floors sharing chiller CH-01; `complete=False` drops two floors."""
    floors = ("F01", "F02", "F03") if complete else ("F01",)
    readings: list[MeterReading] = []
    for i, floor in enumerate(floors):
        readings.append(
            MeterReading(
                plant_id="PLAZA-EAST", floor_code=floor, unit_id="CH-01",
                interval_ts=cutoff - 900 * (i % 4), seq_no=100 + seed_shift + i,
                tariff_version=1, tou_period=("PEAK", "FLAT", "VALLEY")[i % 3],
                cooling_rt=420.0 + i * 37.5, chiller_kw=88.0 + i * 9.0, ice_melt_ratio=0.15,
            )
        )
    # A couple of unrelated units keep the zones non-degenerate.
    readings.extend([
        MeterReading("PLAZA-EAST", "F05", "CH-02", cutoff, 200 + seed_shift, 1, "PEAK", 510.0, 105.0, 0.2),
        MeterReading("PLAZA-WEST", "F07", "ICE-01", cutoff - 900, 201 + seed_shift, 1, "VALLEY", 305.0, 61.0, 0.7),
    ])
    return readings


def run_handover() -> Dict[str, Any]:
    """Replay shift handover with complete and incomplete shared-chiller floor reports."""
    with tempfile.TemporaryDirectory() as tmpdir:
        coord = ChillerCalibrationCoordinator(db_path=Path(tmpdir) / "handover_wal.sqlite3")
        try:
            cutoff = 1_700_000_900
            roster = {"PLAZA-EAST|CH-01": ["F01", "F02", "F03"]}

            complete = coord.calibrate_round(
                _shared_chiller_readings(cutoff, complete=True, seed_shift=0),
                cutoff, round_id="handover-complete", zone_key="zone-main",
                expected_lock_rev=1, idempotency_key="handover-complete-key",
            )
            partial = coord.calibrate_round(
                _shared_chiller_readings(cutoff, complete=False, seed_shift=10),
                cutoff, round_id="handover-partial", zone_key="zone-main",
                expected_lock_rev=None, idempotency_key="handover-partial-key",
            )
            report = coord.adjudicate_handover(
                policy=HandoverPolicy(min_floor_coverage_ratio=0.66, min_unit_coverage_ratio=0.66),
                shift_id="shift-2026-12-09-day", roster=roster,
            )
            decisions = {d["candidate_id"]: d for d in report["decisions"]}
            return {
                "command": "handover",
                "roster": roster,
                "complete_coverage": complete["reduced"]["total_cooling_rt"],
                "partial_coverage": partial["reduced"]["total_cooling_rt"],
                "selected_candidate_id": report["selected_candidate_id"],
                "has_usable_params": report["has_usable_params"],
                "complete_adoptable": decisions["handover-complete"]["adoptable"],
                "partial_adoptable": decisions["handover-partial"]["adoptable"],
                "complete_reasons": decisions["handover-complete"]["reasons"],
                "partial_reasons": decisions["handover-partial"]["reasons"],
                "adjudication_digest": report["adjudication_digest"],
                "all_guards_verified": (
                    report["has_usable_params"]
                    and report["selected_candidate_id"] == "handover-complete"
                    and decisions["handover-complete"]["adoptable"]
                    and not decisions["handover-partial"]["adoptable"]
                ),
            }
        finally:
            coord.close()


def run_round_replay() -> Dict[str, Any]:
    """End-to-end narrative replay: split parity, restart ledger, recovery, concurrency, handover, budget."""
    import random

    root = Path(tempfile.mkdtemp(prefix="round-replay-"))
    cutoff = 1_700_000_900
    probe = ChillOrderProbeService()
    readings = probe.generate_synthetic_readings(
        120, seed=20261209, tariff_version=1, cutoff_ts=cutoff, include_offline=True, include_future=True
    )
    checks: Dict[str, Any] = {}
    try:
        # 1) Full-batch reference on a fresh store.
        ref_db = root / "ref.sqlite3"
        ref_coord = ChillerCalibrationCoordinator(db_path=ref_db)
        ref = ref_coord.calibrate_batch(readings, cutoff, "full-round", "zone-main", 1, "ref-key")
        ref_params = ref["updated_params"]
        ref_digest = ref["reduced"]["digest"]
        ref_rt = ref["reduced"]["total_cooling_rt"]
        ref_coord.close()

        # 2) Same meters, shuffled split batches via the durable round API.
        split_db = root / "split.sqlite3"
        coord = ChillerCalibrationCoordinator(db_path=split_db)
        shuffled = list(readings)
        random.Random(4242).shuffle(shuffled)
        chunk = 13
        chunks = [shuffled[i:i + chunk] for i in range(0, len(shuffled), chunk)]
        for idx, batch in enumerate(chunks):
            coord.receive_round_batch(
                batch, cutoff, round_id="narrative-round", batch_id=f"chunk-{idx}",
                zone_key="zone-main", idempotency_key=f"receive-{idx}",
            )
        finalized = coord.finalize_round("narrative-round", idempotency_key="narrative-finalize")
        split_params = finalized["updated_params"]
        checks["split_param_parity"] = split_params == ref_params
        checks["split_digest_parity"] = finalized["reduced"]["digest"] == ref_digest
        checks["split_ledger_rt_parity"] = abs(finalized["ledger"]["total_cooling_rt"] - ref_rt) <= 1e-6
        coord.close()

        # 3) Restart: the continuation ledger must still contain every confirmed RT.
        restart_coord = ChillerCalibrationCoordinator(db_path=split_db)
        ledger = restart_coord.ledger_report(round_id="narrative-round")
        checks["restart_ledger_rt_present"] = abs(ledger["total_cooling_rt"] - ref_rt) <= 1e-6
        checks["restart_ledger_digest_present"] = bool(ledger["ledger_digest"])
        recovered = restart_coord.recover()
        checks["restart_recovery_groups"] = recovered["recovered_groups"] >= 1

        # 4) Interrupt before finalize: received meters survive and can be finalized after resume.
        int_db = root / "interrupt.sqlite3"
        c_int = ChillerCalibrationCoordinator(db_path=int_db)
        c_int.receive_round_batch(readings[:40], cutoff, round_id="interrupted-round", batch_id="b0", zone_key="zone-main")
        c_int.close()
        c_resume = ChillerCalibrationCoordinator(db_path=int_db)
        open_rounds = c_resume.recover()["open_rounds"]
        resumed = c_resume.resume_round("interrupted-round", idempotency_key="resume-finalize")
        checks["interrupted_round_recovered"] = "interrupted-round" in open_rounds
        checks["resumed_ledger_nonzero"] = resumed["ledger"]["total_cooling_rt"] > 0.0
        c_resume.close()

        # 5) Concurrent same-key retries of an already-booked calibration return one result.
        conc_db = root / "conc.sqlite3"
        c_conc = ChillerCalibrationCoordinator(db_path=conc_db)
        outcomes: list[Any] = []
        errors: list[str] = []

        def _worker() -> None:
            try:
                outcomes.append(c_conc.calibrate_batch(
                    readings[:30], cutoff, "conc-shard", "zone-main", 1, "concurrent-key"
                ))
            except Exception as exc:  # noqa: BLE001 - replay records any failure
                errors.append(repr(exc))

        threads = [threading.Thread(target=_worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        revs = {o["receipt"]["new_lock_rev"] for o in outcomes}
        checks["concurrent_retry_no_errors"] = not errors
        checks["concurrent_retry_single_revision"] = len(revs) == 1 and revs == {2}
        checks["concurrent_retry_all_receipts_ok"] = len(outcomes) == 8
        checks["concurrent_idem_rows"] = c_conc.wal_service._read_one(
            "SELECT COUNT(*) n FROM idempotency_ledger WHERE idempotency_key='concurrent-key'"
        )["n"] == 1
        c_conc.close()

        # 6) Handover adjudication picks the complete shared-chiller result.
        handover = run_handover()
        checks["handover_selected_complete"] = handover["selected_candidate_id"] == "handover-complete"
        checks["handover_usable"] = handover["has_usable_params"]

        # 7) Performance budget for 400 meters.
        budget = ChillOrderProbeService().run_full_calibration_budget(items=400)
        checks["budget_400_150ms_4mib"] = bool(budget["budget_ok"])
        checks["budget_wall_ms"] = budget["wall_ms"]
        checks["budget_peak_kib"] = budget["peak_kib"]

        checks["all_narrative_checks_passed"] = all(
            value is True for key, value in checks.items() if key not in {
                "restart_recovery_groups", "budget_wall_ms", "budget_peak_kib"
            }
        )
        return {"command": "round-replay", "checks": checks}
    finally:
        import shutil

        shutil.rmtree(root, ignore_errors=True)


def run_ledger(db_path: str, round_id: str | None = None) -> Dict[str, Any]:
    """Print the durable continuation ledger summary for a WAL database."""
    coord = ChillerCalibrationCoordinator(db_path=db_path)
    try:
        return {
            "command": "ledger",
            "db_path": db_path,
            "state": asdict(coord.current_state()),
            "ledger": coord.ledger_report(round_id=round_id),
            "rounds": [asdict(r) for r in coord.wal_service.list_rounds()],
        }
    finally:
        coord.close()


def run_recover(db_path: str) -> Dict[str, Any]:
    """Rebuild ledger-derived in-memory state after an interruption/restart."""
    coord = ChillerCalibrationCoordinator(db_path=db_path)
    try:
        report = coord.recover()
        return {"command": "recover", "db_path": db_path, **report}
    finally:
        coord.close()


def run_fault_replay() -> Dict[str, Any]:
    """Replay concurrency lock conflicts, idempotency, stale fences, and retractions."""
    with tempfile.TemporaryDirectory() as tmpdir:
        coord = ChillerCalibrationCoordinator(db_path=Path(tmpdir) / "fault_wal.sqlite3")
        try:
            cutoff = 1_700_000_900
            r1 = coord.probe_service.generate_synthetic_readings(20, seed=77, tariff_version=1, cutoff_ts=cutoff, include_future=True)
            first = coord.calibrate_batch(r1, cutoff, "shard-a", "zone-main", 1, "fault-idem-1")
            dup = coord.calibrate_batch(r1, cutoff, "shard-a", "zone-main", 1, "fault-idem-1")

            lock_caught = False
            try:
                coord.calibrate_batch(r1, cutoff, "shard-b", "zone-main", 1, "fault-idem-stale-lock")
            except OptimisticLockError:
                lock_caught = True

            fence_caught = False
            bad_ver = [MeterReading("PLAZA-EAST", "F01", "CH-01", cutoff, 99, 99, "PEAK", 300.0, 65.0)]
            try:
                coord.calibrate_batch(bad_ver, cutoff, "shard-bad-ver", "zone-main", first["receipt"]["new_lock_rev"], "fault-idem-bad-ver")
            except StaleTariffFenceError:
                fence_caught = True

            future_q = len(coord.feed_service.intake_readings(r1, FeedPolicy(cutoff_ts=cutoff)).future_quarantined)
            ret = coord.retract_shard("shard-a", 1, first["receipt"]["new_lock_rev"], "fault-retract-a", "zone-main")
            ok = bool(dup["receipt"]["deduplicated"]) and lock_caught and fence_caught and ret["updated_total_cooling_rt"] == 0.0
            return {
                "command": "fault-replay",
                "idempotent_dedup_ok": bool(dup["receipt"]["deduplicated"]),
                "optimistic_lock_conflict_caught": lock_caught,
                "stale_tariff_fence_caught": fence_caught,
                "future_quarantined_count": future_q,
                "retracted_total_cooling_rt": ret["updated_total_cooling_rt"],
                "all_fault_guards_verified": ok,
            }
        finally:
            coord.close()


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(prog="icestorage-cli", description="Ice-storage chiller load calibration CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run end-to-end deterministic calibration demo")
    sub.add_parser("run", help="Alias for demo")
    bench_p = sub.add_parser("bench", help="Run O(N) streaming memory and latency probe")
    bench_p.add_argument("--items", type=int, default=400, help="Maximum reading count")
    sub.add_parser("fault-replay", help="Replay lock, idempotency, fence, and retraction faults")
    sub.add_parser("fuzz", help="Alias for fault-replay")
    sub.add_parser("handover", help="Replay shared-chiller incomplete-floor handover adjudication")
    sub.add_parser("round-replay", help="Replay restart ledger, split parity, recovery, concurrency, handover, budget")
    sub.add_parser("rounds-replay", help="Alias for round-replay")
    ledger_p = sub.add_parser("ledger", help="Show the restart-safe meter ledger totals")
    ledger_p.add_argument("--db-path", default=os.environ.get("ICESTORAGE_DB_PATH", ":memory:"))
    ledger_p.add_argument("--round-id", default=None)
    recover_p = sub.add_parser("recover", help="Rebuild ledger-derived state from a WAL database")
    recover_p.add_argument("--db-path", default=os.environ.get("ICESTORAGE_DB_PATH", ":memory:"))
    serve_p = sub.add_parser("serve", help="Start ThreadingHTTPServer JSON API")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.add_argument("--db-path", default=os.environ.get("ICESTORAGE_DB_PATH", ":memory:"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main entry point."""
    args = build_parser().parse_args(argv)
    if args.command in ("demo", "run"):
        print(json.dumps(run_demo(), indent=2))
        return 0
    if args.command == "bench":
        print(json.dumps(run_bench(args.items), indent=2))
        return 0
    if args.command in ("fault-replay", "fuzz"):
        print(json.dumps(run_fault_replay(), indent=2))
        return 0
    if args.command == "handover":
        print(json.dumps(run_handover(), indent=2))
        return 0
    if args.command in ("round-replay", "rounds-replay"):
        print(json.dumps(run_round_replay(), indent=2))
        return 0
    if args.command == "ledger":
        print(json.dumps(run_ledger(args.db_path, args.round_id), indent=2, default=str))
        return 0
    if args.command == "recover":
        print(json.dumps(run_recover(args.db_path), indent=2, default=str))
        return 0
    if args.command == "serve":
        cfg = Path("config/defaults.json")
        coord = ChillerCalibrationCoordinator.from_config(cfg if cfg.is_file() else None, db_path=args.db_path)
        server = create_http_server(args.host, args.port, coord)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
