"""Command-line entry point for demo, O(N) bench, fault replay, and HTTP server."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Sequence

from icestorage_chiller_inv.bms_snapshot_wal import OptimisticLockError
from icestorage_chiller_inv.chill_order_probe import ChillOrderProbeService
from icestorage_chiller_inv.chiller_meter_feed import FeedPolicy, MeterReading
from icestorage_chiller_inv.coordinator import ChillerCalibrationCoordinator
from icestorage_chiller_inv.http_api import create_http_server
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
    result = ChillOrderProbeService().run_memory_latency_probe(item_counts=sizes, seed=9610)
    return {"command": "bench", "items": n, "probe": asdict(result)}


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
