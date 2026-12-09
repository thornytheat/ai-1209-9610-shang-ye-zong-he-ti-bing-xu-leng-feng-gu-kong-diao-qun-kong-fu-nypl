"""Unit tests for CLI commands, coordinator config loading, and HTTP API."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import unittest
import urllib.request

from icestorage_chiller_inv.cli import run_bench, run_demo, run_fault_replay
from icestorage_chiller_inv.coordinator import ChillerCalibrationCoordinator
from icestorage_chiller_inv.http_api import ChillerHttpRouter, create_http_server


class TestCliAndHttpApi(unittest.TestCase):
    def _sample_payload_readings(self, cutoff: int, tariff_version: int = 1) -> list[dict]:
        return [
            {
                "plant_id": "PLAZA-EAST",
                "floor_code": "F01",
                "unit_id": "CH-01",
                "interval_ts": cutoff,
                "seq_no": 0,
                "tariff_version": tariff_version,
                "tou_period": "PEAK",
                "cooling_rt": 420.0,
                "chiller_kw": 88.0,
                "ice_melt_ratio": 0.25,
                "is_offline": False,
            },
            {
                "plant_id": "PLAZA-EAST",
                "floor_code": "F02",
                "unit_id": "ICE-01",
                "interval_ts": cutoff,
                "seq_no": 1,
                "tariff_version": tariff_version,
                "tou_period": "VALLEY",
                "cooling_rt": 310.0,
                "chiller_kw": 61.0,
                "ice_melt_ratio": 0.70,
                "is_offline": False,
            },
        ]

    def test_http_router_healthz_routes_and_404_json(self) -> None:
        coord = ChillerCalibrationCoordinator(db_path=":memory:")
        try:
            router = ChillerHttpRouter(coord)
            code_h, health = router.dispatch("GET", "/healthz")
            self.assertEqual(code_h, 200)
            self.assertEqual(health["status"], "ok")

            code_r, routes = router.dispatch("GET", "/routes")
            self.assertEqual(code_r, 200)
            self.assertGreaterEqual(len(routes["routes"]), 6)

            code_nf, nf = router.dispatch("GET", "/unknown/path")
            self.assertEqual(code_nf, 404)
            self.assertEqual(nf["error"], "not_found")
        finally:
            coord.close()

    def test_http_router_calibrate_retract_publish_and_rollback_flow(self) -> None:
        coord = ChillerCalibrationCoordinator(db_path=":memory:")
        try:
            router = ChillerHttpRouter(coord)
            cutoff = 1_700_000_900

            body_cal = json.dumps(
                {
                    "readings": self._sample_payload_readings(cutoff, 1),
                    "cutoff_ts": cutoff,
                    "shard_id": "http-s1",
                    "zone_key": "zone-east",
                    "expected_lock_rev": 1,
                    "idempotency_key": "http-k1",
                }
            ).encode("utf-8")
            c1, res1 = router.dispatch("POST", "/api/v1/batches/calibrate", body_cal)
            self.assertEqual(c1, 200)
            self.assertEqual(res1["receipt"]["new_lock_rev"], 2)

            body_pub = json.dumps(
                {
                    "schedule": {"version": 2, "peak_rate_cny": 1.55},
                    "expected_lock_rev": 2,
                    "idempotency_key": "http-pub-2",
                }
            ).encode("utf-8")
            c2, res2 = router.dispatch("POST", "/api/v1/tariff/publish", body_pub)
            self.assertEqual(c2, 200)
            self.assertEqual(res2["active_version"], 2)

            body_rb = json.dumps(
                {
                    "target_version": 1,
                    "expected_lock_rev": res2["lock_rev"],
                    "idempotency_key": "http-rb-1",
                }
            ).encode("utf-8")
            c3, res3 = router.dispatch("POST", "/api/v1/tariff/rollback", body_rb)
            self.assertEqual(c3, 200)
            self.assertEqual(res3["rollback_receipt"]["to_version"], 1)

            _, st = router.dispatch("GET", "/api/v1/state")
            self.assertEqual(st["active_version"], 1)
        finally:
            coord.close()

    def test_http_router_maps_optimistic_lock_and_stale_tariff_to_409(self) -> None:
        coord = ChillerCalibrationCoordinator(db_path=":memory:")
        try:
            router = ChillerHttpRouter(coord)
            cutoff = 1_700_000_900
            stale_lock = json.dumps(
                {
                    "readings": self._sample_payload_readings(cutoff, 1),
                    "cutoff_ts": cutoff,
                    "shard_id": "s-lock",
                    "expected_lock_rev": 99,
                    "idempotency_key": "k-lock",
                }
            ).encode("utf-8")
            c_lock, err_lock = router.dispatch("POST", "/api/v1/batches/calibrate", stale_lock)
            self.assertEqual(c_lock, 409)
            self.assertEqual(err_lock["error"], "OptimisticLockError")

            stale_ver = json.dumps(
                {
                    "readings": self._sample_payload_readings(cutoff, 7),
                    "cutoff_ts": cutoff,
                    "shard_id": "s-ver",
                    "expected_lock_rev": 1,
                    "idempotency_key": "k-ver",
                }
            ).encode("utf-8")
            c_ver, err_ver = router.dispatch("POST", "/api/v1/batches/calibrate", stale_ver)
            self.assertEqual(c_ver, 409)
            self.assertEqual(err_ver["error"], "StaleTariffFenceError")
        finally:
            coord.close()

    def test_http_router_parity_probe_endpoint(self) -> None:
        coord = ChillerCalibrationCoordinator(db_path=":memory:")
        try:
            router = ChillerHttpRouter(coord)
            code, payload = router.dispatch("GET", "/api/v1/probe/parity")
            self.assertEqual(code, 200)
            self.assertTrue(payload["parity"]["all_equal"])
            self.assertTrue(payload["scale_sweep"]["all_passed"])
        finally:
            coord.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        coord = ChillerCalibrationCoordinator(db_path=":memory:")
        server = create_http_server("127.0.0.1", 0, coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            coord.close()

    def test_cli_demo_bench_and_fault_replay_exit_zero_with_json(self) -> None:
        demo_out = run_demo()
        self.assertTrue(demo_out["parity_all_equal"])
        self.assertTrue(demo_out["scale_sweep_passed"])
        self.assertEqual(demo_out["final_active_version"], 1)

        bench_out = run_bench(120)
        self.assertTrue(bench_out["probe"]["linear_scaling_ok"])

        fault_out = run_fault_replay()
        self.assertTrue(fault_out["all_fault_guards_verified"])

    def test_coordinator_from_config_defaults_json(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "config" / "defaults.json"
        coord = ChillerCalibrationCoordinator.from_config(cfg_path, db_path=":memory:")
        try:
            st = coord.current_state()
            self.assertEqual(st.active_version, 1)
            self.assertAlmostEqual(st.schedule.peak_rate_cny, 1.32, places=6)
        finally:
            coord.close()


if __name__ == "__main__":
    unittest.main()
