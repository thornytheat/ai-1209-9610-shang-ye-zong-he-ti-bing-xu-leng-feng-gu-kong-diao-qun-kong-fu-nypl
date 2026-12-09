"""Standard-library ThreadingHTTPServer JSON API for chiller load calibration."""

from __future__ import annotations

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any, Callable, Dict, List, Tuple
from urllib.parse import urlparse

from icestorage_chiller_inv.bms_snapshot_wal import (
    OptimisticLockError,
    VersionConflictError,
)
from icestorage_chiller_inv.chiller_meter_feed import MeterReading
from icestorage_chiller_inv.coordinator import ChillerCalibrationCoordinator
from icestorage_chiller_inv.load_decay_accum import TariffMismatchError
from icestorage_chiller_inv.tariff_drift_guard import StaleTariffFenceError, TariffSchedule

REGISTERED_ROUTES: Tuple[Dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and SQLite WAL status"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API routes"},
    {"method": "GET", "path": "/api/v1/state", "summary": "Current tariff version, lock_rev, and params"},
    {"method": "POST", "path": "/api/v1/batches/calibrate", "summary": "Calibrate and WAL-commit meter batch"},
    {"method": "POST", "path": "/api/v1/shards/retract", "summary": "Retract a committed shard"},
    {"method": "POST", "path": "/api/v1/tariff/publish", "summary": "Publish a new tariff version"},
    {"method": "POST", "path": "/api/v1/tariff/rollback", "summary": "Rollback tariff version across modules"},
    {"method": "GET", "path": "/api/v1/probe/parity", "summary": "Run order/split/scale parity probe"},
)


class ChillerHttpRouter:
    """Testable HTTP JSON router delegating to ChillerCalibrationCoordinator."""

    def __init__(self, coordinator: ChillerCalibrationCoordinator) -> None:
        self.coordinator = coordinator
        self._routes: Dict[Tuple[str, str], Callable[[Dict[str, Any]], Tuple[int, Dict[str, Any]]]] = {
            ("GET", "/healthz"): self._handle_healthz,
            ("GET", "/routes"): self._handle_routes,
            ("GET", "/api/v1/state"): self._handle_state,
            ("POST", "/api/v1/batches/calibrate"): self._handle_calibrate,
            ("POST", "/api/v1/shards/retract"): self._handle_retract,
            ("POST", "/api/v1/tariff/publish"): self._handle_publish_tariff,
            ("POST", "/api/v1/tariff/rollback"): self._handle_rollback,
            ("GET", "/api/v1/probe/parity"): self._handle_parity_probe,
        }

    def dispatch(self, method: str, raw_path: str, body: bytes = b"") -> Tuple[int, Dict[str, Any]]:
        """Dispatch an HTTP request tuple and return (status_code, json_payload)."""
        path = urlparse(raw_path).path
        handler = self._routes.get((method.upper(), path))
        if handler is None:
            return HTTPStatus.NOT_FOUND.value, {"error": "not_found", "path": path, "method": method.upper()}

        payload: Dict[str, Any] = {}
        if method.upper() == "POST":
            if body.strip():
                try:
                    parsed = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_json", "detail": str(exc)}
                if not isinstance(parsed, dict):
                    return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_payload", "detail": "JSON object required"}
                payload = parsed

        try:
            return handler(payload)
        except (OptimisticLockError, VersionConflictError, StaleTariffFenceError, TariffMismatchError) as exc:
            return HTTPStatus.CONFLICT.value, {"error": type(exc).__name__, "detail": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": type(exc).__name__, "detail": str(exc)}

    def _handle_healthz(self, _: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        state = self.coordinator.current_state()
        return HTTPStatus.OK.value, {
            "status": "ok",
            "wal_mode": state.wal_mode,
            "active_version": state.active_version,
            "lock_rev": state.lock_rev,
        }

    def _handle_routes(self, _: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        return HTTPStatus.OK.value, {"routes": list(REGISTERED_ROUTES)}

    def _handle_state(self, _: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        state = self.coordinator.current_state()
        return HTTPStatus.OK.value, {
            "active_version": state.active_version,
            "lock_rev": state.lock_rev,
            "wal_mode": state.wal_mode,
            "committed_shard_count": state.committed_shard_count,
            "schedule": asdict(state.schedule),
            "rule_digest": state.schedule.rule_digest(),
            "params": asdict(state.params),
        }

    def _handle_calibrate(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        raw_readings = payload.get("readings")
        if not isinstance(raw_readings, list):
            raise ValueError("readings list is required")
        readings: List[MeterReading] = [MeterReading(**item) for item in raw_readings]
        cutoff_ts = int(payload["cutoff_ts"])
        shard_id = str(payload["shard_id"])
        zone_key = str(payload.get("zone_key", "zone-all"))
        expected_lock_rev = int(payload["expected_lock_rev"])
        idempotency_key = str(payload["idempotency_key"])
        result = self.coordinator.calibrate_batch(
            readings=readings,
            cutoff_ts=cutoff_ts,
            shard_id=shard_id,
            zone_key=zone_key,
            expected_lock_rev=expected_lock_rev,
            idempotency_key=idempotency_key,
        )
        return HTTPStatus.OK.value, result

    def _handle_retract(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        result = self.coordinator.retract_shard(
            shard_id=str(payload["shard_id"]),
            tariff_version=int(payload["tariff_version"]),
            expected_lock_rev=int(payload["expected_lock_rev"]),
            idempotency_key=str(payload["idempotency_key"]),
            zone_key=str(payload.get("zone_key", "zone-all")),
        )
        return HTTPStatus.OK.value, result

    def _handle_publish_tariff(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        sched = TariffSchedule(**dict(payload["schedule"]))
        state = self.coordinator.publish_tariff(
            schedule=sched,
            expected_lock_rev=int(payload["expected_lock_rev"]),
            idempotency_key=str(payload["idempotency_key"]),
        )
        return HTTPStatus.OK.value, {
            "active_version": state.active_version,
            "lock_rev": state.lock_rev,
            "rule_digest": state.schedule.rule_digest(),
        }

    def _handle_rollback(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        result = self.coordinator.rollback_tariff(
            target_version=int(payload["target_version"]),
            expected_lock_rev=int(payload["expected_lock_rev"]),
            idempotency_key=str(payload["idempotency_key"]),
        )
        return HTTPStatus.OK.value, result

    def _handle_parity_probe(self, _: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        return HTTPStatus.OK.value, self.coordinator.run_parity_probe()


def create_http_server(
    host: str,
    port: int,
    coordinator: ChillerCalibrationCoordinator,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given host/port and coordinator."""
    router = ChillerHttpRouter(coordinator)

    class _Handler(BaseHTTPRequestHandler):
        def _write_json(self, status_code: int, body_obj: Dict[str, Any]) -> None:
            raw = json.dumps(body_obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            status_code, payload = router.dispatch("GET", self.path)
            self._write_json(status_code, payload)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b""
            status_code, payload = router.dispatch("POST", self.path, raw_body)
            self._write_json(status_code, payload)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), _Handler)
