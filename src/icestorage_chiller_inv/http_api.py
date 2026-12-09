"""Standard-library ThreadingHTTPServer JSON API for chiller load calibration."""

from __future__ import annotations

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any, Callable, Dict, List, Tuple
from urllib.parse import parse_qs, urlparse

from icestorage_chiller_inv.bms_snapshot_wal import (
    OptimisticLockError,
    RoundNotFoundError,
    VersionConflictError,
)
from icestorage_chiller_inv.chiller_meter_feed import MeterReading
from icestorage_chiller_inv.coordinator import ChillerCalibrationCoordinator
from icestorage_chiller_inv.load_decay_accum import TariffMismatchError
from icestorage_chiller_inv.shift_handover import HandoverPolicy
from icestorage_chiller_inv.tariff_drift_guard import StaleTariffFenceError, TariffSchedule

REGISTERED_ROUTES: Tuple[Dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and SQLite WAL status"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API routes"},
    {"method": "GET", "path": "/api/v1/state", "summary": "Current tariff version, lock_rev, and params"},
    {"method": "GET", "path": "/api/v1/ledger", "summary": "Restart-safe meter ledger cold-ton totals (续报台账)"},
    {"method": "GET", "path": "/api/v1/ledger/continuation", "summary": "Continuation ledger alias"},
    {"method": "GET", "path": "/api/v1/reports/ledger", "summary": "Ledger report alias"},
    {"method": "POST", "path": "/api/v1/batches/calibrate", "summary": "Calibrate and WAL-commit meter batch"},
    {"method": "POST", "path": "/api/v1/meters/receive", "summary": "Durably confirm a split meter batch into a round ledger"},
    {"method": "POST", "path": "/api/v1/rounds/batches", "summary": "Round batch receive alias"},
    {"method": "POST", "path": "/api/v1/rounds/receive", "summary": "Round batch receive alias"},
    {"method": "POST", "path": "/api/v1/rounds/calibrate", "summary": "One-shot round calibration (ledger + one parameter step)"},
    {"method": "POST", "path": "/api/v1/rounds/finalize", "summary": "Fold all batches of a round into one invariant calibration"},
    {"method": "POST", "path": "/api/v1/rounds/complete", "summary": "Round finalization alias"},
    {"method": "GET", "path": "/api/v1/rounds", "summary": "List calibration rounds or fetch one by round_id"},
    {"method": "POST", "path": "/api/v1/recover", "summary": "Rebuild ledger-derived state after interruption/restart"},
    {"method": "POST", "path": "/api/v1/recovery", "summary": "Recovery alias"},
    {"method": "POST", "path": "/api/v1/shards/retract", "summary": "Retract a committed shard"},
    {"method": "POST", "path": "/api/v1/tariff/publish", "summary": "Publish a new tariff version"},
    {"method": "POST", "path": "/api/v1/tariff/rollback", "summary": "Rollback tariff version across modules"},
    {"method": "POST", "path": "/api/v1/handover", "summary": "Adjudicate shift-handover adoptable parameter results"},
    {"method": "POST", "path": "/api/v1/handover/adjudicate", "summary": "Handover adjudication alias"},
    {"method": "POST", "path": "/api/v1/shift-handover", "summary": "Shift handover alias"},
    {"method": "GET", "path": "/api/v1/handover", "summary": "Latest shift-handover adjudication"},
    {"method": "GET", "path": "/api/v1/handover/current", "summary": "Current handover recommendation alias"},
    {"method": "GET", "path": "/api/v1/probe/parity", "summary": "Run order/split/scale parity verification"},
    {"method": "GET", "path": "/api/v1/probe/budget", "summary": "400-meter latency/memory budget probe"},
)


class ChillerHttpRouter:
    """Testable HTTP JSON router delegating to ChillerCalibrationCoordinator."""

    def __init__(self, coordinator: ChillerCalibrationCoordinator) -> None:
        self.coordinator = coordinator
        self._routes: Dict[Tuple[str, str], Callable[[Dict[str, Any], Dict[str, str]], Tuple[int, Dict[str, Any]]]] = {
            ("GET", "/healthz"): self._handle_healthz,
            ("GET", "/routes"): self._handle_routes,
            ("GET", "/api/v1/state"): self._handle_state,
            ("GET", "/api/v1/ledger"): self._handle_ledger,
            ("GET", "/api/v1/ledger/continuation"): self._handle_ledger,
            ("GET", "/api/v1/reports/ledger"): self._handle_ledger,
            ("POST", "/api/v1/batches/calibrate"): self._handle_calibrate,
            ("POST", "/api/v1/meters/receive"): self._handle_meters_receive,
            ("POST", "/api/v1/rounds/batches"): self._handle_meters_receive,
            ("POST", "/api/v1/rounds/receive"): self._handle_meters_receive,
            ("POST", "/api/v1/rounds/calibrate"): self._handle_rounds_calibrate,
            ("POST", "/api/v1/rounds/finalize"): self._handle_rounds_finalize,
            ("POST", "/api/v1/rounds/complete"): self._handle_rounds_finalize,
            ("GET", "/api/v1/rounds"): self._handle_rounds,
            ("POST", "/api/v1/recover"): self._handle_recover,
            ("POST", "/api/v1/recovery"): self._handle_recover,
            ("POST", "/api/v1/shards/retract"): self._handle_retract,
            ("POST", "/api/v1/tariff/publish"): self._handle_publish_tariff,
            ("POST", "/api/v1/tariff/rollback"): self._handle_rollback,
            ("POST", "/api/v1/handover"): self._handle_handover,
            ("POST", "/api/v1/handover/adjudicate"): self._handle_handover,
            ("POST", "/api/v1/shift-handover"): self._handle_handover,
            ("GET", "/api/v1/handover"): self._handle_handover_get,
            ("GET", "/api/v1/handover/current"): self._handle_handover_get,
            ("GET", "/api/v1/probe/parity"): self._handle_parity_probe,
            ("GET", "/api/v1/probe/budget"): self._handle_budget_probe,
        }

    def dispatch(self, method: str, raw_path: str, body: bytes = b"") -> Tuple[int, Dict[str, Any]]:
        """Dispatch an HTTP request tuple and return (status_code, json_payload)."""
        parsed_url = urlparse(raw_path)
        path = parsed_url.path
        query = {key: values[0] for key, values in parse_qs(parsed_url.query).items()}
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
            return handler(payload, query)
        except RoundNotFoundError as exc:
            return HTTPStatus.NOT_FOUND.value, {"error": "RoundNotFoundError", "detail": str(exc)}
        except (OptimisticLockError, VersionConflictError, StaleTariffFenceError, TariffMismatchError) as exc:
            return HTTPStatus.CONFLICT.value, {"error": type(exc).__name__, "detail": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": type(exc).__name__, "detail": str(exc)}

    @staticmethod
    def _readings(payload: Dict[str, Any]) -> List[MeterReading]:
        raw_readings = payload.get("readings")
        if not isinstance(raw_readings, list):
            raise ValueError("readings list is required")
        return [MeterReading(**item) for item in raw_readings]

    def _handle_healthz(self, _: Dict[str, Any], _q: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        state = self.coordinator.current_state()
        return HTTPStatus.OK.value, {
            "status": "ok",
            "wal_mode": state.wal_mode,
            "active_version": state.active_version,
            "lock_rev": state.lock_rev,
        }

    def _handle_routes(self, _: Dict[str, Any], _q: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        return HTTPStatus.OK.value, {"routes": list(REGISTERED_ROUTES)}

    def _handle_state(self, _: Dict[str, Any], _q: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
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

    def _handle_ledger(self, _: Dict[str, Any], query: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        summary = self.coordinator.ledger_report(
            round_id=query.get("round_id") or query.get("round"),
            tariff_version=int(query["tariff_version"]) if query.get("tariff_version") else None,
            zone_key=query.get("zone_key"),
        )
        return HTTPStatus.OK.value, summary

    def _handle_calibrate(self, payload: Dict[str, Any], _q: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        readings = self._readings(payload)
        result = self.coordinator.calibrate_batch(
            readings=readings,
            cutoff_ts=int(payload["cutoff_ts"]),
            shard_id=str(payload["shard_id"]),
            zone_key=str(payload.get("zone_key", "zone-all")),
            expected_lock_rev=int(payload["expected_lock_rev"]),
            idempotency_key=str(payload["idempotency_key"]),
        )
        return HTTPStatus.OK.value, result

    def _handle_meters_receive(self, payload: Dict[str, Any], _q: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        readings = self._readings(payload)
        result = self.coordinator.receive_round_batch(
            readings=readings,
            cutoff_ts=int(payload["cutoff_ts"]),
            round_id=payload.get("round_id"),
            batch_id=payload.get("batch_id"),
            zone_key=str(payload.get("zone_key", "zone-all")),
            idempotency_key=payload.get("idempotency_key"),
            shift_id=str(payload.get("shift_id", "")),
            finalize=bool(payload.get("finalize", False)),
            finalize_idempotency_key=payload.get("finalize_idempotency_key"),
            expected_lock_rev=int(payload["expected_lock_rev"]) if payload.get("expected_lock_rev") is not None else None,
        )
        return HTTPStatus.OK.value, result

    def _handle_rounds_calibrate(self, payload: Dict[str, Any], _q: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        readings = self._readings(payload)
        result = self.coordinator.calibrate_round(
            readings=readings,
            cutoff_ts=int(payload["cutoff_ts"]),
            round_id=payload.get("round_id"),
            zone_key=str(payload.get("zone_key", "zone-all")),
            expected_lock_rev=int(payload["expected_lock_rev"]) if payload.get("expected_lock_rev") is not None else 1,
            idempotency_key=payload.get("idempotency_key"),
            shift_id=str(payload.get("shift_id", "")),
            batch_id=payload.get("batch_id"),
        )
        return HTTPStatus.OK.value, result

    def _handle_rounds_finalize(self, payload: Dict[str, Any], _q: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        result = self.coordinator.finalize_round(
            round_id=str(payload["round_id"]),
            idempotency_key=str(payload["idempotency_key"]),
            expected_lock_rev=int(payload["expected_lock_rev"]) if payload.get("expected_lock_rev") is not None else None,
            zone_key=payload.get("zone_key"),
        )
        return HTTPStatus.OK.value, result

    def _handle_rounds(self, _: Dict[str, Any], query: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        round_id = query.get("round_id") or query.get("id")
        if round_id:
            record = self.coordinator.wal_service.get_round(str(round_id))
            if record is None:
                raise RoundNotFoundError(f"calibration round not found: {round_id}")
            return HTTPStatus.OK.value, {"round": asdict(record)}
        status = query.get("status")
        records = self.coordinator.wal_service.list_rounds(status=status) if status else self.coordinator.wal_service.list_rounds()
        return HTTPStatus.OK.value, {"rounds": [asdict(r) for r in records]}

    def _handle_recover(self, _: Dict[str, Any], _q: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        return HTTPStatus.OK.value, self.coordinator.recover()

    def _handle_retract(self, payload: Dict[str, Any], _q: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        result = self.coordinator.retract_shard(
            shard_id=str(payload["shard_id"]),
            tariff_version=int(payload["tariff_version"]),
            expected_lock_rev=int(payload["expected_lock_rev"]),
            idempotency_key=str(payload["idempotency_key"]),
            zone_key=str(payload.get("zone_key", "zone-all")),
        )
        return HTTPStatus.OK.value, result

    def _handle_publish_tariff(self, payload: Dict[str, Any], _q: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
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

    def _handle_rollback(self, payload: Dict[str, Any], _q: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        result = self.coordinator.rollback_tariff(
            target_version=int(payload["target_version"]),
            expected_lock_rev=int(payload["expected_lock_rev"]),
            idempotency_key=str(payload["idempotency_key"]),
        )
        return HTTPStatus.OK.value, result

    def _handle_handover(self, payload: Dict[str, Any], _q: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        policy_raw = payload.get("policy")
        policy = HandoverPolicy(**policy_raw) if isinstance(policy_raw, dict) else None
        result = self.coordinator.adjudicate_handover(
            candidates=payload.get("candidates"),
            policy=policy,
            shift_id=payload.get("shift_id"),
            roster=payload.get("roster"),
            active_tariff_version=payload.get("active_tariff_version"),
            activate=bool(payload.get("activate", False)),
            idempotency_key=payload.get("idempotency_key"),
            persist=bool(payload.get("persist", True)),
        )
        return HTTPStatus.OK.value, result

    def _handle_handover_get(self, _: Dict[str, Any], query: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        latest = self.coordinator.latest_handover(query.get("shift_id"))
        state = self.coordinator.current_state()
        return HTTPStatus.OK.value, {
            "latest": latest,
            "current_params": asdict(state.params),
            "active_version": state.active_version,
        }

    def _handle_parity_probe(self, _: Dict[str, Any], _q: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        return HTTPStatus.OK.value, self.coordinator.run_parity_probe()

    def _handle_budget_probe(self, _: Dict[str, Any], query: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        items = int(query.get("items", "400"))
        report = self.coordinator.probe_service.run_memory_latency_probe(item_counts=(items,), seed=9610)
        return HTTPStatus.OK.value, {"budget": asdict(report)}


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
