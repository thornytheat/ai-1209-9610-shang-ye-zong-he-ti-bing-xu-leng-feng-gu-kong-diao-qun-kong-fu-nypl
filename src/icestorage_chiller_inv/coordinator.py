"""End-to-end calibration coordinator, round ledger, recovery, and rollback propagation."""

from __future__ import annotations

from dataclasses import asdict
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from icestorage_chiller_inv.bms_snapshot_wal import (
    BmsSnapshotWalService,
    CommitReceipt,
    RetractionReceipt,
    RollbackReceipt,
    RoundNotFoundError,
    SnapshotState,
)
from icestorage_chiller_inv.chill_order_probe import ChillOrderProbeService
from icestorage_chiller_inv.chiller_meter_feed import (
    ChillerMeterFeedService,
    FeedPolicy,
    MeterReading,
)
from icestorage_chiller_inv.ice_ton_reducer import IceTonReducerService
from icestorage_chiller_inv.load_decay_accum import (
    DecayPolicy,
    LoadDecayAccumService,
    LoadModelParams,
)
from icestorage_chiller_inv.offpeak_slot_mask import (
    OffpeakSlotMaskService,
    ZoneScalingPolicy,
)
from icestorage_chiller_inv.shift_handover import (
    HandoverAdjudicator,
    HandoverCandidate,
    HandoverPolicy,
)
from icestorage_chiller_inv.tariff_drift_guard import (
    TariffDriftGuardService,
    TariffSchedule,
)


def canonical_key_text(key: tuple) -> str:
    """Stable text encoding of a meter canonical key for ledger uniqueness."""
    return json.dumps(list(key), separators=(",", ":"), ensure_ascii=False)


class ChillerCalibrationCoordinator:
    """Orchestrates M1-M7 subsystems with WAL locking, round ledgers, and rollback."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        initial_schedule: TariffSchedule | None = None,
        decay_policy: DecayPolicy | None = None,
        scaling_policy: ZoneScalingPolicy | None = None,
        missing_sentinel: float = -9999.0,
        handover_policy: HandoverPolicy | None = None,
    ) -> None:
        self.feed_service = ChillerMeterFeedService()
        self.mask_service = OffpeakSlotMaskService()
        self.reducer_service = IceTonReducerService()
        self.accum_service = LoadDecayAccumService()
        self.wal_service = BmsSnapshotWalService(db_path=db_path)

        seed_sched = initial_schedule or TariffSchedule(version=1)
        state = self.wal_service.ensure_initialized(
            seed_sched, LoadModelParams(tariff_version=seed_sched.version, step_index=0)
        )
        self.guard_service = TariffDriftGuardService(initial_schedule=state.schedule)
        self.accum_service.set_active_params(state.params)
        self.probe_service = ChillOrderProbeService()
        self.handover_adjudicator = HandoverAdjudicator()
        self.decay_policy = decay_policy or DecayPolicy()
        self.scaling_policy = scaling_policy or ZoneScalingPolicy()
        self.handover_policy = handover_policy or HandoverPolicy()
        self.missing_sentinel = missing_sentinel
        # Serialize coordinator-level state transitions so concurrent retries of the
        # same calibration observe one authoritative outcome.
        self._op_lock = threading.RLock()
        # Rebuild in-memory reducer/accumulator state from a durable file ledger so
        # a restart never loses already-confirmed cold tons.
        self.recover()

    @classmethod
    def from_config(
        cls, config_path: str | Path | None = None, db_path: str | Path = ":memory:"
    ) -> "ChillerCalibrationCoordinator":
        """Construct coordinator from JSON config file or defaults."""
        if config_path is None:
            return cls(db_path=db_path)
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        default_ver = str(raw.get("default_tariff_version", 1))
        sched_dict = (raw.get("tariff_schedules") or {}).get(default_ver)
        schedule = TariffSchedule(**sched_dict) if sched_dict else TariffSchedule(version=int(default_ver))
        cal = raw.get("calibration") or {}
        decay_pol = DecayPolicy(
            learning_rate=float(cal.get("learning_rate", 0.025)),
            decay_rate=float(cal.get("decay_rate", 0.004)),
            max_grad_norm=float(cal.get("max_grad_norm", 12.0)),
        )
        scale_pol = ZoneScalingPolicy(variance_eps=float(cal.get("variance_eps", 1e-12)))
        handover_raw = raw.get("handover") or {}
        handover_pol = HandoverPolicy(
            min_active_meters=int(handover_raw.get("min_active_meters", 1)),
            min_floor_coverage_ratio=float(handover_raw.get("min_floor_coverage_ratio", 0.5)),
            min_unit_coverage_ratio=float(handover_raw.get("min_unit_coverage_ratio", 0.5)),
            best_effort_fallback=bool(handover_raw.get("best_effort_fallback", True)),
        )
        return cls(db_path, schedule, decay_pol, scale_pol, float(cal.get("missing_sentinel", -9999.0)), handover_pol)

    def close(self) -> None:
        """Release SQLite WAL resources."""
        self.wal_service.close()

    def current_state(self) -> SnapshotState:
        """Return persistent BMS snapshot state."""
        return self.wal_service.get_state()

    def publish_tariff(self, schedule: TariffSchedule, expected_lock_rev: int, idempotency_key: str) -> SnapshotState:
        """Publish a new tariff schedule in WAL and propagate to guard and accumulator."""
        with self._op_lock:
            state = self.wal_service.publish_tariff_version(schedule, expected_lock_rev, idempotency_key)
            self.guard_service.update_schedule(state.schedule)
            self.accum_service.set_active_params(state.params)
            return state

    # ------------------------------------------------------------------
    # Meter ledger construction
    # ------------------------------------------------------------------

    def _feed_policy(self, cutoff_ts: int) -> FeedPolicy:
        return FeedPolicy(cutoff_ts=cutoff_ts, missing_sentinel=self.missing_sentinel)

    def _build_meter_rows(
        self,
        readings: Sequence[MeterReading],
        feed_batch: Any,
        zone_key: str,
        rev: int,
        now: float,
        live_status: str = "RECEIVED",
    ) -> List[Dict[str, Any]]:
        """Project an intake batch into durable meter-ledger row dictionaries."""
        original_by_key: Dict[tuple, MeterReading] = {}
        for reading in readings:
            original_by_key.setdefault(reading.canonical_key(), reading)

        rows: List[Dict[str, Any]] = []
        for slot in feed_batch.slots:
            key = slot.canonical_key()
            original = original_by_key.get(key)
            rows.append({
                "batch_id": feed_batch.batch_id,
                "zone_key": zone_key,
                "canonical_key": canonical_key_text(key),
                "tariff_version": slot.tariff_version,
                "interval_ts": slot.interval_ts,
                "plant_id": slot.plant_id,
                "floor_code": slot.floor_code,
                "unit_id": slot.unit_id,
                "seq_no": slot.seq_no,
                "tou_period": slot.tou_period,
                "cooling_rt": original.cooling_rt if original is not None else slot.cooling_rt,
                "chiller_kw": original.chiller_kw if original is not None else slot.chiller_kw,
                "ice_melt_ratio": original.ice_melt_ratio if original is not None else slot.ice_melt_ratio,
                "is_offline": bool(original.is_offline if original is not None else slot.is_masked),
                "mask_reason": slot.mask_reason,
                "active_weight": slot.active_weight,
                "cooling_rt_active": 0.0 if slot.is_masked else slot.cooling_rt,
                "chiller_kw_active": 0.0 if slot.is_masked else slot.chiller_kw,
                "reading_json": json.dumps(asdict(original), ensure_ascii=False) if original is not None else "{}",
                "status": live_status,
                "received_rev": int(rev),
                "created_at": now,
            })
        for future in feed_batch.future_quarantined:
            rows.append({
                "batch_id": feed_batch.batch_id,
                "zone_key": zone_key,
                "canonical_key": canonical_key_text(future.canonical_key()),
                "tariff_version": future.tariff_version,
                "interval_ts": future.interval_ts,
                "plant_id": future.plant_id,
                "floor_code": future.floor_code,
                "unit_id": future.unit_id,
                "seq_no": future.seq_no,
                "tou_period": future.tou_period,
                "cooling_rt": future.cooling_rt,
                "chiller_kw": future.chiller_kw,
                "ice_melt_ratio": future.ice_melt_ratio,
                "is_offline": bool(future.is_offline),
                "mask_reason": "future_interval",
                "active_weight": 0.0,
                "cooling_rt_active": 0.0,
                "chiller_kw_active": 0.0,
                "reading_json": json.dumps(asdict(future), ensure_ascii=False),
                "status": "QUARANTINED_FUTURE",
                "received_rev": int(rev),
                "created_at": now,
            })
        return rows

    def _sync_runtime_params(self, state: SnapshotState) -> LoadModelParams:
        self.guard_service.update_schedule(state.schedule)
        active_params = self.accum_service.get_active_params()
        if active_params is None or active_params.tariff_version != state.active_version:
            active_params = state.params
            self.accum_service.set_active_params(active_params)
        return active_params

    def calibrate_batch(
        self,
        readings: Iterable[MeterReading],
        cutoff_ts: int,
        shard_id: str,
        zone_key: str,
        expected_lock_rev: int,
        idempotency_key: str,
    ) -> Dict[str, Any]:
        """Run full intake->fence->mask->reduce->accum->guard->WAL commit pipeline."""
        with self._op_lock:
            readings_list = list(readings)
            state = self.wal_service.get_state()
            active_params = self._sync_runtime_params(state)

            feed_batch = self.feed_service.intake_readings(
                readings_list, self._feed_policy(cutoff_ts), batch_id=shard_id
            )
            intake_report = self.feed_service.summarize_intake(feed_batch)
            self.guard_service.verify_batch_tariff_fence(feed_batch, strict=True)

            masked = self.mask_service.normalize_batch(feed_batch, policy=self.scaling_policy)
            shard = self.reducer_service.summarize_masked_batch(masked, shard_id=shard_id, zone_key=zone_key, tariff_version=state.active_version)
            reduced = self.reducer_service.register_shard(shard)
            grad_shard = self.accum_service.compute_batch_gradient(masked, params=active_params, shard_id=shard_id)
            step_result = self.accum_service.fold_and_apply((grad_shard,), params=active_params, policy=self.decay_policy)
            verdict = self.guard_service.evaluate_zone_drift(reduced, step_result.updated_params, masked.period_counts, strict_fence=True)

            meter_rows = self._build_meter_rows(readings_list, feed_batch, zone_key, state.lock_rev, time.time(), live_status="CALIBRATED")
            try:
                receipt: CommitReceipt = self.wal_service.commit_calibration_step(
                    shard_id, reduced, step_result.updated_params, verdict, expected_lock_rev, idempotency_key,
                    meter_rows=meter_rows,
                )
            except Exception:
                self.reducer_service.retract_shard(state.active_version, shard_id, zone_key=zone_key)
                self.accum_service.set_active_params(active_params)
                raise

            if receipt.deduplicated:
                self.accum_service.set_active_params(self.wal_service.get_state().params)

            return {
                "receipt": asdict(receipt),
                "intake": asdict(intake_report),
                "reduced": {
                    "zone_key": reduced.zone_key, "tariff_version": reduced.tariff_version, "shard_count": reduced.shard_count,
                    "active_count": reduced.active_count, "offline_count": reduced.offline_count,
                    "total_cooling_rt": reduced.total_cooling_rt, "mean_cooling_rt": reduced.mean_cooling_rt,
                    "variance_rt": reduced.variance_rt, "digest": reduced.digest,
                },
                "verdict": asdict(verdict),
                "updated_params": asdict(self.wal_service.get_state().params),
                "ledger": asdict(self.wal_service.ledger_summary(round_id=shard_id)),
            }

    # ------------------------------------------------------------------
    # Shard retraction and cross-module tariff rollback
    # ------------------------------------------------------------------

    def retract_shard(
        self, shard_id: str, tariff_version: int, expected_lock_rev: int, idempotency_key: str, zone_key: str = "zone-all"
    ) -> Dict[str, Any]:
        """Retract a late or erroneous shard in WAL and live reducer registry."""
        with self._op_lock:
            wal_receipt: RetractionReceipt = self.wal_service.retract_committed_shard(
                shard_id, tariff_version, expected_lock_rev, idempotency_key
            )
            reducer_ret = self.reducer_service.retract_shard(tariff_version, shard_id, zone_key=zone_key)
            return {
                "wal_retraction": asdict(wal_receipt),
                "remaining_shards": reducer_ret.remaining_shards,
                "updated_total_cooling_rt": reducer_ret.updated_zone.total_cooling_rt,
                "updated_digest": reducer_ret.updated_zone.digest,
            }

    def rollback_tariff(self, target_version: int, expected_lock_rev: int, idempotency_key: str) -> Dict[str, Any]:
        """Roll back tariff version in WAL and propagate isolation across M5/M4/M3."""
        with self._op_lock:
            receipt: RollbackReceipt = self.wal_service.rollback_tariff_version(target_version, expected_lock_rev, idempotency_key)
            pruned_guard = self.guard_service.reset_to_schedule(receipt.restored_schedule)
            purged_accum = self.accum_service.rollback_to_checkpoint(receipt.restored_params)
            purged_reducer = self.reducer_service.isolate_tariff_version(target_version)
            return {
                "rollback_receipt": asdict(receipt),
                "propagated_isolation": {
                    "guard_events_pruned": pruned_guard,
                    "accum_versions_purged": purged_accum,
                    "reducer_versions_purged": purged_reducer,
                },
            }

    # ------------------------------------------------------------------
    # Round-aware split/out-of-order calibration
    # ------------------------------------------------------------------

    def open_round(
        self,
        round_id: str | None = None,
        cutoff_ts: int = 0,
        zone_key: str = "zone-all",
        shift_id: str = "",
    ) -> Dict[str, Any]:
        """Open (or fetch) a calibration round that can absorb multiple batches."""
        with self._op_lock:
            state = self.wal_service.get_state()
            rid = round_id or f"round-{uuid.uuid4().hex[:12]}"
            record = self.wal_service.ensure_round_open(rid, state.active_version, zone_key, cutoff_ts, shift_id)
            return asdict(record)

    def receive_round_batch(
        self,
        readings: Iterable[MeterReading],
        cutoff_ts: int,
        round_id: str | None = None,
        batch_id: str | None = None,
        zone_key: str = "zone-all",
        idempotency_key: str | None = None,
        shift_id: str = "",
        finalize: bool = False,
        finalize_idempotency_key: str | None = None,
        expected_lock_rev: int | None = None,
    ) -> Dict[str, Any]:
        """Durably confirm one arrival batch into a round ledger before calibration.

        Confirmed meters are committed to SQLite immediately, so an interruption
        never loses them. The parameter update happens once when the round is
        finalized, making any batch partition or arrival permutation equivalent
        to one full-batch calibration.
        """
        with self._op_lock:
            readings_list = list(readings)
            state = self.wal_service.get_state()
            rid = round_id or f"round-{uuid.uuid4().hex[:12]}"
            bid = batch_id or f"batch-{uuid.uuid4().hex[:10]}"

            feed_batch = self.feed_service.intake_readings(
                readings_list, self._feed_policy(cutoff_ts), batch_id=bid
            )
            intake_report = self.feed_service.summarize_intake(feed_batch)
            self.guard_service.update_schedule(state.schedule)
            self.guard_service.verify_batch_tariff_fence(feed_batch, strict=True)

            rows = self._build_meter_rows(
                readings_list, feed_batch, zone_key, state.lock_rev, time.time(), live_status="RECEIVED"
            )
            ack = self.wal_service.receive_meter_batch(
                round_id=rid, batch_id=bid, rows=rows, tariff_version=state.active_version,
                zone_key=zone_key, cutoff_ts=cutoff_ts, idempotency_key=idempotency_key, shift_id=shift_id,
            )
            result: Dict[str, Any] = {
                "ack": asdict(ack),
                "intake": asdict(intake_report),
                "round_id": rid,
                "batch_id": bid,
                "ledger": ack.ledger,
            }
            if finalize:
                fkey = finalize_idempotency_key or (
                    f"{idempotency_key}:finalize" if idempotency_key else f"finalize-{rid}-{bid}"
                )
                result["finalized"] = self.finalize_round(
                    rid, idempotency_key=fkey, expected_lock_rev=expected_lock_rev, zone_key=zone_key
                )
            return result

    # Friendly aliases matching common ledger/feed vocabulary.
    submit_round_batch = receive_round_batch
    report_meters = receive_round_batch
    receive_meters = receive_round_batch
    ingest_meters = receive_round_batch
    append_round_batch = receive_round_batch
    add_round_batch = receive_round_batch

    def finalize_round(
        self,
        round_id: str,
        idempotency_key: str,
        expected_lock_rev: int | None = None,
        zone_key: str | None = None,
    ) -> Dict[str, Any]:
        """Fold every confirmed batch of a round into one canonical calibration step."""
        with self._op_lock:
            record = self.wal_service.get_round(round_id)
            if record is None:
                raise RoundNotFoundError(f"calibration round not found: {round_id}")

            # Already booked: concurrent/retry callers only ever receive the original result.
            if record.status == "FINALIZED" and record.reduced is not None and record.params is not None:
                return self._round_result_payload(record, replayed=True)

            state = self.wal_service.get_state()
            base_params = self._sync_runtime_params(state)
            zone = zone_key or record.zone_key

            raw_rows = self.wal_service.meter_rows_for_round(round_id)
            reconstructed: List[MeterReading] = []
            for row in raw_rows:
                reading_json = str(row.get("reading_json") or "{}")
                if reading_json == "{}":
                    continue
                try:
                    reconstructed.append(MeterReading(**json.loads(reading_json)))
                except (TypeError, ValueError):
                    continue

            cutoff_ts = int(record.cutoff_ts or 0)
            if cutoff_ts <= 0 and reconstructed:
                cutoff_ts = max(r.interval_ts for r in reconstructed)
            feed_batch = self.feed_service.intake_readings(
                reconstructed, self._feed_policy(cutoff_ts), batch_id=f"round-{round_id}"
            )
            intake_report = self.feed_service.summarize_intake(feed_batch)
            self.guard_service.verify_batch_tariff_fence(feed_batch, strict=True)

            masked = self.mask_service.normalize_batch(feed_batch, policy=self.scaling_policy)
            shard = self.reducer_service.summarize_masked_batch(
                masked, shard_id=round_id, zone_key=zone, tariff_version=record.tariff_version
            )
            round_reduced = self.reducer_service.reduce_shards(
                (shard,), zone_key=zone, tariff_version=record.tariff_version
            )
            grad_shard = self.accum_service.compute_batch_gradient(
                masked, params=base_params, shard_id=f"grad-{round_id}"
            )
            step_result = self.accum_service.fold_and_apply(
                (grad_shard,), params=base_params, policy=self.decay_policy
            )
            verdict = self.guard_service.evaluate_zone_drift(
                round_reduced, step_result.updated_params, masked.period_counts, strict_fence=True
            )

            exp_rev = state.lock_rev if expected_lock_rev is None else int(expected_lock_rev)
            try:
                receipt = self.wal_service.commit_round_calibration(
                    round_id, round_reduced, step_result.updated_params, verdict,
                    exp_rev, idempotency_key, feed_digest=intake_report.feed_digest, shift_id=record.shift_id,
                )
            except Exception:
                self.accum_service.set_active_params(base_params)
                raise

            if receipt.deduplicated:
                self.accum_service.set_active_params(self.wal_service.get_state().params)
                self._register_round_contribution(round_id)
            else:
                self.reducer_service.register_shard(shard)
                self.accum_service.set_active_params(self.wal_service.get_state().params)

            finalized = self.wal_service.get_round(round_id)
            payload = self._round_result_payload(finalized, replayed=False, receipt=receipt)
            payload["intake"] = asdict(intake_report)
            payload["verdict"] = asdict(verdict)
            return payload

    complete_round = finalize_round
    close_round = finalize_round
    commit_round = finalize_round

    def _register_round_contribution(self, round_id: str) -> None:
        """Rebuild and register one round's reducer contribution from its ledger."""
        record = self.wal_service.get_round(round_id)
        if record is None or record.reduced is None:
            return
        raw_rows = self.wal_service.meter_rows_for_round(round_id)
        readings: List[MeterReading] = []
        for row in raw_rows:
            if str(row.get("status")) == "QUARANTINED_FUTURE":
                continue
            reading_json = str(row.get("reading_json") or "{}")
            if reading_json == "{}":
                continue
            try:
                readings.append(MeterReading(**json.loads(reading_json)))
            except (TypeError, ValueError):
                continue
        if not readings:
            return
        cutoff = max(r.interval_ts for r in readings)
        feed_batch = self.feed_service.intake_readings(readings, self._feed_policy(cutoff), batch_id=f"restore-{round_id}")
        masked = self.mask_service.normalize_batch(feed_batch, policy=self.scaling_policy)
        contribution = self.reducer_service.summarize_masked_batch(
            masked, shard_id=round_id, zone_key=record.zone_key, tariff_version=record.tariff_version
        )
        self.reducer_service.register_shard(contribution)

    def _round_result_payload(
        self, record: Any, *, replayed: bool, receipt: CommitReceipt | None = None
    ) -> Dict[str, Any]:
        """Build the canonical round calibration response from a persisted record."""
        if receipt is None and record is not None and record.commit_rev:
            receipt = CommitReceipt(
                idempotency_key=record.idempotency_key or "", deduplicated=True,
                shard_id=record.round_id, tariff_version=record.tariff_version,
                new_lock_rev=record.commit_rev, step_index=record.step_index,
                zone_digest=record.round_digest,
            )
        reduced = record.reduced if record is not None else None
        reduced_view = None
        if reduced is not None:
            reduced_view = {
                "zone_key": reduced.zone_key, "tariff_version": reduced.tariff_version,
                "shard_count": reduced.shard_count, "active_count": reduced.active_count,
                "offline_count": reduced.offline_count, "total_cooling_rt": reduced.total_cooling_rt,
                "mean_cooling_rt": reduced.mean_cooling_rt, "variance_rt": reduced.variance_rt,
                "digest": reduced.digest,
            }
        params = record.params if record is not None and record.params is not None else self.wal_service.get_state().params
        return {
            "receipt": asdict(receipt) if receipt is not None else None,
            "round": asdict(record) if record is not None else None,
            "round_id": record.round_id if record is not None else None,
            "round_status": record.status if record is not None else None,
            "replayed": bool(replayed),
            "reduced": reduced_view,
            "updated_params": asdict(params),
            "ledger": asdict(self.wal_service.ledger_summary(round_id=record.round_id if record else None)),
        }

    def calibrate_round(
        self,
        readings: Iterable[MeterReading],
        cutoff_ts: int,
        round_id: str | None = None,
        zone_key: str = "zone-all",
        expected_lock_rev: int | None = 1,
        idempotency_key: str | None = None,
        shift_id: str = "",
        batch_id: str | None = None,
    ) -> Dict[str, Any]:
        """One-shot round calibration: book all meters then apply exactly one step."""
        rid = round_id or (f"round-{idempotency_key}" if idempotency_key else f"round-{uuid.uuid4().hex[:12]}")
        fkey = idempotency_key or f"round-commit-{rid}"
        self.receive_round_batch(
            readings, cutoff_ts, round_id=rid, batch_id=batch_id or f"cal-{rid}",
            zone_key=zone_key, idempotency_key=None, shift_id=shift_id,
        )
        return self.finalize_round(
            rid, idempotency_key=fkey,
            expected_lock_rev=expected_lock_rev, zone_key=zone_key,
        )

    calibrate_round_batch = calibrate_round
    run_round_calibration = calibrate_round

    # ------------------------------------------------------------------
    # Ledger queries and interruption recovery
    # ------------------------------------------------------------------

    def ledger_report(
        self,
        round_id: str | None = None,
        tariff_version: int | None = None,
        zone_key: str | None = None,
    ) -> Dict[str, Any]:
        """Return the restart-safe continuation ledger summary (续报台账)."""
        return asdict(self.wal_service.ledger_summary(
            round_id=round_id, tariff_version=tariff_version, zone_key=zone_key
        ))

    ledger = ledger_report
    get_ledger = ledger_report
    query_ledger = ledger_report
    ledger_summary = ledger_report
    continuation_ledger = ledger_report
    continuation_report = ledger_report
    cold_ton_ledger = ledger_report
    ledger_totals = ledger_report

    def recover(self) -> Dict[str, Any]:
        """Rebuild in-memory reducer/params state from durable ledger after restart."""
        with self._op_lock:
            state = self.wal_service.get_state()
            self.guard_service.update_schedule(state.schedule)
            self.accum_service.set_active_params(state.params)

            groups = self.wal_service.list_ledger_groups()
            restored = 0
            for group in groups:
                gid = str(group["round_id"])
                live_rows = self.wal_service.meter_rows_for_round(gid)
                if not live_rows:
                    continue
                try:
                    self._register_round_contribution(gid)
                    restored += 1
                except Exception:
                    # A corrupt/partial group must not block recovery of the rest.
                    continue
            open_rounds = [r.round_id for r in self.wal_service.list_rounds(status="OPEN")]
            summary = self.wal_service.ledger_summary()
            return {
                "recovered_groups": restored,
                "open_rounds": open_rounds,
                "ledger": asdict(summary),
                "active_version": state.active_version,
                "lock_rev": state.lock_rev,
                "params": asdict(state.params),
            }

    resume = recover
    recover_state = recover
    recover_interrupted = recover

    def resume_round(
        self,
        round_id: str,
        idempotency_key: str | None = None,
        expected_lock_rev: int | None = None,
    ) -> Dict[str, Any]:
        """Recover process state and finalize an interrupted OPEN round."""
        self.recover()
        fkey = idempotency_key or f"resume-{round_id}-{uuid.uuid4().hex[:8]}"
        return self.finalize_round(round_id, idempotency_key=fkey, expected_lock_rev=expected_lock_rev)

    # ------------------------------------------------------------------
    # Shift handover adjudication
    # ------------------------------------------------------------------

    def global_chiller_roster(self) -> Dict[str, tuple[str, ...]]:
        """Derive the shared-chiller floor roster from every booked meter group."""
        roster: Dict[str, set[str]] = {}
        for entry in self.wal_service.list_meter_ledger():
            key = f"{entry.plant_id}|{entry.unit_id}"
            roster.setdefault(key, set()).add(entry.floor_code)
        return {key: tuple(sorted(floors)) for key, floors in roster.items()}

    def _candidate_from_dict(self, raw: Mapping[str, Any]) -> HandoverCandidate:
        params_raw = raw.get("params") or {}
        params = LoadModelParams(**params_raw) if isinstance(params_raw, Mapping) else params_raw
        coverages_raw = raw.get("coverages") or ()
        from icestorage_chiller_inv.shift_handover.contracts import ChillerCoverage

        coverages = []
        for cov in coverages_raw:
            if isinstance(cov, ChillerCoverage):
                coverages.append(cov)
            elif isinstance(cov, Mapping):
                coverages.append(ChillerCoverage(
                    plant_id=str(cov["plant_id"]), unit_id=str(cov["unit_id"]),
                    expected_floors=tuple(cov.get("expected_floors", ())),
                    active_floors=tuple(cov.get("active_floors", ())),
                    offline_floors=tuple(cov.get("offline_floors", ())),
                    accounted_floors=tuple(cov.get("accounted_floors", ())),
                    missing_floors=tuple(cov.get("missing_floors", ())),
                ))
        return HandoverCandidate(
            candidate_id=str(raw["candidate_id"]),
            tariff_version=int(raw.get("tariff_version", params.tariff_version)),
            zone_key=str(raw.get("zone_key", "zone-all")),
            params=params, active_count=int(raw.get("active_count", 0)),
            total_cooling_rt=float(raw.get("total_cooling_rt", 0.0)),
            status=str(raw.get("status", "FINALIZED")),
            verdict_allowed=bool(raw.get("verdict_allowed", True)),
            step_index=int(raw.get("step_index", params.step_index)),
            coverages=tuple(coverages), source=str(raw.get("source", "external")),
        )

    def build_handover_candidates(self, active_tariff_version: int) -> List[HandoverCandidate]:
        """Build adjudication candidates from finalized rounds and committed shards."""
        roster = self.global_chiller_roster()
        candidates: List[HandoverCandidate] = []
        seen_ids: set[str] = set()
        for record in self.wal_service.list_rounds(status="FINALIZED"):
            if record.tariff_version != active_tariff_version or record.params is None:
                continue
            entries = self.wal_service.list_meter_ledger(round_id=record.round_id)
            candidate = self.handover_adjudicator.build_candidate(
                candidate_id=record.round_id,
                params=record.params,
                readings=entries,
                tariff_version=record.tariff_version,
                zone_key=record.zone_key,
                active_count=record.active_count,
                total_cooling_rt=record.received_rt,
                status="FINALIZED",
                verdict_allowed=True,
                roster=roster,
                source="round",
                reduced=record.reduced,
                step_index=record.step_index,
            )
            candidates.append(candidate)
            seen_ids.add(record.round_id)

        for shard in self.wal_service.list_committed_shards(tariff_version=active_tariff_version):
            sid = str(shard["shard_id"])
            if sid in seen_ids:
                continue
            params = self.wal_service.latest_params_for_rev(int(shard["commit_rev"]), active_tariff_version)
            if params is None:
                continue
            entries = self.wal_service.list_meter_ledger(round_id=sid)
            reduced = None
            full_json = str(shard["reduced_full_json"] or "")
            if full_json:
                try:
                    from icestorage_chiller_inv.ice_ton_reducer.contracts import ReducedZoneLoad

                    reduced = ReducedZoneLoad(**json.loads(full_json))
                except (TypeError, ValueError):
                    reduced = None
            candidate = self.handover_adjudicator.build_candidate(
                candidate_id=sid, params=params, readings=entries,
                tariff_version=active_tariff_version, zone_key=str(shard["zone_key"]),
                active_count=(reduced.active_count if reduced else len(entries)),
                total_cooling_rt=(reduced.total_cooling_rt if reduced else 0.0),
                status="COMMITTED", verdict_allowed=True, roster=roster, source="shard", reduced=reduced,
            )
            candidates.append(candidate)
            seen_ids.add(sid)
        return candidates

    def adjudicate_handover(
        self,
        candidates: Sequence[HandoverCandidate | Mapping[str, Any]] | None = None,
        policy: HandoverPolicy | None = None,
        shift_id: str | None = None,
        roster: Mapping[str, Sequence[str]] | None = None,
        active_tariff_version: int | None = None,
        activate: bool = False,
        idempotency_key: str | None = None,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """Let the system rule which calibration results supply shift-handover params."""
        with self._op_lock:
            state = self.wal_service.get_state()
            active_ver = int(active_tariff_version or state.active_version)
            cfg = policy or self.handover_policy

            if candidates is None:
                candidate_objs = self.build_handover_candidates(active_ver)
                effective_roster = roster if roster is not None else self.global_chiller_roster()
            else:
                candidate_objs = [
                    c if isinstance(c, HandoverCandidate) else self._candidate_from_dict(c)
                    for c in candidates
                ]
                effective_roster = roster or {}

            report = self.handover_adjudicator.adjudicate(
                candidate_objs, policy=cfg,
                shift_id=shift_id or f"shift-{time.strftime('%Y%m%d-%H%M%S')}",
                active_tariff_version=active_ver, roster=effective_roster,
            )
            report_dict = asdict(report)
            if persist:
                decision_id = idempotency_key or f"handover-{report.adjudication_digest[:20]}"
                self.wal_service.save_handover_record(
                    decision_id, report.shift_id, active_ver, report.selected_candidate_id,
                    report.has_usable_params, report_dict, idempotency_key,
                )
            if activate and report.selected_params is not None:
                self.accum_service.set_active_params(report.selected_params)
            return report_dict

    handover = adjudicate_handover
    evaluate_handover = adjudicate_handover

    def latest_handover(self, shift_id: str | None = None) -> Dict[str, Any] | None:
        """Return the most recent persisted handover adjudication."""
        record = self.wal_service.latest_handover_record(shift_id)
        return asdict(record) if record is not None else None

    # ------------------------------------------------------------------
    # Parity probe (unchanged orchestration entry)
    # ------------------------------------------------------------------

    def run_parity_probe(self, item_count: int = 48, seed: int = 9610) -> Dict[str, Any]:
        """Execute deterministic order/split parity and extreme-scale sweep checks."""
        state = self.wal_service.get_state()
        cutoff = 1_700_000_900
        readings = self.probe_service.generate_synthetic_readings(
            item_count, seed=seed, tariff_version=state.active_version, cutoff_ts=cutoff, include_offline=True, include_future=True
        )
        parity = self.probe_service.verify_order_and_split_parity(
            readings, FeedPolicy(cutoff_ts=cutoff, missing_sentinel=self.missing_sentinel), state.params, micro_batch_size=5, seed=seed
        )
        sweep = self.probe_service.verify_scale_and_offset_sweep(state.active_version, cutoff_ts=cutoff)
        return {"parity": asdict(parity), "scale_sweep": asdict(sweep)}
