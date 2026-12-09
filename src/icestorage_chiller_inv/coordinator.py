"""End-to-end calibration coordinator and cross-module rollback propagator."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, Iterable

from icestorage_chiller_inv.bms_snapshot_wal import (
    BmsSnapshotWalService,
    CommitReceipt,
    RetractionReceipt,
    RollbackReceipt,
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
from icestorage_chiller_inv.tariff_drift_guard import (
    TariffDriftGuardService,
    TariffSchedule,
)


class ChillerCalibrationCoordinator:
    """Orchestrates M1-M7 subsystems with WAL locking and cross-module rollback."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        initial_schedule: TariffSchedule | None = None,
        decay_policy: DecayPolicy | None = None,
        scaling_policy: ZoneScalingPolicy | None = None,
        missing_sentinel: float = -9999.0,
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
        self.decay_policy = decay_policy or DecayPolicy()
        self.scaling_policy = scaling_policy or ZoneScalingPolicy()
        self.missing_sentinel = missing_sentinel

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
        return cls(db_path, schedule, decay_pol, scale_pol, float(cal.get("missing_sentinel", -9999.0)))

    def close(self) -> None:
        """Release SQLite WAL resources."""
        self.wal_service.close()

    def current_state(self) -> SnapshotState:
        """Return persistent BMS snapshot state."""
        return self.wal_service.get_state()

    def publish_tariff(self, schedule: TariffSchedule, expected_lock_rev: int, idempotency_key: str) -> SnapshotState:
        """Publish a new tariff schedule in WAL and propagate to guard and accumulator."""
        state = self.wal_service.publish_tariff_version(schedule, expected_lock_rev, idempotency_key)
        self.guard_service.update_schedule(state.schedule)
        self.accum_service.set_active_params(state.params)
        return state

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
        state = self.wal_service.get_state()
        self.guard_service.update_schedule(state.schedule)
        active_params = self.accum_service.get_active_params()
        if active_params is None or active_params.tariff_version != state.active_version:
            active_params = state.params
            self.accum_service.set_active_params(active_params)

        feed_batch = self.feed_service.intake_readings(
            readings, FeedPolicy(cutoff_ts=cutoff_ts, missing_sentinel=self.missing_sentinel), batch_id=shard_id
        )
        intake_report = self.feed_service.summarize_intake(feed_batch)
        self.guard_service.verify_batch_tariff_fence(feed_batch, strict=True)

        masked = self.mask_service.normalize_batch(feed_batch, policy=self.scaling_policy)
        shard = self.reducer_service.summarize_masked_batch(masked, shard_id=shard_id, zone_key=zone_key, tariff_version=state.active_version)
        reduced = self.reducer_service.register_shard(shard)
        grad_shard = self.accum_service.compute_batch_gradient(masked, params=active_params, shard_id=shard_id)
        step_result = self.accum_service.fold_and_apply((grad_shard,), params=active_params, policy=self.decay_policy)
        verdict = self.guard_service.evaluate_zone_drift(reduced, step_result.updated_params, masked.period_counts, strict_fence=True)

        try:
            receipt: CommitReceipt = self.wal_service.commit_calibration_step(
                shard_id, reduced, step_result.updated_params, verdict, expected_lock_rev, idempotency_key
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
        }

    def retract_shard(
        self, shard_id: str, tariff_version: int, expected_lock_rev: int, idempotency_key: str, zone_key: str = "zone-all"
    ) -> Dict[str, Any]:
        """Retract a late or erroneous shard in WAL and live reducer registry."""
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
