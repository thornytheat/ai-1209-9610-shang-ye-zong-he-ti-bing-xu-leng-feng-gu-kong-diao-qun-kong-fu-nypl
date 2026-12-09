"""Contracts for SQLite WAL BMS snapshot persistence, optimistic locking, and rollback."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

from icestorage_chiller_inv.load_decay_accum.contracts import LoadModelParams
from icestorage_chiller_inv.tariff_drift_guard.contracts import TariffSchedule


class OptimisticLockError(RuntimeError):
    """Raised when expected_lock_rev does not match the current SQLite WAL control state."""


class VersionConflictError(RuntimeError):
    """Raised when a commit or rollback targets an incompatible or unknown tariff version."""


class RoundNotFoundError(RuntimeError):
    """Raised when a calibration round or meter ledger group does not exist."""


@dataclass(frozen=True)
class SnapshotState:
    """Current persistent BMS tariff schedule, model checkpoint, and lock revision."""

    active_version: int
    lock_rev: int
    schedule: TariffSchedule
    params: LoadModelParams
    committed_shard_count: int
    wal_mode: str


@dataclass(frozen=True)
class CommitReceipt:
    """Result of committing a calibrated cooling-load shard under optimistic locking."""

    idempotency_key: str
    deduplicated: bool
    shard_id: str
    tariff_version: int
    new_lock_rev: int
    step_index: int
    zone_digest: str


@dataclass(frozen=True)
class RetractionReceipt:
    """Result of marking a committed shard as retracted in the WAL ledger."""

    idempotency_key: str
    deduplicated: bool
    shard_id: str
    tariff_version: int
    existed: bool
    new_lock_rev: int


@dataclass(frozen=True)
class RollbackReceipt:
    """Result of rolling back tariff version and marking superseded artifacts ROLLED_BACK."""

    idempotency_key: str
    deduplicated: bool
    from_version: int
    to_version: int
    new_lock_rev: int
    restored_schedule: TariffSchedule
    restored_params: LoadModelParams
    rolled_back_shards: int
    rolled_back_checkpoints: int


@dataclass(frozen=True)
class WalAuditEntry:
    """Persistent WAL audit journal entry."""

    seq: int
    event_type: str
    tariff_version: int
    lock_rev: int
    detail_json: str
    created_at: float


@dataclass(frozen=True)
class MeterLedgerEntry:
    """One confirmed meter row in the continuation cold-ton ledger."""

    ledger_seq: int
    round_id: str
    batch_id: str
    canonical_key: str
    tariff_version: int
    interval_ts: int
    plant_id: str
    floor_code: str
    unit_id: str
    seq_no: int
    tou_period: str
    cooling_rt: float | None
    chiller_kw: float | None
    ice_melt_ratio: float
    is_offline: bool
    mask_reason: str
    active_weight: float
    cooling_rt_active: float
    chiller_kw_active: float
    zone_key: str
    status: str
    idempotency_key: str | None
    received_rev: int
    created_at: float


@dataclass(frozen=True)
class LedgerSummary:
    """Aggregate view of the durable meter ledger (the restart-safe 续报台账)."""

    round_id: str | None
    tariff_version: int | None
    zone_key: str | None
    meter_count: int
    total_rows: int
    active_count: int
    offline_count: int
    quarantined_count: int
    duplicate_dropped: int
    round_count: int
    total_cooling_rt: float
    total_chiller_kw: float
    ledger_digest: str
    status_counts: Dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class RoundRecord:
    """Persistent calibration round grouping split/out-of-order meter batches."""

    round_id: str
    tariff_version: int
    zone_key: str
    cutoff_ts: int
    status: str
    batch_count: int
    meter_count: int
    duplicate_dropped: int
    active_count: int
    offline_count: int
    received_rt: float
    feed_digest: str
    round_digest: str
    reduced: Any
    params: LoadModelParams | None
    step_index: int
    commit_rev: int
    idempotency_key: str | None
    shift_id: str
    created_at: float
    updated_at: float
    finalized_at: float | None


@dataclass(frozen=True)
class MeterReceiptAck:
    """Durable acknowledgement that a meter batch was booked into the ledger."""

    round_id: str
    batch_id: str
    status: str
    received: int
    booked: int
    duplicate_dropped: int
    active_count: int
    round_status: str
    idempotency_key: str | None
    deduplicated: bool
    ledger: Dict[str, Any]


@dataclass(frozen=True)
class HandoverRecord:
    """Persisted shift-handover adjudication decision."""

    decision_id: str
    shift_id: str
    tariff_version: int
    selected_candidate_id: str | None
    has_usable_params: bool
    report: Dict[str, Any]
    idempotency_key: str | None
    created_at: float
