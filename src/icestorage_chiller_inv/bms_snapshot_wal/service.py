"""SQLite WAL state store with BEGIN IMMEDIATE locking, idempotency, and rollback."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time
from decimal import Decimal, localcontext
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from icestorage_chiller_inv.ice_ton_reducer.contracts import ReducedZoneLoad
from icestorage_chiller_inv.load_decay_accum.contracts import LoadModelParams
from icestorage_chiller_inv.tariff_drift_guard.contracts import DriftVerdict, TariffSchedule

from .contracts import (
    CommitReceipt,
    HandoverRecord,
    LedgerSummary,
    MeterLedgerEntry,
    MeterReceiptAck,
    OptimisticLockError,
    RetractionReceipt,
    RollbackReceipt,
    RoundNotFoundError,
    RoundRecord,
    SnapshotState,
    VersionConflictError,
    WalAuditEntry,
)

_LEDGER_DEC_PREC = 80

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS bms_control_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    active_tariff_version INTEGER NOT NULL,
    lock_rev INTEGER NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS tariff_versions (
    version INTEGER PRIMARY KEY,
    schedule_json TEXT NOT NULL,
    rule_digest TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS calibration_checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    tariff_version INTEGER NOT NULL,
    step_index INTEGER NOT NULL,
    params_json TEXT NOT NULL,
    zone_digest TEXT NOT NULL,
    status TEXT NOT NULL,
    lock_rev INTEGER NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS shard_ledger (
    tariff_version INTEGER NOT NULL,
    shard_id TEXT NOT NULL,
    zone_key TEXT NOT NULL,
    status TEXT NOT NULL,
    reduced_json TEXT NOT NULL,
    commit_rev INTEGER NOT NULL,
    reduced_full_json TEXT DEFAULT '',
    PRIMARY KEY (tariff_version, shard_id)
);
CREATE TABLE IF NOT EXISTS idempotency_ledger (
    idempotency_key TEXT PRIMARY KEY,
    operation TEXT NOT NULL,
    tariff_version INTEGER NOT NULL,
    result_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS wal_audit_trail (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    tariff_version INTEGER NOT NULL,
    lock_rev INTEGER NOT NULL,
    detail_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS meter_ledger (
    ledger_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    round_id TEXT NOT NULL,
    batch_id TEXT NOT NULL DEFAULT '',
    zone_key TEXT NOT NULL DEFAULT 'zone-all',
    canonical_key TEXT NOT NULL,
    tariff_version INTEGER NOT NULL,
    interval_ts INTEGER NOT NULL,
    plant_id TEXT NOT NULL,
    floor_code TEXT NOT NULL,
    unit_id TEXT NOT NULL,
    seq_no INTEGER NOT NULL,
    tou_period TEXT NOT NULL,
    cooling_rt REAL,
    chiller_kw REAL,
    ice_melt_ratio REAL NOT NULL DEFAULT 0.0,
    is_offline INTEGER NOT NULL DEFAULT 0,
    mask_reason TEXT NOT NULL DEFAULT '',
    active_weight REAL NOT NULL DEFAULT 0.0,
    cooling_rt_active REAL NOT NULL DEFAULT 0.0,
    chiller_kw_active REAL NOT NULL DEFAULT 0.0,
    reading_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'RECEIVED',
    idempotency_key TEXT,
    received_rev INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    UNIQUE(round_id, canonical_key)
);
CREATE INDEX IF NOT EXISTS idx_meter_ledger_round_status ON meter_ledger(round_id, status);
CREATE INDEX IF NOT EXISTS idx_meter_ledger_version ON meter_ledger(tariff_version);
CREATE INDEX IF NOT EXISTS idx_meter_ledger_group ON meter_ledger(round_id);
CREATE TABLE IF NOT EXISTS calibration_rounds (
    round_id TEXT PRIMARY KEY,
    tariff_version INTEGER NOT NULL,
    zone_key TEXT NOT NULL,
    cutoff_ts INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    batch_count INTEGER NOT NULL DEFAULT 0,
    meter_count INTEGER NOT NULL DEFAULT 0,
    duplicate_dropped INTEGER NOT NULL DEFAULT 0,
    active_count INTEGER NOT NULL DEFAULT 0,
    offline_count INTEGER NOT NULL DEFAULT 0,
    received_rt REAL NOT NULL DEFAULT 0.0,
    feed_digest TEXT NOT NULL DEFAULT '',
    round_digest TEXT NOT NULL DEFAULT '',
    reduced_json TEXT NOT NULL DEFAULT '{}',
    params_json TEXT NOT NULL DEFAULT '{}',
    step_index INTEGER NOT NULL DEFAULT 0,
    commit_rev INTEGER NOT NULL DEFAULT 0,
    idempotency_key TEXT,
    shift_id TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    finalized_at REAL
);
CREATE INDEX IF NOT EXISTS idx_rounds_status ON calibration_rounds(status, tariff_version);
CREATE TABLE IF NOT EXISTS handover_records (
    decision_id TEXT PRIMARY KEY,
    shift_id TEXT NOT NULL,
    tariff_version INTEGER NOT NULL,
    selected_candidate_id TEXT,
    has_usable_params INTEGER NOT NULL,
    report_json TEXT NOT NULL,
    idempotency_key TEXT,
    created_at REAL NOT NULL
);
"""

_METER_COLUMNS = (
    "round_id", "batch_id", "zone_key", "canonical_key", "tariff_version", "interval_ts",
    "plant_id", "floor_code", "unit_id", "seq_no", "tou_period", "cooling_rt", "chiller_kw",
    "ice_melt_ratio", "is_offline", "mask_reason", "active_weight", "cooling_rt_active",
    "chiller_kw_active", "reading_json", "status", "idempotency_key", "received_rev",
    "created_at",
)


class BmsSnapshotWalService:
    """Persistent WAL state manager for BMS tariff versions and chiller calibrations."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        # One connection is shared by the ThreadingHTTPServer workers; serialize every
        # statement batch so concurrent retries cannot interleave BEGIN/COMMIT on it.
        self._tx_lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._wal_mode = self._configure_pragmas()
        self._conn.executescript(_SCHEMA_SQL)
        self._migrate_schema()

    def close(self) -> None:
        """Close the underlying SQLite connection cleanly."""
        with self._tx_lock:
            self._conn.close()

    def _migrate_schema(self) -> None:
        """Add columns introduced after the initial snapshot to older database files."""
        existing = {str(r["name"]) for r in self._conn.execute("PRAGMA table_info(shard_ledger)").fetchall()}
        if "reduced_full_json" not in existing:
            self._conn.execute("ALTER TABLE shard_ledger ADD COLUMN reduced_full_json TEXT DEFAULT ''")

    def _configure_pragmas(self) -> str:
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 5000")
        row = self._conn.execute("PRAGMA journal_mode = WAL").fetchone()
        self._conn.execute("PRAGMA synchronous = NORMAL")
        return str(row[0]) if row else "memory"

    def _dump(self, obj: Any) -> str:
        return json.dumps(asdict(obj), sort_keys=True, ensure_ascii=False)

    def _run_immediate(self, fn: Any) -> Any:
        with self._tx_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                res = fn()
                self._conn.execute("COMMIT")
                return res
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _read_all(self, sql: str, params: Sequence[Any] = ()) -> List[sqlite3.Row]:
        """Run a read query under the same connection lock as write transactions."""
        with self._tx_lock:
            return list(self._conn.execute(sql, params).fetchall())

    def _read_one(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
        """Run a single-row read query under the connection lock."""
        with self._tx_lock:
            return self._conn.execute(sql, params).fetchone()

    def _insert_checkpoint(
        self, ver: int, params: LoadModelParams, digest: str, rev: int, now: float
    ) -> None:
        self._conn.execute(
            "INSERT INTO calibration_checkpoints VALUES (?, ?, ?, ?, ?, 'ACTIVE', ?, ?)",
            (f"ckpt-v{ver}-s{params.step_index}-r{rev}", ver, params.step_index, self._dump(params), digest, rev, now),
        )

    def _record_idem_and_audit(
        self, key: str, op: str, event: str, ver: int, rev: int, payload: Dict[str, Any], detail: Dict[str, Any], now: float
    ) -> None:
        self._conn.execute(
            "INSERT INTO idempotency_ledger VALUES (?, ?, ?, ?, ?)",
            (key, op, ver, json.dumps(payload, sort_keys=True), now),
        )
        self._conn.execute(
            "INSERT INTO wal_audit_trail(event_type, tariff_version, lock_rev, detail_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (event, ver, rev, json.dumps(detail, sort_keys=True), now),
        )

    def ensure_initialized(
        self,
        initial_schedule: TariffSchedule | None = None,
        initial_params: LoadModelParams | None = None,
    ) -> SnapshotState:
        """Seed initial tariff version and baseline checkpoint if the store is empty."""
        sched = initial_schedule or TariffSchedule(version=1)
        params = initial_params or LoadModelParams(tariff_version=sched.version, step_index=0)

        def _init_tx() -> None:
            if self._conn.execute("SELECT 1 FROM bms_control_state WHERE id = 1").fetchone() is not None:
                return
            now = time.time()
            self._conn.execute(
                "INSERT INTO tariff_versions VALUES (?, ?, ?, ?)",
                (sched.version, self._dump(sched), sched.rule_digest(), now),
            )
            self._conn.execute("INSERT INTO bms_control_state VALUES (1, ?, 1, ?)", (sched.version, now))
            self._insert_checkpoint(sched.version, params, "genesis", 1, now)
            self._conn.execute(
                "INSERT INTO wal_audit_trail(event_type, tariff_version, lock_rev, detail_json, created_at) VALUES (?, ?, 1, ?, ?)",
                ("store_initialized", sched.version, json.dumps({"digest": sched.rule_digest()}), now),
            )

        self._run_immediate(_init_tx)
        return self.get_state()

    def get_state(self) -> SnapshotState:
        """Read current control state, active schedule, latest active params, and shard count."""
        ctrl = self._read_one("SELECT active_tariff_version, lock_rev FROM bms_control_state WHERE id = 1")
        if ctrl is None:
            raise RuntimeError("WAL store is not initialized")
        ver, lock_rev = int(ctrl["active_tariff_version"]), int(ctrl["lock_rev"])
        t_row = self._read_one("SELECT schedule_json FROM tariff_versions WHERE version = ?", (ver,))
        if t_row is None:
            raise VersionConflictError(f"missing tariff version {ver}")
        sched = TariffSchedule(**json.loads(str(t_row["schedule_json"])))
        c_row = self._read_one(
            "SELECT params_json FROM calibration_checkpoints WHERE tariff_version = ? AND status = 'ACTIVE' ORDER BY lock_rev DESC, step_index DESC LIMIT 1",
            (ver,),
        )
        params = LoadModelParams(**json.loads(str(c_row["params_json"]))) if c_row else LoadModelParams(tariff_version=ver, step_index=0)
        cnt = self._read_one(
            "SELECT COUNT(*) AS cnt FROM shard_ledger WHERE tariff_version = ? AND status = 'COMMITTED'", (ver,)
        )
        return SnapshotState(ver, lock_rev, sched, params, int(cnt["cnt"]) if cnt else 0, self._wal_mode)

    def _check_idempotency(self, key: str, operation: str) -> Dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT operation, result_json FROM idempotency_ledger WHERE idempotency_key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        if str(row["operation"]) != operation:
            raise VersionConflictError(f"idempotency key {key} reused across operations {row['operation']} vs {operation}")
        return dict(json.loads(str(row["result_json"])))

    def _require_lock_rev(self, expected_lock_rev: int) -> Tuple[int, int]:
        ctrl = self._conn.execute("SELECT active_tariff_version, lock_rev FROM bms_control_state WHERE id = 1").fetchone()
        if ctrl is None:
            raise RuntimeError("WAL store is not initialized")
        ver, cur_rev = int(ctrl["active_tariff_version"]), int(ctrl["lock_rev"])
        if cur_rev != expected_lock_rev:
            raise OptimisticLockError(f"optimistic lock conflict: expected={expected_lock_rev}, current={cur_rev}")
        return ver, cur_rev

    def publish_tariff_version(
        self,
        schedule: TariffSchedule,
        expected_lock_rev: int,
        idempotency_key: str,
        seed_params: LoadModelParams | None = None,
    ) -> SnapshotState:
        """Activate a new tariff version under BEGIN IMMEDIATE optimistic locking."""

        def _tx() -> None:
            if self._check_idempotency(idempotency_key, "publish_tariff") is not None:
                return
            _, cur_rev = self._require_lock_rev(expected_lock_rev)
            new_rev, now = cur_rev + 1, time.time()
            self._conn.execute(
                "INSERT INTO tariff_versions VALUES (?, ?, ?, ?) ON CONFLICT(version) DO UPDATE SET schedule_json=excluded.schedule_json, rule_digest=excluded.rule_digest",
                (schedule.version, self._dump(schedule), schedule.rule_digest(), now),
            )
            self._conn.execute(
                "UPDATE bms_control_state SET active_tariff_version = ?, lock_rev = ?, updated_at = ? WHERE id = 1",
                (schedule.version, new_rev, now),
            )
            params = seed_params or LoadModelParams(tariff_version=schedule.version, step_index=0)
            self._insert_checkpoint(schedule.version, params, schedule.rule_digest(), new_rev, now)
            self._record_idem_and_audit(
                idempotency_key, "publish_tariff", "tariff_published", schedule.version, new_rev,
                {"new_lock_rev": new_rev}, {"digest": schedule.rule_digest()}, now,
            )

        self._run_immediate(_tx)
        return self.get_state()

    def commit_calibration_step(
        self,
        shard_id: str,
        reduced: ReducedZoneLoad,
        new_params: LoadModelParams,
        verdict: DriftVerdict,
        expected_lock_rev: int,
        idempotency_key: str,
        meter_rows: Sequence[Dict[str, Any]] | None = None,
    ) -> CommitReceipt:
        """Persist a calibrated shard and model checkpoint inside BEGIN IMMEDIATE."""

        def _tx() -> CommitReceipt:
            cached = self._check_idempotency(idempotency_key, "commit_step")
            if cached is not None:
                return CommitReceipt(idempotency_key, True, **cached)
            active_ver, cur_rev = self._require_lock_rev(expected_lock_rev)
            if reduced.tariff_version != active_ver or new_params.tariff_version != active_ver:
                raise VersionConflictError(f"version conflict: reduced={reduced.tariff_version}, active={active_ver}")
            if not verdict.allowed:
                raise ValueError(f"drift verdict blocked commit: {verdict.reason}")

            new_rev, now = cur_rev + 1, time.time()
            red_json = json.dumps({"zone": reduced.zone_key, "rt": reduced.total_cooling_rt, "digest": reduced.digest}, sort_keys=True)
            full_red_json = self._dump(reduced)
            self._conn.execute(
                "INSERT INTO shard_ledger VALUES (?, ?, ?, 'COMMITTED', ?, ?, ?) ON CONFLICT(tariff_version, shard_id) DO UPDATE SET status='COMMITTED', reduced_json=excluded.reduced_json, commit_rev=excluded.commit_rev, reduced_full_json=excluded.reduced_full_json",
                (active_ver, shard_id, reduced.zone_key, red_json, new_rev, full_red_json),
            )
            if meter_rows:
                self._insert_meter_rows_locked(meter_rows, round_id=shard_id, rev=new_rev, now=now, status="CALIBRATED", idem_key=idempotency_key)
            self._insert_checkpoint(active_ver, new_params, reduced.digest, new_rev, now)
            self._conn.execute("UPDATE bms_control_state SET lock_rev = ?, updated_at = ? WHERE id = 1", (new_rev, now))
            data = {"shard_id": shard_id, "tariff_version": active_ver, "new_lock_rev": new_rev, "step_index": new_params.step_index, "zone_digest": reduced.digest}
            self._record_idem_and_audit(
                idempotency_key, "commit_step", "step_committed", active_ver, new_rev, data,
                {"shard_id": shard_id, "step": new_params.step_index, "meter_rows": len(meter_rows or ())}, now,
            )
            return CommitReceipt(idempotency_key, False, **data)

        return self._run_immediate(_tx)

    def _insert_meter_rows_locked(
        self,
        rows: Sequence[Dict[str, Any]],
        round_id: str,
        rev: int,
        now: float,
        status: str = "RECEIVED",
        idem_key: str | None = None,
    ) -> Tuple[int, int]:
        """Insert meter ledger rows with canonical-key dedup; return (inserted, duplicates)."""
        if not rows:
            return 0, 0
        placeholders = ",".join("?" for _ in _METER_COLUMNS)
        sql = (
            f"INSERT OR IGNORE INTO meter_ledger ({','.join(_METER_COLUMNS)}) VALUES ({placeholders})"
        )
        inserted = 0
        duplicates = 0
        for row in rows:
            params = (
                round_id,
                row.get("batch_id", ""),
                row.get("zone_key", "zone-all"),
                row["canonical_key"],
                int(row["tariff_version"]),
                int(row["interval_ts"]),
                row["plant_id"],
                row["floor_code"],
                row["unit_id"],
                int(row["seq_no"]),
                row["tou_period"],
                row.get("cooling_rt"),
                row.get("chiller_kw"),
                float(row.get("ice_melt_ratio", 0.0) or 0.0),
                1 if row.get("is_offline") else 0,
                row.get("mask_reason", ""),
                float(row.get("active_weight", 0.0) or 0.0),
                float(row.get("cooling_rt_active", 0.0) or 0.0),
                float(row.get("chiller_kw_active", 0.0) or 0.0),
                row.get("reading_json", "{}"),
                row.get("status", status),
                row.get("idempotency_key", idem_key),
                int(row.get("received_rev", rev)),
                float(row.get("created_at", now)),
            )
            cur = self._conn.execute(sql, params)
            if cur.rowcount and cur.rowcount > 0:
                inserted += 1
            else:
                duplicates += 1
        return inserted, duplicates

    def _refresh_round_counters_locked(self, round_id: str, now: float) -> None:
        """Recompute round aggregate counters from the durable meter ledger."""
        row = self._conn.execute(
            """
            SELECT COUNT(*) AS meter_count,
                   COALESCE(SUM(CASE WHEN active_weight > 0 THEN 1 ELSE 0 END), 0) AS active_count,
                   COALESCE(SUM(CASE WHEN mask_reason = 'offline_floor' THEN 1 ELSE 0 END), 0) AS offline_count,
                   COALESCE(SUM(cooling_rt_active), 0.0) AS received_rt
            FROM meter_ledger WHERE round_id = ?
            """,
            (round_id,),
        ).fetchone()
        self._conn.execute(
            "UPDATE calibration_rounds SET meter_count = ?, active_count = ?, offline_count = ?, received_rt = ?, updated_at = ? WHERE round_id = ?",
            (int(row["meter_count"]), int(row["active_count"]), int(row["offline_count"]), float(row["received_rt"]), now, round_id),
        )

    def retract_committed_shard(
        self, shard_id: str, tariff_version: int, expected_lock_rev: int, idempotency_key: str
    ) -> RetractionReceipt:
        """Mark a committed shard as RETRACTED under optimistic locking."""

        def _tx() -> RetractionReceipt:
            cached = self._check_idempotency(idempotency_key, "retract_shard")
            if cached is not None:
                return RetractionReceipt(idempotency_key, True, **cached)
            _, cur_rev = self._require_lock_rev(expected_lock_rev)
            cur = self._conn.execute(
                "UPDATE shard_ledger SET status = 'RETRACTED' WHERE tariff_version = ? AND shard_id = ? AND status = 'COMMITTED'",
                (tariff_version, shard_id),
            )
            existed, new_rev, now = cur.rowcount > 0, cur_rev + 1, time.time()
            self._conn.execute(
                "UPDATE meter_ledger SET status = 'RETRACTED' WHERE round_id = ? AND status IN ('RECEIVED', 'CALIBRATED')",
                (shard_id,),
            )
            self._conn.execute(
                "UPDATE calibration_rounds SET status = 'RETRACTED', updated_at = ? WHERE round_id = ? AND status IN ('OPEN', 'FINALIZED')",
                (now, shard_id),
            )
            self._conn.execute("UPDATE bms_control_state SET lock_rev = ?, updated_at = ? WHERE id = 1", (new_rev, now))
            data = {"shard_id": shard_id, "tariff_version": tariff_version, "existed": existed, "new_lock_rev": new_rev}
            self._record_idem_and_audit(
                idempotency_key, "retract_shard", "shard_retracted", tariff_version, new_rev, data,
                {"shard_id": shard_id, "existed": existed}, now,
            )
            return RetractionReceipt(idempotency_key, False, **data)

        return self._run_immediate(_tx)

    def rollback_tariff_version(
        self, target_version: int, expected_lock_rev: int, idempotency_key: str
    ) -> RollbackReceipt:
        """Atomically roll back active tariff version and mark superseded artifacts ROLLED_BACK."""

        def _tx() -> RollbackReceipt:
            cached = self._check_idempotency(idempotency_key, "rollback_tariff")
            if cached is not None:
                return RollbackReceipt(
                    idempotency_key=idempotency_key, deduplicated=True,
                    from_version=int(cached["from_version"]), to_version=int(cached["to_version"]),
                    new_lock_rev=int(cached["new_lock_rev"]),
                    restored_schedule=TariffSchedule(**json.loads(cached["restored_schedule_json"])),
                    restored_params=LoadModelParams(**json.loads(cached["restored_params_json"])),
                    rolled_back_shards=int(cached["rolled_back_shards"]),
                    rolled_back_checkpoints=int(cached["rolled_back_checkpoints"]),
                )
            from_ver, cur_rev = self._require_lock_rev(expected_lock_rev)
            now = time.time()
            t_row = self._conn.execute("SELECT schedule_json FROM tariff_versions WHERE version = ?", (target_version,)).fetchone()
            if t_row is None or target_version > from_ver:
                raise VersionConflictError(f"invalid rollback target_version={target_version} from={from_ver}")
            restored_sched = TariffSchedule(**json.loads(str(t_row["schedule_json"])))
            s_cur = self._conn.execute(
                "UPDATE shard_ledger SET status = 'ROLLED_BACK' WHERE tariff_version > ? AND status != 'ROLLED_BACK'", (target_version,)
            )
            c_cur = self._conn.execute(
                "UPDATE calibration_checkpoints SET status = 'ROLLED_BACK' WHERE tariff_version > ? AND status = 'ACTIVE'", (target_version,)
            )
            m_cur = self._conn.execute(
                "UPDATE meter_ledger SET status = 'ROLLED_BACK' WHERE tariff_version > ? AND status IN ('RECEIVED', 'CALIBRATED')",
                (target_version,),
            )
            r_cur = self._conn.execute(
                "UPDATE calibration_rounds SET status = 'ROLLED_BACK', updated_at = ? WHERE tariff_version > ? AND status != 'ROLLED_BACK'",
                (now, target_version),
            )
            c_row = self._conn.execute(
                "SELECT params_json FROM calibration_checkpoints WHERE tariff_version = ? AND status = 'ACTIVE' ORDER BY lock_rev DESC, step_index DESC LIMIT 1",
                (target_version,),
            ).fetchone()
            restored_params = LoadModelParams(**json.loads(str(c_row["params_json"]))) if c_row else LoadModelParams(tariff_version=target_version, step_index=0)
            new_rev = cur_rev + 1
            self._conn.execute(
                "UPDATE bms_control_state SET active_tariff_version = ?, lock_rev = ?, updated_at = ? WHERE id = 1",
                (target_version, new_rev, now),
            )
            data = {
                "from_version": from_ver, "to_version": target_version, "new_lock_rev": new_rev,
                "restored_schedule_json": self._dump(restored_sched), "restored_params_json": self._dump(restored_params),
                "rolled_back_shards": s_cur.rowcount, "rolled_back_checkpoints": c_cur.rowcount,
                "rolled_back_meters": m_cur.rowcount, "rolled_back_rounds": r_cur.rowcount,
            }
            self._record_idem_and_audit(
                idempotency_key, "rollback_tariff", "tariff_rolled_back", target_version, new_rev, data,
                {"from_version": from_ver, "rolled_back_shards": s_cur.rowcount, "rolled_back_meters": m_cur.rowcount}, now,
            )
            return RollbackReceipt(
                idempotency_key, False, from_ver, target_version, new_rev,
                restored_sched, restored_params, s_cur.rowcount, c_cur.rowcount,
            )

        return self._run_immediate(_tx)

    def list_audit_trail(self) -> Tuple[WalAuditEntry, ...]:
        """Return persistent WAL audit entries in sequence order."""
        rows = self._read_all(
            "SELECT seq, event_type, tariff_version, lock_rev, detail_json, created_at FROM wal_audit_trail ORDER BY seq ASC"
        )
        return tuple(WalAuditEntry(int(r["seq"]), str(r["event_type"]), int(r["tariff_version"]), int(r["lock_rev"]), str(r["detail_json"]), float(r["created_at"])) for r in rows)

    # ------------------------------------------------------------------
    # Durable per-meter ledger and calibration rounds (restart / recovery)
    # ------------------------------------------------------------------

    def ensure_round_open(
        self,
        round_id: str,
        tariff_version: int,
        zone_key: str,
        cutoff_ts: int,
        shift_id: str = "",
    ) -> RoundRecord:
        """Create an OPEN calibration round if it does not exist yet."""

        def _tx() -> None:
            now = time.time()
            self._conn.execute(
                """
                INSERT INTO calibration_rounds
                    (round_id, tariff_version, zone_key, cutoff_ts, status, batch_count, meter_count,
                     duplicate_dropped, active_count, offline_count, received_rt, feed_digest, round_digest,
                     reduced_json, params_json, step_index, commit_rev, idempotency_key, shift_id,
                     created_at, updated_at, finalized_at)
                VALUES (?, ?, ?, ?, 'OPEN', 0, 0, 0, 0, 0, 0.0, '', '', '{}', '{}', 0, 0, NULL, ?, ?, ?, NULL)
                ON CONFLICT(round_id) DO NOTHING
                """,
                (round_id, tariff_version, zone_key, int(cutoff_ts), shift_id, now, now),
            )

        self._run_immediate(_tx)
        record = self.get_round(round_id)
        assert record is not None
        return record

    def receive_meter_batch(
        self,
        round_id: str,
        batch_id: str,
        rows: Sequence[Dict[str, Any]],
        tariff_version: int,
        zone_key: str = "zone-all",
        cutoff_ts: int = 0,
        idempotency_key: str | None = None,
        shift_id: str = "",
    ) -> MeterReceiptAck:
        """Durably book one arrival batch of confirmed meters into the ledger."""

        def _tx() -> MeterReceiptAck:
            if idempotency_key is not None:
                cached = self._check_idempotency(idempotency_key, "receive_meters")
                if cached is not None:
                    return MeterReceiptAck(
                        round_id=round_id, batch_id=batch_id, status=str(cached.get("status", "RECEIVED")),
                        received=int(cached["received"]), booked=int(cached["booked"]),
                        duplicate_dropped=int(cached["duplicate_dropped"]), active_count=int(cached["active_count"]),
                        round_status=str(cached["round_status"]), idempotency_key=idempotency_key,
                        deduplicated=True, ledger=dict(cached.get("ledger", {})),
                    )
            now = time.time()
            self._conn.execute(
                """
                INSERT INTO calibration_rounds
                    (round_id, tariff_version, zone_key, cutoff_ts, status, batch_count, meter_count,
                     duplicate_dropped, active_count, offline_count, received_rt, feed_digest, round_digest,
                     reduced_json, params_json, step_index, commit_rev, idempotency_key, shift_id,
                     created_at, updated_at, finalized_at)
                VALUES (?, ?, ?, ?, 'OPEN', 0, 0, 0, 0, 0, 0.0, '', '', '{}', '{}', 0, 0, NULL, ?, ?, ?, NULL)
                ON CONFLICT(round_id) DO UPDATE SET updated_at=excluded.updated_at
                """,
                (round_id, int(tariff_version), zone_key, int(cutoff_ts), shift_id, now, now),
            )
            inserted, duplicates = self._insert_meter_rows_locked(
                rows, round_id=round_id, rev=1, now=now, status="RECEIVED",
                idem_key=idempotency_key,
            )
            self._conn.execute(
                "UPDATE calibration_rounds SET batch_count = batch_count + 1, duplicate_dropped = duplicate_dropped + ?, updated_at = ? WHERE round_id = ?",
                (duplicates, now, round_id),
            )
            self._refresh_round_counters_locked(round_id, now)
            round_row = self._conn.execute("SELECT status, active_count FROM calibration_rounds WHERE round_id = ?", (round_id,)).fetchone()
            summary = self.ledger_summary(round_id=round_id)
            ack_payload = {
                "round_id": round_id, "batch_id": batch_id, "status": "RECEIVED",
                "received": len(rows), "booked": inserted, "duplicate_dropped": duplicates,
                "active_count": int(round_row["active_count"]), "round_status": str(round_row["status"]),
                "ledger": asdict(summary),
            }
            if idempotency_key is not None:
                self._record_idem_and_audit(
                    idempotency_key, "receive_meters", "meters_received", int(tariff_version), 1,
                    {k: v for k, v in ack_payload.items() if k != "ledger"},
                    {"round_id": round_id, "batch_id": batch_id, "booked": inserted}, now,
                )
            else:
                self._conn.execute(
                    "INSERT INTO wal_audit_trail(event_type, tariff_version, lock_rev, detail_json, created_at) VALUES (?, ?, 1, ?, ?)",
                    ("meters_received", int(tariff_version), json.dumps({"round_id": round_id, "batch_id": batch_id, "booked": inserted}, sort_keys=True), now),
                )
            return MeterReceiptAck(
                round_id=round_id, batch_id=batch_id, status="RECEIVED", received=len(rows),
                booked=inserted, duplicate_dropped=duplicates, active_count=int(round_row["active_count"]),
                round_status=str(round_row["status"]), idempotency_key=idempotency_key,
                deduplicated=False, ledger=asdict(summary),
            )

        return self._run_immediate(_tx)

    def commit_round_calibration(
        self,
        round_id: str,
        reduced: ReducedZoneLoad,
        new_params: LoadModelParams,
        verdict: DriftVerdict,
        expected_lock_rev: int,
        idempotency_key: str,
        feed_digest: str = "",
        shift_id: str = "",
    ) -> CommitReceipt:
        """Atomically finalize a round: one calibration step, round record, and ledger status."""

        def _tx() -> CommitReceipt:
            cached = self._check_idempotency(idempotency_key, "commit_step")
            if cached is not None:
                return CommitReceipt(idempotency_key, True, **cached)
            active_ver, cur_rev = self._require_lock_rev(expected_lock_rev)
            round_row = self._conn.execute(
                "SELECT * FROM calibration_rounds WHERE round_id = ?", (round_id,)
            ).fetchone()
            if round_row is None:
                raise RoundNotFoundError(f"calibration round not found: {round_id}")
            if reduced.tariff_version != active_ver or new_params.tariff_version != active_ver:
                raise VersionConflictError(f"version conflict: reduced={reduced.tariff_version}, active={active_ver}")
            if not verdict.allowed:
                raise ValueError(f"drift verdict blocked round commit: {verdict.reason}")

            new_rev, now = cur_rev + 1, time.time()
            red_json = json.dumps({"zone": reduced.zone_key, "rt": reduced.total_cooling_rt, "digest": reduced.digest}, sort_keys=True)
            full_red_json = self._dump(reduced)
            self._conn.execute(
                "INSERT INTO shard_ledger VALUES (?, ?, ?, 'COMMITTED', ?, ?, ?) ON CONFLICT(tariff_version, shard_id) DO UPDATE SET status='COMMITTED', reduced_json=excluded.reduced_json, commit_rev=excluded.commit_rev, reduced_full_json=excluded.reduced_full_json",
                (active_ver, round_id, reduced.zone_key, red_json, new_rev, full_red_json),
            )
            self._insert_checkpoint(active_ver, new_params, reduced.digest, new_rev, now)
            self._conn.execute(
                """
                UPDATE calibration_rounds SET status='FINALIZED', active_count=?, offline_count=?,
                    received_rt=?, round_digest=?, reduced_json=?, params_json=?, step_index=?,
                    commit_rev=?, idempotency_key=?, feed_digest=?, shift_id=?, updated_at=?, finalized_at=?
                WHERE round_id=?
                """,
                (
                    reduced.active_count, reduced.offline_count, reduced.total_cooling_rt, reduced.digest,
                    full_red_json, self._dump(new_params), new_params.step_index, new_rev, idempotency_key,
                    feed_digest, shift_id or str(round_row["shift_id"] or ""), now, now, round_id,
                ),
            )
            self._conn.execute(
                "UPDATE meter_ledger SET status='CALIBRATED' WHERE round_id=? AND status='RECEIVED'", (round_id,)
            )
            self._conn.execute("UPDATE bms_control_state SET lock_rev = ?, updated_at = ? WHERE id = 1", (new_rev, now))
            data = {"shard_id": round_id, "tariff_version": active_ver, "new_lock_rev": new_rev,
                    "step_index": new_params.step_index, "zone_digest": reduced.digest}
            self._record_idem_and_audit(
                idempotency_key, "commit_step", "round_committed", active_ver, new_rev, data,
                {"round_id": round_id, "step": new_params.step_index, "active_count": reduced.active_count}, now,
            )
            return CommitReceipt(idempotency_key, False, **data)

        return self._run_immediate(_tx)

    def _ledger_digest_locked(self, rows: Sequence[sqlite3.Row]) -> str:
        hasher = hashlib.sha256()
        for r in rows:
            hasher.update(
                f"{r['canonical_key']}|{r['cooling_rt_active']!r}|{r['chiller_kw_active']!r}|{r['active_weight']!r}|{r['status']}\n".encode("utf-8")
            )
        return hasher.hexdigest()

    def ledger_summary(
        self,
        round_id: str | None = None,
        tariff_version: int | None = None,
        zone_key: str | None = None,
        active_statuses: Sequence[str] | None = None,
    ) -> LedgerSummary:
        """Sum the durable meter ledger with high-precision canonical folding.

        The cold-ton total folds only live ledger rows (default statuses
        ``RECEIVED``/``CALIBRATED``); retracted, rolled-back and future-quarantine
        rows remain visible in the audit counts but contribute zero tonnage.
        """
        live_statuses = tuple(active_statuses or ("RECEIVED", "CALIBRATED"))
        where: List[str] = []
        params: List[Any] = []
        if round_id is not None:
            where.append("round_id = ?")
            params.append(round_id)
        if tariff_version is not None:
            where.append("tariff_version = ?")
            params.append(int(tariff_version))
        if zone_key is not None:
            where.append("zone_key = ?")
            params.append(zone_key)
        clause = (" WHERE " + " AND ".join(where)) if where else ""

        all_rows = self._read_all(
            f"""
            SELECT canonical_key, cooling_rt_active, chiller_kw_active, active_weight, status,
                   mask_reason, round_id
            FROM meter_ledger{clause}
            ORDER BY canonical_key ASC, ledger_seq ASC
            """,
            params,
        )
        live_set = set(live_statuses)
        live_rows = [r for r in all_rows if str(r["status"]) in live_set]

        with localcontext() as ctx:
            ctx.prec = _LEDGER_DEC_PREC
            sum_rt = Decimal(0)
            sum_kw = Decimal(0)
            active_count = offline_count = quarantined_count = 0
            status_counts: Dict[str, int] = {}
            rounds = set()
            for r in all_rows:
                status = str(r["status"])
                status_counts[status] = status_counts.get(status, 0) + 1
                rounds.add(str(r["round_id"]))
                if status == "QUARANTINED_FUTURE":
                    quarantined_count += 1
                if str(r["mask_reason"]) == "offline_floor":
                    offline_count += 1
            for r in live_rows:
                if float(r["active_weight"] or 0.0) > 0.0:
                    active_count += 1
                    sum_rt += Decimal(str(r["cooling_rt_active"]))
                    sum_kw += Decimal(str(r["chiller_kw_active"]))
            total_rt = float(sum_rt)
            total_kw = float(sum_kw)

        dup_sql = "SELECT COALESCE(SUM(duplicate_dropped),0) AS dup FROM calibration_rounds"
        dup_params: List[Any] = []
        if round_id is not None:
            dup_sql += " WHERE round_id = ?"
            dup_params.append(round_id)
        dup_row = self._read_one(dup_sql, dup_params)
        digest = self._ledger_digest_locked(live_rows)
        return LedgerSummary(
            round_id=round_id, tariff_version=tariff_version, zone_key=zone_key,
            meter_count=len(live_rows), total_rows=len(all_rows),
            active_count=active_count, offline_count=offline_count,
            quarantined_count=quarantined_count, duplicate_dropped=int(dup_row["dup"]) if dup_row else 0,
            round_count=len(rounds), total_cooling_rt=total_rt, total_chiller_kw=total_kw,
            ledger_digest=digest, status_counts=status_counts,
        )

    def list_meter_ledger(
        self, round_id: str | None = None, limit: int | None = None
    ) -> Tuple[MeterLedgerEntry, ...]:
        """Return durable meter ledger entries in canonical sequence order."""
        sql = """
            SELECT ledger_seq, round_id, batch_id, zone_key, canonical_key, tariff_version, interval_ts,
                   plant_id, floor_code, unit_id, seq_no, tou_period, cooling_rt, chiller_kw,
                   ice_melt_ratio, is_offline, mask_reason, active_weight, cooling_rt_active,
                   chiller_kw_active, status, idempotency_key, received_rev, created_at
            FROM meter_ledger
        """
        params: List[Any] = []
        if round_id is not None:
            sql += " WHERE round_id = ?"
            params.append(round_id)
        sql += " ORDER BY ledger_seq ASC"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        rows = self._read_all(sql, params)
        return tuple(
            MeterLedgerEntry(
                ledger_seq=int(r["ledger_seq"]), round_id=str(r["round_id"]), batch_id=str(r["batch_id"]),
                canonical_key=str(r["canonical_key"]), tariff_version=int(r["tariff_version"]),
                interval_ts=int(r["interval_ts"]), plant_id=str(r["plant_id"]), floor_code=str(r["floor_code"]),
                unit_id=str(r["unit_id"]), seq_no=int(r["seq_no"]), tou_period=str(r["tou_period"]),
                cooling_rt=None if r["cooling_rt"] is None else float(r["cooling_rt"]),
                chiller_kw=None if r["chiller_kw"] is None else float(r["chiller_kw"]),
                ice_melt_ratio=float(r["ice_melt_ratio"]), is_offline=bool(r["is_offline"]),
                mask_reason=str(r["mask_reason"]), active_weight=float(r["active_weight"]),
                cooling_rt_active=float(r["cooling_rt_active"]), chiller_kw_active=float(r["chiller_kw_active"]),
                zone_key=str(r["zone_key"]), status=str(r["status"]),
                idempotency_key=None if r["idempotency_key"] is None else str(r["idempotency_key"]),
                received_rev=int(r["received_rev"]), created_at=float(r["created_at"]),
            )
            for r in rows
        )

    def get_round(self, round_id: str) -> RoundRecord | None:
        """Load one calibration round with parsed reduced state and params."""
        r = self._read_one("SELECT * FROM calibration_rounds WHERE round_id = ?", (round_id,))
        if r is None:
            return None
        reduced = None
        if str(r["reduced_json"] or "") not in ("", "{}"):
            try:
                reduced = ReducedZoneLoad(**json.loads(str(r["reduced_json"])))
            except (TypeError, ValueError):
                reduced = None
        params = None
        if str(r["params_json"] or "") not in ("", "{}"):
            try:
                params = LoadModelParams(**json.loads(str(r["params_json"])))
            except (TypeError, ValueError):
                params = None
        return RoundRecord(
            round_id=str(r["round_id"]), tariff_version=int(r["tariff_version"]), zone_key=str(r["zone_key"]),
            cutoff_ts=int(r["cutoff_ts"]), status=str(r["status"]), batch_count=int(r["batch_count"]),
            meter_count=int(r["meter_count"]), duplicate_dropped=int(r["duplicate_dropped"]),
            active_count=int(r["active_count"]), offline_count=int(r["offline_count"]),
            received_rt=float(r["received_rt"]), feed_digest=str(r["feed_digest"]),
            round_digest=str(r["round_digest"]), reduced=reduced, params=params,
            step_index=int(r["step_index"]), commit_rev=int(r["commit_rev"]),
            idempotency_key=None if r["idempotency_key"] is None else str(r["idempotency_key"]),
            shift_id=str(r["shift_id"]), created_at=float(r["created_at"]),
            updated_at=float(r["updated_at"]),
            finalized_at=None if r["finalized_at"] is None else float(r["finalized_at"]),
        )

    def list_rounds(
        self, status: str | Sequence[str] | None = None, tariff_version: int | None = None
    ) -> Tuple[RoundRecord, ...]:
        """List calibration rounds newest/most-recent first."""
        sql = "SELECT round_id FROM calibration_rounds"
        where: List[str] = []
        params: List[Any] = []
        if status is not None:
            statuses = (status,) if isinstance(status, str) else tuple(status)
            where.append(f"status IN ({','.join('?' for _ in statuses)})")
            params.extend(statuses)
        if tariff_version is not None:
            where.append("tariff_version = ?")
            params.append(int(tariff_version))
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY created_at ASC, rowid ASC"
        ids = [str(r["round_id"]) for r in self._read_all(sql, params)]
        return tuple(rec for rid in ids if (rec := self.get_round(rid)) is not None)

    def open_round_ids(self) -> Tuple[str, ...]:
        """Return round ids still in OPEN state (interrupted before finalization)."""
        rows = self._read_all("SELECT round_id FROM calibration_rounds WHERE status = 'OPEN' ORDER BY created_at ASC")
        return tuple(str(r["round_id"]) for r in rows)

    def list_ledger_groups(self) -> Tuple[sqlite3.Row, ...]:
        """Return one row per distinct meter-ledger round/shard group."""
        return tuple(self._read_all(
            """
            SELECT round_id, tariff_version, zone_key,
                   COUNT(*) AS row_count,
                   SUM(CASE WHEN status IN ('RECEIVED', 'CALIBRATED') THEN 1 ELSE 0 END) AS live_rows
            FROM meter_ledger GROUP BY round_id ORDER BY MIN(ledger_seq) ASC
            """
        ))

    def list_committed_shards(self, tariff_version: int | None = None) -> Tuple[sqlite3.Row, ...]:
        """Return committed shard ledger rows (including full reduced JSON when available)."""
        if tariff_version is None:
            return tuple(self._read_all(
                "SELECT shard_id, tariff_version, zone_key, status, commit_rev, reduced_json, reduced_full_json "
                "FROM shard_ledger WHERE status = 'COMMITTED' ORDER BY commit_rev ASC"
            ))
        return tuple(self._read_all(
            "SELECT shard_id, tariff_version, zone_key, status, commit_rev, reduced_json, reduced_full_json "
            "FROM shard_ledger WHERE status = 'COMMITTED' AND tariff_version = ? ORDER BY commit_rev ASC",
            (int(tariff_version),),
        ))

    def latest_params_for_rev(self, lock_rev: int, tariff_version: int) -> LoadModelParams | None:
        """Load the model checkpoint written at/around a shard commit revision."""
        row = self._read_one(
            "SELECT params_json FROM calibration_checkpoints WHERE tariff_version = ? AND lock_rev <= ? "
            "AND status = 'ACTIVE' ORDER BY lock_rev DESC, step_index DESC LIMIT 1",
            (int(tariff_version), int(lock_rev)),
        )
        if row is None:
            return None
        try:
            return LoadModelParams(**json.loads(str(row["params_json"])))
        except (TypeError, ValueError):
            return None

    def meter_rows_for_round(self, round_id: str) -> Tuple[Dict[str, Any], ...]:
        """Return raw ledger row dicts (including original reading JSON) for replay."""
        rows = self._read_all(
            "SELECT * FROM meter_ledger WHERE round_id = ? AND status NOT IN ('RETRACTED', 'ROLLED_BACK') ORDER BY canonical_key ASC",
            (round_id,),
        )
        return tuple(dict(r) for r in rows)

    def save_handover_record(
        self,
        decision_id: str,
        shift_id: str,
        tariff_version: int,
        selected_candidate_id: str | None,
        has_usable_params: bool,
        report: Dict[str, Any],
        idempotency_key: str | None = None,
    ) -> HandoverRecord:
        """Persist a handover adjudication report."""
        now = time.time()

        def _tx() -> None:
            self._conn.execute(
                """
                INSERT INTO handover_records
                    (decision_id, shift_id, tariff_version, selected_candidate_id, has_usable_params,
                     report_json, idempotency_key, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(decision_id) DO UPDATE SET report_json=excluded.report_json
                """,
                (decision_id, shift_id, int(tariff_version), selected_candidate_id, 1 if has_usable_params else 0,
                 json.dumps(report, sort_keys=True, ensure_ascii=False), idempotency_key, now),
            )
            self._conn.execute(
                "INSERT INTO wal_audit_trail(event_type, tariff_version, lock_rev, detail_json, created_at) VALUES (?, ?, 0, ?, ?)",
                ("handover_adjudicated", int(tariff_version),
                 json.dumps({"decision_id": decision_id, "selected": selected_candidate_id,
                             "usable": has_usable_params}, sort_keys=True), now),
            )

        self._run_immediate(_tx)
        return HandoverRecord(decision_id, shift_id, int(tariff_version), selected_candidate_id,
                              has_usable_params, report, idempotency_key, now)

    def latest_handover_record(self, shift_id: str | None = None) -> HandoverRecord | None:
        """Load the most recent handover adjudication."""
        if shift_id is not None:
            r = self._read_one(
                "SELECT * FROM handover_records WHERE shift_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (shift_id,),
            )
        else:
            r = self._read_one("SELECT * FROM handover_records ORDER BY created_at DESC, rowid DESC LIMIT 1")
        if r is None:
            return None
        return HandoverRecord(
            decision_id=str(r["decision_id"]), shift_id=str(r["shift_id"]),
            tariff_version=int(r["tariff_version"]),
            selected_candidate_id=None if r["selected_candidate_id"] is None else str(r["selected_candidate_id"]),
            has_usable_params=bool(r["has_usable_params"]),
            report=dict(json.loads(str(r["report_json"]))),
            idempotency_key=None if r["idempotency_key"] is None else str(r["idempotency_key"]),
            created_at=float(r["created_at"]),
        )
