# System Design: icestorage_chiller_inv

## 1. Subsystem Topology & Dependency DAG

The codebase enforces a strict directed acyclic graph across seven physically isolated subpackages under `src/icestorage_chiller_inv/`. Cross-module imports only cross public facades (`__init__.py`, `contracts.py`, `service.py`).

```
chiller_meter_feed
       │
       ▼
offpeak_slot_mask
       │
       ▼
ice_ton_reducer ◄──────┐
       │               │
       ▼               │
load_decay_accum       │
       │               │
       ▼               │
tariff_drift_guard     │
       │               │
       ▼               │
bms_snapshot_wal ──────┘ (rollback invalidation coordinated via coordinator.py)
       │
       ▼
chill_order_probe
```

## 2. Numerical Invariance Mechanics

### 2.1 Canonical Key Folding & High-Precision Summation
Floating-point addition is non-associative. To guarantee identical outcomes across single-item streaming, micro-batches, arbitrary arrival shuffles, and multi-plant shard splits:
1. Every valid cooling slot carries a unique canonical key `(tariff_version, interval_ts, plant_id, floor_code, unit_id, seq_no)`.
2. Leaf contributions are converted into fixed-scale decimal values (`Decimal` with 28-digit context) and folded in canonical key order, or accumulated using a two-component compensated accumulator `(sum_hi, sum_lo)` paired with exact key deduplication.
3. Shard merges combine canonicalized summaries rather than raw arrival order, making tree reduction depth and micro-batch boundaries transparent.

### 2.2 Large-Offset Cancellation & Extreme-Scale Normalization
Chiller telemetry often mixes large cumulative thermal offsets (e.g., `1e12 + 0.25` RT) or extreme fault-test scales (`1e-120` to `1e120`):
- **Offset shifting**: `offpeak_slot_mask` subtracts an exact deterministic anchor (first active slot value or high-precision mean) before squaring deviations, preventing catastrophic mantissa loss.
- **Exponent scaling**: Deviations are divided by `scale = max(|x_i - anchor|)` prior to accumulating squared deviations, then rescaled cleanly, avoiding `inf` overflow and `0.0` underflow.
- **Degenerate guard**: When `active_count == 0` or scaled variance falls below `variance_eps`, normalized outputs emit `0.0` with `is_degenerate=True`.

### 2.3 Offline Floor Masking & Future-Window Cutoff
- Floors marked `is_offline=True` or carrying missing sentinels (`None`, `NaN`, `Inf`, `-9999.0`) receive weight `0.0` and are excluded from active counts and deviation moments.
- Telemetry with `interval_ts > cutoff_ts` is rejected into a quarantined list before normalization so future cooling schedules never leak into the current calibration window.

### 2.4 Bounded Thermal Spike Gate & Stale Tariff Fence
- `tariff_drift_guard` evaluates load residuals using a max-shifted logarithmic gate so arbitrarily large spikes saturate smoothly without `OverflowError`.
- Each batch is checked against the active `tariff_version` and `rule_digest`. Superseded versions are blocked before parameter updates.

## 3. SQLite WAL Concurrency & Cross-Module Rollback

- `bms_snapshot_wal` opens SQLite with `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, and `PRAGMA foreign_keys=ON`.
- All state transitions execute inside `BEGIN IMMEDIATE` transactions checking `expected_lock_rev`. Conflicting concurrent writers raise `OptimisticLockError`.
- Every calibration or retraction request includes an `idempotency_key` stored in `idempotency_keys`; duplicate submissions return the stored commit receipt without re-applying gradients or tonnage.
- When `rollback_tariff_version` executes, `bms_snapshot_wal` restores the target tariff rule and checkpoint, marks downstream records as `ROLLED_BACK`, and `coordinator.py` propagates state reset across `tariff_drift_guard`, `load_decay_accum`, and `ice_ton_reducer` so stale accumulated buffers cannot leak into subsequent batches.

## 4. Round Ledger, Restart Recovery, and Handover Adjudication

### 4.1 Two-phase round calibration

The legacy `calibrate_batch` path remains a single committed step per request (its
lock-revision/step semantics are pinned by the original suite). The round path
adds the same invariance at the operational boundary required by split BMS
delivery:

1. `receive_round_batch` runs canonical intake and the tariff fence, projects each
   reading into a `meter_ledger` row (original reading JSON + sanitized active
   values + mask reason), and inserts them in one `BEGIN IMMEDIATE` transaction
   keyed by `(round_id, canonical_key)` with `INSERT OR IGNORE`. The round row
   (`calibration_rounds`, status `OPEN`) accumulates batch/meter counters. No
   control-state revision or model step is consumed.
2. `finalize_round` reloads the round's original readings in canonical-key order,
   reconstructs one `FeedBatch`, and runs the identical
   intake → global normalization → reduction → gradient fold → single
   `fold_and_apply` → drift verdict → `commit_round_calibration` pipeline as a
   whole-batch call. The commit writes the `shard_ledger` row whose `shard_id` is
   the `round_id`, the full `ReducedZoneLoad` JSON (including exact moments), the
   new checkpoint, flips meter rows to `CALIBRATED`, and records the
   `commit_step` idempotency receipt.

Because normalization and gradient moments are computed over the merged canonical
union rather than per arrival chunk, partition boundaries and permutations are
mathematically transparent: the resulting parameter vector and digest are
bit-identical to the one-shot calibration.

### 4.2 Restart and interruption recovery

`BmsSnapshotWalService` owns one connection shared by HTTP worker threads and
guards every transaction/read with a reentrant lock; `busy_timeout` is 5 s.
`ChillerCalibrationCoordinator.__init__` calls `recover()`, which restores the
latest ACTIVE checkpoint params into the accumulator and rebuilds each live
ledger group's `PlantShardContribution` by replaying its non-quarantined readings
through feed+mask+reducer. OPEN rounds remain listed for `resume_round`.
Retraction and tariff rollback propagate statuses to `meter_ledger` and
`calibration_rounds`, and `ledger_summary` folds only `RECEIVED`/`CALIBRATED`
rows with 80-digit Decimal canonical summation, so the continuation ledger always
matches the committed cold-ton total after restart.

### 4.3 Concurrent retry semantics

Same-key concurrent requests are serialized at two levels: the coordinator's
reentrant operation lock and the WAL connection lock around
`BEGIN IMMEDIATE`. The first caller commits; every later caller finds the
`idempotency_ledger` row inside its transaction and returns the stored
`CommitReceipt(deduplicated=True)` without re-applying gradients or incrementing
the revision. Live-server tests with 12 parallel identical HTTP retries observe
12×200, one revision (`2`), and exactly one idempotency row.

### 4.4 Shift-handover adjudication

`shift_handover.HandoverAdjudicator` is a pure policy engine over
`HandoverCandidate` objects. Coverage is computed per shared chiller group
`(plant_id, unit_id)` against a floor roster (flat or nested); active-floor and
accounted-floor ratios distinguish "reported with data" from "explicitly offline
or missing". Hard gates (committed status, active tariff version, guard verdict,
minimum active meters) and coverage thresholds produce per-candidate reasons and
a deterministic score; the winner is chosen by
`(coverage, active_count, step_index, score, candidate_id)`. The report digest
covers the policy and all decisions; reports are persisted in
`handover_records` and exposed via `/api/v1/handover`.
