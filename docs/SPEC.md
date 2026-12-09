# Functional & Data Specification: icestorage_chiller_inv

## 1. Core Data Contracts

### 1.1 `MeterReading` (`chiller_meter_feed`)
| Field | Type | Description |
| :--- | :--- | :--- |
| `plant_id` | `str` | Central chiller plant identifier |
| `floor_code` | `str` | Commercial tower floor code (e.g. `F01`, `B2`) |
| `unit_id` | `str` | Chiller or ice-tank heat exchanger unit ID |
| `interval_ts` | `int` | 15-minute slot epoch seconds |
| `seq_no` | `int` | Monotonic meter sequence number |
| `tariff_version` | `int` | Active peak/valley tariff rule version |
| `tou_period` | `str` | Time-of-use period (`PEAK`, `FLAT`, `VALLEY`) |
| `cooling_rt` | `float \| None` | Measured cooling tonnage (RT) |
| `chiller_kw` | `float \| None` | Electrical power draw (kW) |
| `ice_melt_ratio` | `float` | Fraction of cooling supplied by ice tank `[0.0, 1.0]` |
| `is_offline` | `bool` | Maintenance / shutdown floor flag |

### 1.2 `ReducedZoneLoad` (`ice_ton_reducer`)
| Field | Type | Description |
| :--- | :--- | :--- |
| `zone_key` | `str` | Target plant/zone grouping key |
| `tariff_version` | `int` | Bound tariff version |
| `active_count` | `int` | Count of unmasked, non-quarantined active slots |
| `offline_count` | `int` | Count of masked maintenance/offline slots |
| `total_cooling_rt` | `float` | Exact reduced active cooling tonnage |
| `total_chiller_kw` | `float` | Exact reduced active chiller electrical load |
| `mean_cooling_rt` | `float` | Active slot mean tonnage |
| `variance_rt` | `float` | Shifted-pivot active tonnage variance |
| `digest` | `str` | SHA-256 hex digest of canonical reduced state |

### 1.3 `LoadModelParams` (`load_decay_accum`)
| Field | Type | Description |
| :--- | :--- | :--- |
| `tariff_version` | `int` | Bound tariff schedule version |
| `step_index` | `int` | Cumulative calibration step counter |
| `cop_weight` | `float` | Calibrated chiller COP weight |
| `ice_melt_bias` | `float` | Ice-tank melt dispatch bias |
| `pump_head_gain` | `float` | Secondary chilled-water pump gain |
| `last_grad_norm` | `float` | Clipped gradient norm of last update |

## 2. HTTP JSON API Specification (`http_api.py`)

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/healthz` | Liveness and WAL store readiness check |
| `GET` | `/routes` | Registered HTTP API route inventory |
| `GET` | `/api/v1/state` | Current tariff version, lock revision, and model parameters |
| `GET` | `/api/v1/ledger` | Restart-safe per-meter continuation ledger totals (`round_id`/`tariff_version`/`zone_key` query) |
| `GET` | `/api/v1/ledger/continuation`, `/api/v1/reports/ledger` | Ledger report aliases |
| `POST` | `/api/v1/batches/calibrate` | Validate, mask, reduce, guard, and WAL-commit a meter batch |
| `POST` | `/api/v1/meters/receive` | Durably confirm one split/out-of-order batch into a calibration round ledger |
| `POST` | `/api/v1/rounds/batches`, `/api/v1/rounds/receive` | Round batch receive aliases |
| `POST` | `/api/v1/rounds/calibrate` | One-shot round calibration: book meters and apply exactly one parameter step |
| `POST` | `/api/v1/rounds/finalize` | Fold every confirmed batch of a round into one canonical calibration |
| `POST` | `/api/v1/rounds/complete` | Round finalization alias |
| `GET` | `/api/v1/rounds` | List rounds (`?status=`) or fetch one (`?round_id=`) |
| `POST` | `/api/v1/recover`, `/api/v1/recovery` | Rebuild ledger-derived reducer/params state after restart/interruption |
| `POST` | `/api/v1/shards/retract` | Retract a previously committed shard idempotently |
| `POST` | `/api/v1/tariff/publish` | Publish a new tariff version under optimistic locking |
| `POST` | `/api/v1/tariff/rollback` | Roll back tariff version with `BEGIN IMMEDIATE` optimistic lock |
| `POST` | `/api/v1/handover` | System adjudication of which partial shared-chiller results are handover-usable |
| `POST` | `/api/v1/handover/adjudicate`, `/api/v1/shift-handover` | Handover adjudication aliases |
| `GET` | `/api/v1/handover`, `/api/v1/handover/current` | Latest persisted handover adjudication |
| `GET` | `/api/v1/probe/parity` | Execute deterministic shuffle/split/scale parity verification |
| `GET` | `/api/v1/probe/budget?items=400` | 400-meter latency/memory budget probe (150 ms / 4 MiB) |

Unknown routes return HTTP `404` with `{"error": "not_found", "path": "<path>"}`.
Optimistic-lock, version, tariff-fence, and gradient-version conflicts return `409`;
unknown rounds return `404` with `{"error": "RoundNotFoundError"}`.

### 2.1 Round ledger invariance and recovery contract

- A **calibration round** (`round_id`) groups arbitrary micro-batches of the same
  calibration window. Every confirmed meter is appended to the durable
  `meter_ledger` table (unique on `(round_id, canonical_key)`) before or within the
  receipt transaction, so a process interruption never loses confirmed meters.
- Batch receipt does **not** advance `lock_rev` or `step_index`; `finalize_round`
  reconstructs the union of the round's meters, re-runs canonical intake, global
  shifted-pivot normalization, reduction, and a **single** gradient fold/apply, and
  commits one checkpoint via the existing idempotent `commit_step` path.
- Therefore any chunk partition and any arrival permutation of the same round
  yields byte-identical `LoadModelParams`, `ReducedZoneLoad.digest`, and ledger
  cold-ton totals as one full-batch `calibrate_batch` of the same readings.
- A new `ChillerCalibrationCoordinator` on an existing file database automatically
  rebuilds the reducer registry from live ledger groups and restores the latest
  checkpoint parameters (`recover()`); `resume_round` finalizes an `OPEN` round.
- Concurrent retries with the same `idempotency_key` (coordinator threads or
  HTTP workers) are serialized by a process lock plus `BEGIN IMMEDIATE`; losers
  receive the stored original receipt (`deduplicated=true`, same `new_lock_rev`).

### 2.2 Shift-handover adjudication contract (`shift_handover`)

`HandoverAdjudicator` evaluates `HandoverCandidate` results against a
`HandoverPolicy` and a shared-chiller floor roster
(`"PLANT|UNIT" -> [floor, ...]`, also accepts nested plant/unit maps). A candidate
is adoptable only when it is committed/finalized, on the active tariff version,
guard-allowed, above `min_active_meters`, and its active-floor coverage of every
touched shared chiller group meets `min_floor_coverage_ratio` /
`min_unit_coverage_ratio`. The best adoptable candidate (coverage, active count,
step, deterministic id tiebreak) supplies `selected_params`; with
`best_effort_fallback` a choice may still be returned while
`has_usable_params=false`. Decisions, reasons, score, and a SHA-256
`adjudication_digest` are persisted in `handover_records`.

## 3. CLI Subcommands (`cli.py`)

- `demo`: Runs an end-to-end multi-floor calibration scenario verifying shuffle/micro-batch parity, offline masking, and WAL commit/rollback, printing JSON summary.
- `bench --items N`: Streams `N` synthetic multi-floor telemetry records through the pipeline while sampling `tracemalloc` peak memory and wall latency; includes the explicit 400-meter `150 ms / 4096 KiB` calibration budget verdict (probe and full coordinator round paths).
- `fault-replay`: Replays optimistic lock conflicts, duplicate idempotency keys, stale tariff version fencing, future-interval leakage, late-shard retraction, and cross-module rollback.
- `handover`: Replays complete vs. incomplete shared-chiller floor reports and prints the system's adopt/no-adopt adjudication.
- `round-replay` (alias `rounds-replay`): Replays the full narrative guarantees — shuffled split-round parity with the full batch, restart ledger retention, interrupted-round recovery, 8-way concurrent same-key retry, handover selection, and the 400-meter budget — with `all_narrative_checks_passed`.
- `ledger --db-path PATH [--round-id ID]`: Prints the durable continuation ledger summary and rounds for a WAL database.
- `recover --db-path PATH`: Rebuilds ledger-derived reducer/params state after restart and reports open rounds.
- `serve --host 0.0.0.0 --port 8000`: Launches `ThreadingHTTPServer` until interrupted.
