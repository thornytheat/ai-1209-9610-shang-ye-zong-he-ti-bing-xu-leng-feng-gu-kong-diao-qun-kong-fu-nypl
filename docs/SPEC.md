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
| `POST` | `/api/v1/batches/calibrate` | Validate, mask, reduce, guard, and WAL-commit a meter batch |
| `POST` | `/api/v1/shards/retract` | Retract a previously committed shard idempotently |
| `POST` | `/api/v1/tariff/rollback` | Roll back tariff version with `BEGIN IMMEDIATE` optimistic lock |
| `GET` | `/api/v1/probe/parity` | Execute deterministic shuffle/split/scale parity verification |

Unknown routes return HTTP `404` with `{"error": "not_found", "path": "<path>"}`.

## 3. CLI Subcommands (`cli.py`)

- `demo`: Runs an end-to-end multi-floor calibration scenario verifying shuffle/micro-batch parity, offline masking, and WAL commit/rollback, printing JSON summary.
- `bench --items N`: Streams `N` synthetic multi-floor telemetry records through the pipeline while sampling `tracemalloc` peak memory and wall latency.
- `fault-replay`: Replays optimistic lock conflicts, duplicate idempotency keys, stale tariff version fencing, future-interval leakage, late-shard retraction, and cross-module rollback.
- `serve --host 0.0.0.0 --port 8000`: Launches `ThreadingHTTPServer` until interrupted.
