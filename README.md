> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# icestorage_chiller_inv

Commercial complex ice-storage thermal tank melting and dual-duty chiller multi-floor group-control load calibration system, built exclusively with the Python 3.11 standard library.

## Quick Start (Local Pure Python 3.11)

Zero third-party dependencies — run directly with Python 3.11 standard library:

```bash
# 1. Run full sub-second unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. Probe CLI pipelines and benchmarks directly
PYTHONPATH=src python3 -m icestorage_chiller_inv.cli demo
PYTHONPATH=src python3 -m icestorage_chiller_inv.cli bench --items 400
PYTHONPATH=src python3 -m icestorage_chiller_inv.cli fault-replay
PYTHONPATH=src python3 -m icestorage_chiller_inv.cli round-replay
PYTHONPATH=src python3 -m icestorage_chiller_inv.cli handover

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m icestorage_chiller_inv.cli serve --host 0.0.0.0 --port 8000
```

## Overview

In large commercial complexes equipped with central ice-storage tanks and dual-duty chillers, cooling meters across multiple towers and floors arrive over BMS telemetry buses out of order, split across micro-batches, and occasionally contain offline-floor padding, sensor spikes, or superseded time-of-use tariff versions.

This system guarantees:
- **Order and split invariance**: Single-item streaming, micro-batching, full-batch evaluation, arbitrary arrival permutations, and multi-plant shard reductions yield identical cooling-load aggregates, scaled variance, gradient updates, and verification digests.
- **Round-coalesced calibration (同轮一致)**: Meter batches sharing a `round_id` are durably booked into a per-meter ledger as they arrive; finalization merges the canonical union and applies exactly one parameter step, so shuffled split batches produce the same group-control weights (`cop_weight`, `ice_melt_bias`, `pump_head_gain`) and cold-ton ledger as one whole-batch calibration.
- **Restart-safe ledger and interruption recovery**: Every confirmed meter is persisted in SQLite `meter_ledger`; reopening a file-backed coordinator rebuilds the reducer registry and checkpoint params. OPEN rounds survive crashes and can be resumed; retracted/rolled-back groups leave the active ledger totals.
- **Concurrent retry exactly-once**: Process-wide serialization plus `BEGIN IMMEDIATE` idempotency makes concurrent retries of an already-booked calibration return the original receipt (`deduplicated=true`, same lock revision).
- **System-adjudicated shift handover**: `shift_handover.HandoverAdjudicator` rules which partial shared-chiller floor results are adoptable against coverage thresholds and tariff/verdict gates, and selects usable group-control parameters deterministically.
- **Performance budget**: 400 meters through the full round/WAL path stay within 150 ms wall time and 4 MiB `tracemalloc` peak (measured ~110 ms / ~1.5 MiB in the reference environment).
- **Large-offset and extreme-scale stability**: Shifted reference pivoting and exponent-scaled accumulation preserve sub-tonnage variance around high base offsets and prevent overflow/underflow across extreme magnitudes.
- **Strict offline-floor masking and horizon isolation**: Maintenance/offline floor slots contribute exact zero weight, missing sentinels are quarantined without skewing statistics, and intervals beyond the active calibration cutoff are excluded.
- **Cross-module tariff version propagation and WAL rollback**: SQLite WAL persistence with `BEGIN IMMEDIATE` optimistic locking, idempotency deduplication, late-shard retraction, and tariff-version rollback propagates clean state isolation across reduction, gradient accumulation, and drift guard subsystems.

## Architecture

- `src/icestorage_chiller_inv/chiller_meter_feed/` — Meter intake, canonical ordering, offline padding flags, sentinel filtering, and future-interval guard.
- `src/icestorage_chiller_inv/offpeak_slot_mask/` — Cooling-tonnage normalization, maintenance-slot zeroing, shifted-pivot variance, and degenerate-bucket protection.
- `src/icestorage_chiller_inv/ice_ton_reducer/` — Deterministic canonical key folding, split-precision accumulation, and signed shard retraction.
- `src/icestorage_chiller_inv/load_decay_accum/` — Chiller load model gradient accumulation, exponent-scaled norm clipping, and tariff-coupled decay updates.
- `src/icestorage_chiller_inv/tariff_drift_guard/` — Peak/flat/valley anomaly gating, overflow-safe thermal spike damping, and stale tariff-version fence.
- `src/icestorage_chiller_inv/bms_snapshot_wal/` — SQLite WAL snapshot store, `BEGIN IMMEDIATE` optimistic locking, idempotency ledger, per-meter `meter_ledger` + `calibration_rounds` persistence, handover records, and version rollback.
- `src/icestorage_chiller_inv/chill_order_probe/` — Permutation, batch-split, extreme-scale parity verifier, and `O(N)` memory/latency probe with the 400/150ms/4MiB budget verdict.
- `src/icestorage_chiller_inv/coordinator.py` — End-to-end calibration orchestration, round receive/finalize, ledger queries, restart recovery, handover wiring, and cross-module rollback propagation.
- `src/icestorage_chiller_inv/shift_handover/` (`handover/` alias package) — Shared-chiller floor coverage and policy-driven adopt/no-adopt adjudication for shift handover.
- `src/icestorage_chiller_inv/http_api.py` — `ThreadingHTTPServer` diagnostic and calibration HTTP JSON service (ledger, rounds, recover, handover, budget routes).
- `src/icestorage_chiller_inv/cli.py` — Command-line runner (`demo`/`run`, `bench`, `fault-replay`/`fuzz`, `handover`, `round-replay`, `ledger`, `recover`, `serve`).

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18369` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18369/healthz
docker compose down --remove-orphans -v
```
