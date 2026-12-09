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

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m icestorage_chiller_inv.cli serve --host 0.0.0.0 --port 8000
```

## Overview

In large commercial complexes equipped with central ice-storage tanks and dual-duty chillers, cooling meters across multiple towers and floors arrive over BMS telemetry buses out of order, split across micro-batches, and occasionally contain offline-floor padding, sensor spikes, or superseded time-of-use tariff versions.

This system guarantees:
- **Order and split invariance**: Single-item streaming, micro-batching, full-batch evaluation, arbitrary arrival permutations, and multi-plant shard reductions yield identical cooling-load aggregates, scaled variance, gradient updates, and verification digests.
- **Large-offset and extreme-scale stability**: Shifted reference pivoting and exponent-scaled accumulation preserve sub-tonnage variance around high base offsets and prevent overflow/underflow across extreme magnitudes.
- **Strict offline-floor masking and horizon isolation**: Maintenance/offline floor slots contribute exact zero weight, missing sentinels are quarantined without skewing statistics, and intervals beyond the active calibration cutoff are excluded.
- **Cross-module tariff version propagation and WAL rollback**: SQLite WAL persistence with `BEGIN IMMEDIATE` optimistic locking, idempotency deduplication, late-shard retraction, and tariff-version rollback propagates clean state isolation across reduction, gradient accumulation, and drift guard subsystems.

## Architecture

- `src/icestorage_chiller_inv/chiller_meter_feed/` — Meter intake, canonical ordering, offline padding flags, sentinel filtering, and future-interval guard.
- `src/icestorage_chiller_inv/offpeak_slot_mask/` — Cooling-tonnage normalization, maintenance-slot zeroing, shifted-pivot variance, and degenerate-bucket protection.
- `src/icestorage_chiller_inv/ice_ton_reducer/` — Deterministic canonical key folding, split-precision accumulation, and signed shard retraction.
- `src/icestorage_chiller_inv/load_decay_accum/` — Chiller load model gradient accumulation, exponent-scaled norm clipping, and tariff-coupled decay updates.
- `src/icestorage_chiller_inv/tariff_drift_guard/` — Peak/flat/valley anomaly gating, overflow-safe thermal spike damping, and stale tariff-version fence.
- `src/icestorage_chiller_inv/bms_snapshot_wal/` — SQLite WAL snapshot store, `BEGIN IMMEDIATE` optimistic locking, idempotency ledger, and version rollback.
- `src/icestorage_chiller_inv/chill_order_probe/` — Permutation, batch-split, extreme-scale parity verifier, and `O(N)` memory/latency probe.
- `src/icestorage_chiller_inv/coordinator.py` — End-to-end calibration orchestration and cross-module rollback propagation.
- `src/icestorage_chiller_inv/http_api.py` — `ThreadingHTTPServer` diagnostic and calibration HTTP JSON service.
- `src/icestorage_chiller_inv/cli.py` — Command-line runner (`demo`, `bench`, `fault-replay`, `serve`).

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18369` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18369/healthz
docker compose down --remove-orphans -v
```
