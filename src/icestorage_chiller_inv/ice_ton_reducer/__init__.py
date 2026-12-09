"""Cross-plant deterministic thermal-load reduction and order-invariant folding."""

from __future__ import annotations

from .contracts import (
    ExactMomentPair,
    PlantShardContribution,
    ReducedZoneLoad,
    RetractionResult,
)
from .service import IceTonReducerService

__all__ = [
    "ExactMomentPair",
    "IceTonReducerService",
    "PlantShardContribution",
    "ReducedZoneLoad",
    "RetractionResult",
]
