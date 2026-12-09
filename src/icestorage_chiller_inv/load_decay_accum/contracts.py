"""Contracts for chiller load calibration gradients, scaled clipping, and decay."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple


class TariffMismatchError(ValueError):
    """Raised when a gradient shard tariff version differs from active model params."""


@dataclass(frozen=True)
class DecayPolicy:
    """Optimization hyperparameters for chiller COP and ice-melt calibration."""

    learning_rate: float = 0.025
    decay_rate: float = 0.004
    weight_decay: float = 0.001
    max_grad_norm: float = 12.0
    grad_eps: float = 1e-15

    def __post_init__(self) -> None:
        if self.learning_rate <= 0.0 or not math.isfinite(self.learning_rate):
            raise ValueError("learning_rate must be positive and finite")
        if self.decay_rate < 0.0 or not math.isfinite(self.decay_rate):
            raise ValueError("decay_rate must be non-negative and finite")
        if self.weight_decay < 0.0 or not math.isfinite(self.weight_decay):
            raise ValueError("weight_decay must be non-negative and finite")
        if self.max_grad_norm <= 0.0 or not math.isfinite(self.max_grad_norm):
            raise ValueError("max_grad_norm must be positive and finite")


@dataclass(frozen=True)
class LoadModelParams:
    """Calibrated commercial complex cooling-load parameter vector."""

    tariff_version: int
    step_index: int
    cop_weight: float = 0.85
    ice_melt_bias: float = 0.15
    pump_head_gain: float = 0.12
    last_grad_norm: float = 0.0

    def __post_init__(self) -> None:
        if self.tariff_version < 1:
            raise ValueError("tariff_version must be >= 1")
        if self.step_index < 0:
            raise ValueError("step_index must be >= 0")
        for name, val in (
            ("cop_weight", self.cop_weight),
            ("ice_melt_bias", self.ice_melt_bias),
            ("pump_head_gain", self.pump_head_gain),
            ("last_grad_norm", self.last_grad_norm),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite")


@dataclass(frozen=True)
class GradientShard:
    """Exact accumulated gradient sum for one micro-batch or plant shard."""

    shard_id: str
    tariff_version: int
    min_key: Tuple[int, int, str, str, str, int]
    max_key: Tuple[int, int, str, str, str, int]
    active_count: int
    grad_cop_sum_str: str
    grad_melt_sum_str: str
    grad_pump_sum_str: str
    loss_sum_str: str


@dataclass(frozen=True)
class AccumStepResult:
    """Deterministic parameter update outcome from folded gradient shards."""

    previous_params: LoadModelParams
    updated_params: LoadModelParams
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    active_samples: int
    mean_loss: float
    shard_count: int
