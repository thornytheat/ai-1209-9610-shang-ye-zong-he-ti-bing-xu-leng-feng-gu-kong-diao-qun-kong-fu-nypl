"""Order-invariant gradient accumulation, exponent-scaled clipping, and decay updates."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Dict, Iterable, List, Sequence, Tuple

from icestorage_chiller_inv.offpeak_slot_mask.contracts import (
    MaskedScalingBatch,
    ScaledFloorSlot,
)

from .contracts import (
    AccumStepResult,
    DecayPolicy,
    GradientShard,
    LoadModelParams,
    TariffMismatchError,
)

_ACCUM_PREC = 64
_ZERO_KEY: Tuple[int, int, str, str, str, int] = (0, 0, "", "", "", 0)
_TOU_OFFSET = {"PEAK": 1.0, "FLAT": 0.0, "VALLEY": -1.0}


class LoadDecayAccumService:
    """Accumulates cooling-load gradients deterministically and applies clipped decay steps."""

    def __init__(self) -> None:
        self._pending_shards: Dict[int, List[GradientShard]] = {}
        self._active_params: LoadModelParams | None = None

    def set_active_params(self, params: LoadModelParams) -> None:
        """Bind active parameter vector for incremental accumulation."""
        self._active_params = params

    def get_active_params(self) -> LoadModelParams | None:
        """Return currently bound parameter vector if initialized."""
        return self._active_params

    def compute_gradient_shard(
        self,
        slots: Sequence[ScaledFloorSlot],
        params: LoadModelParams,
        shard_id: str = "grad-0",
    ) -> GradientShard:
        """Compute exact unclipped gradient sums over active slots in canonical order."""
        ordered = sorted(slots, key=lambda s: s.canonical_key())
        if not ordered:
            return GradientShard(
                shard_id=shard_id,
                tariff_version=params.tariff_version,
                min_key=_ZERO_KEY,
                max_key=_ZERO_KEY,
                active_count=0,
                grad_cop_sum_str="0",
                grad_melt_sum_str="0",
                grad_pump_sum_str="0",
                loss_sum_str="0",
            )

        for slot in ordered:
            if not slot.is_masked and slot.tariff_version != params.tariff_version:
                raise TariffMismatchError(
                    f"slot tariff_version={slot.tariff_version} != model tariff_version={params.tariff_version}"
                )

        with localcontext() as ctx:
            ctx.prec = _ACCUM_PREC
            cop_d = Decimal(str(params.cop_weight))
            melt_d = Decimal(str(params.ice_melt_bias))
            pump_d = Decimal(str(params.pump_head_gain))

            g_cop = Decimal(0)
            g_melt = Decimal(0)
            g_pump = Decimal(0)
            loss_sum = Decimal(0)
            active_count = 0

            for slot in ordered:
                if slot.is_masked or slot.active_weight <= 0.0:
                    continue
                active_count += 1
                x_rt = Decimal(str(slot.normalized_rt))
                y_kw = Decimal(str(slot.normalized_kw))
                tou_bias = Decimal(str(_TOU_OFFSET.get(slot.tou_period, 0.0)))
                w_d = Decimal(str(slot.active_weight))

                pred = cop_d * x_rt + melt_d * tou_bias + pump_d * (x_rt * Decimal("0.25"))
                err = pred - y_kw
                g_cop += w_d * err * x_rt
                g_melt += w_d * err * tou_bias
                g_pump += w_d * err * (x_rt * Decimal("0.25"))
                loss_sum += Decimal("0.5") * w_d * err * err

        keys = [s.canonical_key() for s in ordered]
        return GradientShard(
            shard_id=shard_id,
            tariff_version=params.tariff_version,
            min_key=keys[0],
            max_key=keys[-1],
            active_count=active_count,
            grad_cop_sum_str=str(g_cop),
            grad_melt_sum_str=str(g_melt),
            grad_pump_sum_str=str(g_pump),
            loss_sum_str=str(loss_sum),
        )

    def compute_batch_gradient(
        self,
        batch: MaskedScalingBatch,
        params: LoadModelParams,
        shard_id: str | None = None,
    ) -> GradientShard:
        """Compute gradient shard from a MaskedScalingBatch."""
        return self.compute_gradient_shard(
            batch.slots,
            params=params,
            shard_id=shard_id or batch.batch_id,
        )

    def scaled_norm_and_clip(
        self,
        vec: Tuple[float, float, float],
        max_norm: float,
    ) -> Tuple[Tuple[float, float, float], float, float, bool]:
        """Compute L2 norm using max-abs scaling to avoid overflow/underflow, then clip."""
        abs_vals = [abs(v) for v in vec]
        max_abs = max(abs_vals)
        if max_abs == 0.0:
            return (0.0, 0.0, 0.0), 0.0, 0.0, False

        if not math.isfinite(max_abs):
            unit = tuple(math.copysign(1.0 / math.sqrt(3.0), v) if v != 0.0 else 0.0 for v in vec)
            clipped = tuple(u * max_norm for u in unit)
            return (clipped[0], clipped[1], clipped[2]), float("inf"), max_norm, True

        scaled = [v / max_abs for v in vec]
        scaled_norm = math.sqrt(sum(s * s for s in scaled))
        if max_abs <= 1e150:
            raw_norm = max_abs * scaled_norm
        else:
            raw_norm = float("inf")

        if raw_norm <= max_norm:
            return vec, raw_norm, raw_norm, False

        unit_vec = (scaled[0] / scaled_norm, scaled[1] / scaled_norm, scaled[2] / scaled_norm)
        clipped_exact = (
            unit_vec[0] * max_norm,
            unit_vec[1] * max_norm,
            unit_vec[2] * max_norm,
        )
        return clipped_exact, raw_norm, max_norm, True

    def fold_and_apply(
        self,
        shards: Iterable[GradientShard],
        params: LoadModelParams,
        policy: DecayPolicy | None = None,
    ) -> AccumStepResult:
        """Deterministically fold gradient shards and apply a decayed, clipped step."""
        cfg = policy or DecayPolicy()
        shard_list = sorted(shards, key=lambda s: (s.min_key, s.max_key, s.shard_id))
        for shard in shard_list:
            if shard.tariff_version != params.tariff_version:
                raise TariffMismatchError(
                    f"gradient shard {shard.shard_id} tariff_version={shard.tariff_version} "
                    f"!= model tariff_version={params.tariff_version}"
                )

        with localcontext() as ctx:
            ctx.prec = _ACCUM_PREC
            total_active = 0
            sum_cop = Decimal(0)
            sum_melt = Decimal(0)
            sum_pump = Decimal(0)
            sum_loss = Decimal(0)
            for shard in shard_list:
                total_active += shard.active_count
                sum_cop += Decimal(shard.grad_cop_sum_str)
                sum_melt += Decimal(shard.grad_melt_sum_str)
                sum_pump += Decimal(shard.grad_pump_sum_str)
                sum_loss += Decimal(shard.loss_sum_str)

            if total_active == 0:
                eff_lr = cfg.learning_rate * math.exp(-cfg.decay_rate * params.step_index)
                unchanged = LoadModelParams(
                    tariff_version=params.tariff_version,
                    step_index=params.step_index,
                    cop_weight=params.cop_weight,
                    ice_melt_bias=params.ice_melt_bias,
                    pump_head_gain=params.pump_head_gain,
                    last_grad_norm=0.0,
                )
                self._active_params = unchanged
                return AccumStepResult(
                    previous_params=params,
                    updated_params=unchanged,
                    effective_lr=eff_lr,
                    raw_grad_norm=0.0,
                    clipped_grad_norm=0.0,
                    was_clipped=False,
                    active_samples=0,
                    mean_loss=0.0,
                    shard_count=len(shard_list),
                )

            n_dec = Decimal(total_active)
            mean_g = (
                float(sum_cop / n_dec),
                float(sum_melt / n_dec),
                float(sum_pump / n_dec),
            )
            mean_loss = float(sum_loss / n_dec)

        clipped_g, raw_norm, clipped_norm, was_clipped = self.scaled_norm_and_clip(
            mean_g,
            cfg.max_grad_norm,
        )
        eff_lr = cfg.learning_rate * math.exp(-cfg.decay_rate * params.step_index)
        decay_mul = 1.0 - eff_lr * cfg.weight_decay

        next_params = LoadModelParams(
            tariff_version=params.tariff_version,
            step_index=params.step_index + 1,
            cop_weight=params.cop_weight * decay_mul - eff_lr * clipped_g[0],
            ice_melt_bias=params.ice_melt_bias * decay_mul - eff_lr * clipped_g[1],
            pump_head_gain=params.pump_head_gain * decay_mul - eff_lr * clipped_g[2],
            last_grad_norm=clipped_norm,
        )
        self._active_params = next_params
        return AccumStepResult(
            previous_params=params,
            updated_params=next_params,
            effective_lr=eff_lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            active_samples=total_active,
            mean_loss=mean_loss,
            shard_count=len(shard_list),
        )

    def stage_shard(self, shard: GradientShard) -> int:
        """Stage a micro-batch gradient shard in version-isolated buffer."""
        bucket = self._pending_shards.setdefault(shard.tariff_version, [])
        bucket.append(shard)
        return len(bucket)

    def rollback_to_checkpoint(self, checkpoint: LoadModelParams) -> List[int]:
        """Restore checkpoint params and purge staged shards from superseded tariff versions."""
        purged = [v for v in list(self._pending_shards.keys()) if v > checkpoint.tariff_version]
        for ver in purged:
            self._pending_shards.pop(ver, None)
        self._pending_shards.pop(checkpoint.tariff_version, None)
        self._active_params = checkpoint
        return sorted(purged)
