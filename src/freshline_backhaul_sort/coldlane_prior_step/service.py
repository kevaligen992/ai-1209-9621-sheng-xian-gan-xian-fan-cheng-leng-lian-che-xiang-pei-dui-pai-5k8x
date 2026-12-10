"""High-precision cold-lane prior gradient accumulation, clipping, and shrinkage updates."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Mapping, Sequence

from freshline_backhaul_sort.backhaul_pair_sum.contracts import RankedBackhaulPair
from freshline_backhaul_sort.empty_pallet_mask.contracts import ScaledPalletVector

from .contracts import (
    ColdLanePriorState,
    PriorGradientEntry,
    PriorGradientShard,
    PriorStepConfig,
    PriorUpdateReceipt,
)

_GRAD_PREC = 36


def shrinkage_weight(active_trips: int, prior_strength: float) -> float:
    """Compute empirical-Bayes cold-start shrinkage factor in [0, 1)."""
    if active_trips <= 0 or prior_strength <= 0.0:
        return 0.0
    return float(active_trips) / (float(active_trips) + float(prior_strength))


def _clamp_bias(value: float, bound: float) -> float:
    if not math.isfinite(value):
        return 0.0
    if value > bound:
        return bound
    if value < -bound:
        return -bound
    return value


def _logistic_prob(score: float) -> float:
    if score >= 0.0:
        z = math.exp(-min(score, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(score, -60.0))
    return z / (1.0 + z)


def accumulate_lane_gradients(
    shard_id: str,
    pairs: Sequence[RankedBackhaulPair],
    vectors_by_key: Mapping[str, ScaledPalletVector] | None = None,
    realized_labels: Mapping[str, float] | None = None,
    calibration_version: int = 1,
    epoch_fence: int = 1,
    hub_damping: Mapping[str, float] | None = None,
) -> PriorGradientShard:
    """Accumulate exact lane residual gradients while skipping masked empty slots."""
    ordered = sorted(pairs, key=lambda p: p.pair_key)
    grad_acc: dict[str, Decimal] = {}
    active_counts: dict[str, int] = {}
    masked_counts: dict[str, int] = {}

    with localcontext() as ctx:
        ctx.prec = _GRAD_PREC
        for pair in ordered:
            if pair.slot_mask == 0:
                masked_counts[pair.lane_id] = masked_counts.get(pair.lane_id, 0) + 1
                continue

            vec = vectors_by_key.get(pair.pair_key) if vectors_by_key else None
            if vec is not None and vec.slot_mask == 0:
                masked_counts[pair.lane_id] = masked_counts.get(pair.lane_id, 0) + 1
                continue

            pred_prob = _logistic_prob(pair.calibrated_score)
            if realized_labels and pair.pair_key in realized_labels:
                target = float(realized_labels[pair.pair_key])
            else:
                affinity_term = vec.base_affinity if vec is not None else 0.5
                dwell_pen = 0.05 * vec.excursion_dwell_min if vec is not None else 0.0
                target = max(0.0, min(1.0, 0.5 + 0.35 * affinity_term - dwell_pen))

            damping = float((hub_damping or {}).get(pair.hub_code, 1.0))
            if not math.isfinite(damping) or damping < 0.0:
                damping = 0.0

            residual = Decimal(str(target - pred_prob)) * Decimal(str(damping))
            lane = pair.lane_id
            grad_acc[lane] = grad_acc.get(lane, Decimal("0")) + residual
            active_counts[lane] = active_counts.get(lane, 0) + 1

    all_lanes = sorted(set(active_counts) | set(masked_counts))
    entries = tuple(
        PriorGradientEntry(
            lane_id=lane,
            active_count=active_counts.get(lane, 0),
            masked_count=masked_counts.get(lane, 0),
            grad_sum_str=str(grad_acc.get(lane, Decimal("0"))),
        )
        for lane in all_lanes
    )
    return PriorGradientShard(
        shard_id=shard_id,
        calibration_version=calibration_version,
        epoch_fence=epoch_fence,
        entries=entries,
        total_active=sum(active_counts.values()),
        total_masked=sum(masked_counts.values()),
    )


def merge_gradient_shards(
    shards: Sequence[PriorGradientShard],
    expected_version: int,
    expected_epoch_fence: int,
    merged_shard_id: str = "merged-prior-shard",
) -> PriorGradientShard:
    """Merge multi-hub or micro-batch gradient shards in canonical lane order."""
    grad_acc: dict[str, Decimal] = {}
    active_counts: dict[str, int] = {}
    masked_counts: dict[str, int] = {}

    with localcontext() as ctx:
        ctx.prec = _GRAD_PREC
        for shard in sorted(shards, key=lambda s: s.shard_id):
            if shard.calibration_version != expected_version or shard.epoch_fence != expected_epoch_fence:
                raise ValueError(
                    f"stale gradient shard {shard.shard_id}: "
                    f"version=({shard.calibration_version}, {shard.epoch_fence}) "
                    f"!= expected=({expected_version}, {expected_epoch_fence})"
                )
            for entry in shard.entries:
                lane = entry.lane_id
                grad_acc[lane] = grad_acc.get(lane, Decimal("0")) + Decimal(entry.grad_sum_str)
                active_counts[lane] = active_counts.get(lane, 0) + entry.active_count
                masked_counts[lane] = masked_counts.get(lane, 0) + entry.masked_count

    all_lanes = sorted(set(active_counts) | set(masked_counts))
    entries = tuple(
        PriorGradientEntry(
            lane_id=lane,
            active_count=active_counts.get(lane, 0),
            masked_count=masked_counts.get(lane, 0),
            grad_sum_str=str(grad_acc.get(lane, Decimal("0"))),
        )
        for lane in all_lanes
    )
    return PriorGradientShard(
        shard_id=merged_shard_id,
        calibration_version=expected_version,
        epoch_fence=expected_epoch_fence,
        entries=entries,
        total_active=sum(active_counts.values()),
        total_masked=sum(masked_counts.values()),
    )


def apply_prior_gradient_step(
    state: ColdLanePriorState,
    shard: PriorGradientShard,
    config: PriorStepConfig | None = None,
    next_version: int | None = None,
) -> PriorUpdateReceipt:
    """Apply clipped, shrinkage-weighted gradient step with L2 decay to prior state."""
    cfg = config or PriorStepConfig()
    if shard.calibration_version != state.calibration_version or shard.epoch_fence != state.epoch_fence:
        raise ValueError(
            f"version fence mismatch for shard {shard.shard_id}: "
            f"got ({shard.calibration_version}, {shard.epoch_fence}), "
            f"active ({state.calibration_version}, {state.epoch_fence})"
        )

    new_biases = dict(state.lane_biases)
    new_counts = dict(state.lane_counts)
    new_norms = dict(state.lane_grad_norms)
    applied_lanes: list[str] = []
    clipped_lanes: list[str] = []

    with localcontext() as ctx:
        ctx.prec = _GRAD_PREC
        for entry in sorted(shard.entries, key=lambda e: e.lane_id):
            if entry.active_count <= 0:
                continue
            lane = entry.lane_id
            prev_count = new_counts.get(lane, 0)
            total_count = prev_count + entry.active_count
            new_counts[lane] = total_count

            raw_mean_grad = float(Decimal(entry.grad_sum_str) / Decimal(entry.active_count))
            grad_norm = abs(raw_mean_grad)
            if grad_norm > cfg.grad_clip_norm:
                clipped_grad = math.copysign(cfg.grad_clip_norm, raw_mean_grad)
                clipped_lanes.append(lane)
            else:
                clipped_grad = raw_mean_grad

            eff_shrink = shrinkage_weight(total_count, cfg.prior_strength)
            prev_bias = new_biases.get(lane, 0.0)
            decayed_bias = prev_bias * (1.0 - cfg.l2_decay)
            updated_bias = decayed_bias + cfg.learning_rate * eff_shrink * clipped_grad
            new_biases[lane] = _clamp_bias(updated_bias, cfg.bias_bound)
            new_norms[lane] = abs(clipped_grad)
            applied_lanes.append(lane)

    target_version = next_version if next_version is not None else state.calibration_version + 1
    updated_state = ColdLanePriorState(
        calibration_version=target_version,
        epoch_fence=state.epoch_fence,
        step_count=state.step_count + 1,
        lane_biases=new_biases,
        lane_counts=new_counts,
        lane_grad_norms=new_norms,
    )
    return PriorUpdateReceipt(
        previous_version=state.calibration_version,
        new_version=target_version,
        epoch_fence=state.epoch_fence,
        applied_lanes=tuple(applied_lanes),
        clipped_lanes=tuple(clipped_lanes),
        updated_state=updated_state,
    )
