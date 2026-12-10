"""Origin-shifted high-precision moment estimation and zero-masked feature scaling."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from freshline_backhaul_sort.hub_reefer_feed.contracts import ReeferSlotRecord

from .contracts import (
    DEFAULT_VARIANCE_FLOOR,
    FeatureMomentTuple,
    LaneScalingMoments,
    ScaledPalletVector,
    ScalingProfile,
    ScalingResult,
)

_DECIMAL_PREC = 36


def _accumulate_channel(values: Sequence[Decimal]) -> FeatureMomentTuple:
    if not values:
        return FeatureMomentTuple.empty()
    with localcontext() as ctx:
        ctx.prec = _DECIMAL_PREC
        anchor = values[0]
        offsets = [v - anchor for v in values]
        n = Decimal(len(offsets))
        mean_off = sum(offsets, Decimal("0")) / n
        sum_sq = Decimal("0")
        for off in offsets:
            diff = off - mean_off
            sum_sq += diff * diff
        return FeatureMomentTuple(
            count=len(offsets),
            anchor=anchor,
            mean_offset=mean_off,
            sum_sq_centered=sum_sq,
        )


def merge_channel_moments(
    left: FeatureMomentTuple,
    right: FeatureMomentTuple,
) -> FeatureMomentTuple:
    """Associatively combine two centered high-precision moment tuples."""
    if left.count == 0:
        return right
    if right.count == 0:
        return left
    with localcontext() as ctx:
        ctx.prec = _DECIMAL_PREC
        n_a = Decimal(left.count)
        n_b = Decimal(right.count)
        n_ab = n_a + n_b
        anchor = left.anchor
        mean_a = left.mean_offset
        mean_b_shifted = (right.anchor - anchor) + right.mean_offset
        delta = mean_b_shifted - mean_a
        combined_mean_off = mean_a + delta * (n_b / n_ab)
        combined_m2 = (
            left.sum_sq_centered
            + right.sum_sq_centered
            + (delta * delta) * (n_a * n_b / n_ab)
        )
        return FeatureMomentTuple(
            count=left.count + right.count,
            anchor=anchor,
            mean_offset=combined_mean_off,
            sum_sq_centered=combined_m2,
        )


def compute_lane_moments(records: Sequence[ReeferSlotRecord]) -> LaneScalingMoments:
    """Compute exact moments strictly over unmasked active pallet slots."""
    ordered = sorted(records, key=lambda r: r.canonical_key())
    temp_vals: list[Decimal] = []
    load_vals: list[Decimal] = []
    dist_vals: list[Decimal] = []
    masked_count = 0

    for rec in ordered:
        if rec.empty_pallet or rec.slot_mask == 0:
            masked_count += 1
            continue
        if not (
            math.isfinite(rec.temp_c)
            and math.isfinite(rec.target_temp_c)
            and math.isfinite(rec.load_kg)
            and math.isfinite(rec.distance_km)
        ):
            masked_count += 1
            continue
        temp_gap = Decimal(str(abs(rec.temp_c - rec.target_temp_c)))
        temp_vals.append(temp_gap)
        load_vals.append(Decimal(str(rec.load_kg)))
        dist_vals.append(Decimal(str(rec.distance_km)))

    return LaneScalingMoments(
        active_count=len(temp_vals),
        masked_count=masked_count,
        temp_gap=_accumulate_channel(temp_vals),
        load_kg=_accumulate_channel(load_vals),
        distance_km=_accumulate_channel(dist_vals),
    )


def merge_lane_moments(
    shards: Sequence[LaneScalingMoments],
) -> LaneScalingMoments:
    """Merge multi-hub or micro-batch moment summaries associatively."""
    if not shards:
        return LaneScalingMoments.empty()
    acc = shards[0]
    for shard in shards[1:]:
        acc = LaneScalingMoments(
            active_count=acc.active_count + shard.active_count,
            masked_count=acc.masked_count + shard.masked_count,
            temp_gap=merge_channel_moments(acc.temp_gap, shard.temp_gap),
            load_kg=merge_channel_moments(acc.load_kg, shard.load_kg),
            distance_km=merge_channel_moments(acc.distance_km, shard.distance_km),
        )
    return acc


def _standardize_value(
    raw_value: float,
    moment: FeatureMomentTuple,
    floor: float,
) -> tuple[float, bool]:
    if moment.count == 0:
        return 0.0, True
    with localcontext() as ctx:
        ctx.prec = _DECIMAL_PREC
        mean_dec = moment.anchor + moment.mean_offset
        diff = Decimal(str(raw_value)) - mean_dec
        std_val, guarded = moment.std(floor)
        if guarded:
            return 0.0, True
        return float(diff / Decimal(str(std_val))), False


def scale_with_moments(
    records: Sequence[ReeferSlotRecord],
    moments: LaneScalingMoments,
    profile: ScalingProfile | None = None,
) -> tuple[ScaledPalletVector, ...]:
    """Scale candidates using pre-aggregated moments while zeroing masked slots."""
    cfg = profile or ScalingProfile()
    floor = cfg.variance_floor if cfg.variance_floor > 0 else DEFAULT_VARIANCE_FLOOR
    ordered = sorted(records, key=lambda r: r.canonical_key())
    vectors: list[ScaledPalletVector] = []

    for rec in ordered:
        if rec.empty_pallet or rec.slot_mask == 0:
            vectors.append(
                ScaledPalletVector(
                    pair_key=rec.pair_key(),
                    hub_code=rec.hub_code,
                    lane_id=rec.lane_id,
                    reefer_id=rec.reefer_id,
                    cargo_id=rec.cargo_id,
                    slot_index=rec.slot_index,
                    slot_mask=0,
                    z_temp_gap=0.0,
                    z_load_kg=0.0,
                    z_distance_km=0.0,
                    base_affinity=0.0,
                    excursion_dwell_min=0.0,
                    flat_lane_guarded=True,
                )
            )
            continue

        temp_gap = abs(rec.temp_c - rec.target_temp_c)
        z_temp, g_temp = _standardize_value(temp_gap, moments.temp_gap, floor)
        z_load, g_load = _standardize_value(rec.load_kg, moments.load_kg, floor)
        z_dist, g_dist = _standardize_value(rec.distance_km, moments.distance_km, floor)

        vectors.append(
            ScaledPalletVector(
                pair_key=rec.pair_key(),
                hub_code=rec.hub_code,
                lane_id=rec.lane_id,
                reefer_id=rec.reefer_id,
                cargo_id=rec.cargo_id,
                slot_index=rec.slot_index,
                slot_mask=1,
                z_temp_gap=z_temp,
                z_load_kg=z_load,
                z_distance_km=z_dist,
                base_affinity=float(rec.base_affinity),
                excursion_dwell_min=float(rec.excursion_dwell_min),
                flat_lane_guarded=(g_temp or g_load or g_dist),
            )
        )
    return tuple(vectors)


def scale_backhaul_batch(
    records: Sequence[ReeferSlotRecord],
    profile: ScalingProfile | None = None,
) -> ScalingResult:
    """Compute moments and standardized pallet vectors in one deterministic pass."""
    moments = compute_lane_moments(records)
    vectors = scale_with_moments(records, moments, profile=profile)
    return ScalingResult(moments=moments, vectors=vectors)
