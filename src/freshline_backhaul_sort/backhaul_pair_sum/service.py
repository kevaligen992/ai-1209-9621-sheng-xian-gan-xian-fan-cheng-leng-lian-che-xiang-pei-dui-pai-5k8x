"""Overflow-safe logit scoring and order-invariant cross-hub shard reduction."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Mapping, Sequence

from freshline_backhaul_sort.empty_pallet_mask.contracts import ScaledPalletVector

from .contracts import (
    HubScoreShard,
    PairingReductionReport,
    PairingScoreWeights,
    RankedBackhaulPair,
    RawScoredEntry,
)

_REDUCE_PREC = 36
_EXP_UNDERFLOW_SHIFT = -700.0


def _clamp(value: float, limit: float) -> float:
    if not math.isfinite(value):
        return 0.0
    if value > limit:
        return limit
    if value < -limit:
        return -limit
    return value


def compute_raw_logit(
    vector: ScaledPalletVector,
    weights: PairingScoreWeights | None = None,
    lane_biases: Mapping[str, float] | None = None,
) -> tuple[float, float]:
    """Compute bounded raw compatibility logit and applied cold-lane prior bias."""
    if vector.slot_mask == 0:
        return 0.0, 0.0
    cfg = weights or PairingScoreWeights()
    bias = float((lane_biases or {}).get(vector.lane_id, 0.0))
    if not math.isfinite(bias):
        bias = 0.0

    score = (
        cfg.affinity_weight * vector.base_affinity
        - cfg.temp_gap_penalty * vector.z_temp_gap
        + cfg.load_bonus_weight * vector.z_load_kg
        - cfg.distance_penalty * vector.z_distance_km
        - cfg.dwell_penalty_per_min * max(0.0, vector.excursion_dwell_min)
        + bias
    )
    return _clamp(score, cfg.logit_clamp), bias


def build_hub_score_shard(
    shard_id: str,
    hub_code: str,
    vectors: Sequence[ScaledPalletVector],
    weights: PairingScoreWeights | None = None,
    lane_biases: Mapping[str, float] | None = None,
) -> HubScoreShard:
    """Create a canonicalized station score shard from standardized pallet vectors."""
    ordered = sorted(vectors, key=lambda v: v.pair_key)
    entries: list[RawScoredEntry] = []
    active_logits: list[float] = []

    for vec in ordered:
        raw_logit, prior_bias = compute_raw_logit(vec, weights=weights, lane_biases=lane_biases)
        entries.append(
            RawScoredEntry(
                pair_key=vec.pair_key,
                hub_code=vec.hub_code,
                lane_id=vec.lane_id,
                reefer_id=vec.reefer_id,
                cargo_id=vec.cargo_id,
                slot_index=vec.slot_index,
                slot_mask=vec.slot_mask,
                raw_logit=raw_logit,
                prior_bias=prior_bias,
            )
        )
        if vec.slot_mask == 1:
            active_logits.append(raw_logit)

    local_max = max(active_logits) if active_logits else 0.0
    return HubScoreShard(
        shard_id=shard_id,
        hub_code=hub_code,
        entries=tuple(entries),
        active_count=len(active_logits),
        masked_count=len(entries) - len(active_logits),
        local_max_logit=local_max,
    )


def _safe_shifted_exp(logit: float, max_logit: float) -> Decimal:
    shift = logit - max_logit
    if shift <= _EXP_UNDERFLOW_SHIFT:
        return Decimal("0")
    return Decimal(str(math.exp(shift)))


def reduce_hub_shards(
    shards: Sequence[HubScoreShard],
    include_masked_in_output: bool = True,
) -> PairingReductionReport:
    """Deterministically merge multi-hub shards into stabilized normalized rankings."""
    merged_by_key: dict[str, RawScoredEntry] = {}
    for shard in sorted(shards, key=lambda s: s.shard_id):
        for entry in shard.entries:
            merged_by_key[entry.pair_key] = entry

    canonical_entries = [merged_by_key[k] for k in sorted(merged_by_key.keys())]
    active_entries = [e for e in canonical_entries if e.slot_mask == 1]
    masked_count = len(canonical_entries) - len(active_entries)

    if not active_entries:
        empty_ranked = tuple(
            RankedBackhaulPair(
                rank_index=idx + 1,
                pair_key=entry.pair_key,
                hub_code=entry.hub_code,
                lane_id=entry.lane_id,
                reefer_id=entry.reefer_id,
                cargo_id=entry.cargo_id,
                slot_index=entry.slot_index,
                slot_mask=0,
                raw_logit=0.0,
                prior_bias=0.0,
                calibrated_score=0.0,
                normalized_weight=0.0,
            )
            for idx, entry in enumerate(canonical_entries)
        ) if include_masked_in_output else ()
        return PairingReductionReport(
            ranked_pairs=empty_ranked,
            active_count=0,
            masked_count=masked_count,
            max_active_logit=0.0,
            log_partition=0.0,
            weight_sum=0.0,
        )

    max_logit = max(e.raw_logit for e in active_entries)
    with localcontext() as ctx:
        ctx.prec = _REDUCE_PREC
        exp_terms: dict[str, Decimal] = {}
        denom = Decimal("0")
        for entry in active_entries:
            val = _safe_shifted_exp(entry.raw_logit, max_logit)
            exp_terms[entry.pair_key] = val
            denom += val

        if denom <= Decimal("0"):
            uniform = Decimal("1") / Decimal(len(active_entries))
            weights_map = {e.pair_key: float(uniform) for e in active_entries}
            log_partition = max_logit + math.log(len(active_entries))
            total_w = float(uniform * Decimal(len(active_entries)))
        else:
            weights_map = {k: float(v / denom) for k, v in exp_terms.items()}
            log_partition = max_logit + math.log(float(denom))
            total_w = float(sum((v / denom for v in exp_terms.values()), Decimal("0")))

    ranked_active = sorted(
        active_entries,
        key=lambda e: (-round(e.raw_logit, 12), e.pair_key),
    )
    ranked_rows: list[RankedBackhaulPair] = []
    for idx, entry in enumerate(ranked_active, start=1):
        norm_w = weights_map[entry.pair_key]
        ranked_rows.append(
            RankedBackhaulPair(
                rank_index=idx,
                pair_key=entry.pair_key,
                hub_code=entry.hub_code,
                lane_id=entry.lane_id,
                reefer_id=entry.reefer_id,
                cargo_id=entry.cargo_id,
                slot_index=entry.slot_index,
                slot_mask=1,
                raw_logit=entry.raw_logit,
                prior_bias=entry.prior_bias,
                calibrated_score=entry.raw_logit,
                normalized_weight=norm_w,
            )
        )

    if include_masked_in_output:
        masked_entries = [e for e in canonical_entries if e.slot_mask == 0]
        for entry in masked_entries:
            ranked_rows.append(
                RankedBackhaulPair(
                    rank_index=len(ranked_rows) + 1,
                    pair_key=entry.pair_key,
                    hub_code=entry.hub_code,
                    lane_id=entry.lane_id,
                    reefer_id=entry.reefer_id,
                    cargo_id=entry.cargo_id,
                    slot_index=entry.slot_index,
                    slot_mask=0,
                    raw_logit=0.0,
                    prior_bias=0.0,
                    calibrated_score=0.0,
                    normalized_weight=0.0,
                )
            )

    return PairingReductionReport(
        ranked_pairs=tuple(ranked_rows),
        active_count=len(active_entries),
        masked_count=masked_count,
        max_active_logit=max_logit,
        log_partition=log_partition,
        weight_sum=total_w,
    )


def rank_backhaul_vectors(
    vectors: Sequence[ScaledPalletVector],
    weights: PairingScoreWeights | None = None,
    lane_biases: Mapping[str, float] | None = None,
    include_masked_in_output: bool = True,
) -> PairingReductionReport:
    """Single-step helper to score vectors and produce deterministic rankings."""
    shard = build_hub_score_shard(
        shard_id="single-hub-shard",
        hub_code="ALL",
        vectors=vectors,
        weights=weights,
        lane_biases=lane_biases,
    )
    return reduce_hub_shards((shard,), include_masked_in_output=include_masked_in_output)
