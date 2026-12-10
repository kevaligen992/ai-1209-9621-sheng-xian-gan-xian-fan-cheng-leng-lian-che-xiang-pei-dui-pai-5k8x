"""Contracts for backhaul pairing logits, cross-hub shards, and ranked outputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_LOGIT_CLAMP: float = 40.0


@dataclass(frozen=True)
class PairingScoreWeights:
    """Linear scoring weights for cold-chain backhaul compatibility."""

    affinity_weight: float = 1.25
    temp_gap_penalty: float = 0.65
    load_bonus_weight: float = 0.45
    distance_penalty: float = 0.30
    dwell_penalty_per_min: float = 0.04
    logit_clamp: float = DEFAULT_LOGIT_CLAMP

    def __post_init__(self) -> None:
        if self.logit_clamp <= 0.0:
            raise ValueError("logit_clamp must be positive")


@dataclass(frozen=True)
class RawScoredEntry:
    """Pre-normalization score entry bound to a canonical pair_key."""

    pair_key: str
    hub_code: str
    lane_id: str
    reefer_id: str
    cargo_id: str
    slot_index: int
    slot_mask: int
    raw_logit: float
    prior_bias: float


@dataclass(frozen=True)
class HubScoreShard:
    """Station-local unnormalized score shard prepared for cross-hub reduction."""

    shard_id: str
    hub_code: str
    entries: tuple[RawScoredEntry, ...]
    active_count: int
    masked_count: int
    local_max_logit: float


@dataclass(frozen=True)
class RankedBackhaulPair:
    """Final ranked backhaul pairing candidate with calibrated probability weight."""

    rank_index: int
    pair_key: str
    hub_code: str
    lane_id: str
    reefer_id: str
    cargo_id: str
    slot_index: int
    slot_mask: int
    raw_logit: float
    prior_bias: float
    calibrated_score: float
    normalized_weight: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank_index": self.rank_index,
            "pair_key": self.pair_key,
            "hub_code": self.hub_code,
            "lane_id": self.lane_id,
            "reefer_id": self.reefer_id,
            "cargo_id": self.cargo_id,
            "slot_index": self.slot_index,
            "slot_mask": self.slot_mask,
            "raw_logit": self.raw_logit,
            "prior_bias": self.prior_bias,
            "calibrated_score": self.calibrated_score,
            "normalized_weight": self.normalized_weight,
        }


@dataclass(frozen=True)
class PairingReductionReport:
    """Aggregated cross-hub pairing ranking report and partition diagnostics."""

    ranked_pairs: tuple[RankedBackhaulPair, ...]
    active_count: int
    masked_count: int
    max_active_logit: float
    log_partition: float
    weight_sum: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "max_active_logit": self.max_active_logit,
            "log_partition": self.log_partition,
            "weight_sum": self.weight_sum,
            "top_pairs": [p.to_dict() for p in self.ranked_pairs[:10]],
        }
