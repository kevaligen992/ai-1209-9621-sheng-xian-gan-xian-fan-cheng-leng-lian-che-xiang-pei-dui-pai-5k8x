"""Cross-hub deterministic pairing score reduction and order-invariant ranking."""

from .contracts import (
    DEFAULT_LOGIT_CLAMP,
    HubScoreShard,
    PairingReductionReport,
    PairingScoreWeights,
    RankedBackhaulPair,
)
from .service import (
    build_hub_score_shard,
    compute_raw_logit,
    rank_backhaul_vectors,
    reduce_hub_shards,
)

__all__ = [
    "DEFAULT_LOGIT_CLAMP",
    "HubScoreShard",
    "PairingReductionReport",
    "PairingScoreWeights",
    "RankedBackhaulPair",
    "build_hub_score_shard",
    "compute_raw_logit",
    "rank_backhaul_vectors",
    "reduce_hub_shards",
]
