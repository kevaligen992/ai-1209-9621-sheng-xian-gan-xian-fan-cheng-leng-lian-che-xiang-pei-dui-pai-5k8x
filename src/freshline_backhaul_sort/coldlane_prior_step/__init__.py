"""Cold-start lane shrinkage prior gradient accumulation, clipping, and decay updates."""

from .contracts import (
    ColdLanePriorState,
    PriorGradientEntry,
    PriorGradientShard,
    PriorStepConfig,
    PriorUpdateReceipt,
)
from .service import (
    accumulate_lane_gradients,
    apply_prior_gradient_step,
    merge_gradient_shards,
    shrinkage_weight,
)

__all__ = [
    "ColdLanePriorState",
    "PriorGradientEntry",
    "PriorGradientShard",
    "PriorStepConfig",
    "PriorUpdateReceipt",
    "accumulate_lane_gradients",
    "apply_prior_gradient_step",
    "merge_gradient_shards",
    "shrinkage_weight",
]
