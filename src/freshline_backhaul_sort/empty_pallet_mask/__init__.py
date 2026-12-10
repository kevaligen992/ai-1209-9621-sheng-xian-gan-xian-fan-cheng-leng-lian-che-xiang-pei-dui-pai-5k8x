"""Cold-chain temperature/load scaling, dead-pallet slot zeroing, and flat-lane variance guard."""

from .contracts import (
    DEFAULT_VARIANCE_FLOOR,
    FeatureMomentTuple,
    LaneScalingMoments,
    ScaledPalletVector,
    ScalingProfile,
    ScalingResult,
)
from .service import (
    compute_lane_moments,
    merge_lane_moments,
    scale_backhaul_batch,
    scale_with_moments,
)

__all__ = [
    "DEFAULT_VARIANCE_FLOOR",
    "FeatureMomentTuple",
    "LaneScalingMoments",
    "ScaledPalletVector",
    "ScalingProfile",
    "ScalingResult",
    "compute_lane_moments",
    "merge_lane_moments",
    "scale_backhaul_batch",
    "scale_with_moments",
]
