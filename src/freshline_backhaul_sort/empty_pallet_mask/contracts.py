"""Contracts for masked cold-chain feature moments and standardized pallet vectors."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

DEFAULT_VARIANCE_FLOOR: float = 1e-6


@dataclass(frozen=True)
class ScalingProfile:
    """Hyperparameters governing cold-chain feature scaling and variance guarding."""

    variance_floor: float = DEFAULT_VARIANCE_FLOOR
    temp_penalty_weight: float = 0.65
    load_bonus_weight: float = 0.45
    distance_decay_weight: float = 0.30

    def __post_init__(self) -> None:
        if self.variance_floor <= 0.0:
            raise ValueError("variance_floor must be strictly positive")


@dataclass(frozen=True)
class FeatureMomentTuple:
    """Exact high-precision sufficient statistics for a single numerical channel."""

    count: int
    anchor: Decimal
    mean_offset: Decimal
    sum_sq_centered: Decimal

    @classmethod
    def empty(cls) -> FeatureMomentTuple:
        return cls(
            count=0,
            anchor=Decimal("0"),
            mean_offset=Decimal("0"),
            sum_sq_centered=Decimal("0"),
        )

    def mean(self) -> float:
        if self.count == 0:
            return 0.0
        return float(self.anchor + self.mean_offset)

    def variance(self) -> float:
        if self.count <= 1:
            return 0.0
        raw = self.sum_sq_centered / Decimal(self.count)
        return max(0.0, float(raw))

    def std(self, floor: float = DEFAULT_VARIANCE_FLOOR) -> tuple[float, bool]:
        """Return guarded standard deviation and whether flat-lane guard fired."""
        if self.count == 0:
            return floor, True
        var = self.variance()
        std_val = var ** 0.5
        if std_val <= floor:
            return floor, True
        return std_val, False


@dataclass(frozen=True)
class LaneScalingMoments:
    """Aggregated cold-chain sufficient statistics across active pallet slots."""

    active_count: int
    masked_count: int
    temp_gap: FeatureMomentTuple
    load_kg: FeatureMomentTuple
    distance_km: FeatureMomentTuple

    @classmethod
    def empty(cls) -> LaneScalingMoments:
        return cls(
            active_count=0,
            masked_count=0,
            temp_gap=FeatureMomentTuple.empty(),
            load_kg=FeatureMomentTuple.empty(),
            distance_km=FeatureMomentTuple.empty(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "temp_gap_mean": self.temp_gap.mean(),
            "temp_gap_var": self.temp_gap.variance(),
            "load_kg_mean": self.load_kg.mean(),
            "load_kg_var": self.load_kg.variance(),
            "distance_km_mean": self.distance_km.mean(),
            "distance_km_var": self.distance_km.variance(),
        }


@dataclass(frozen=True)
class ScaledPalletVector:
    """Standardized cold-chain feature vector for a single slot candidate."""

    pair_key: str
    hub_code: str
    lane_id: str
    reefer_id: str
    cargo_id: str
    slot_index: int
    slot_mask: int
    z_temp_gap: float
    z_load_kg: float
    z_distance_km: float
    base_affinity: float
    excursion_dwell_min: float
    flat_lane_guarded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_key": self.pair_key,
            "hub_code": self.hub_code,
            "lane_id": self.lane_id,
            "reefer_id": self.reefer_id,
            "cargo_id": self.cargo_id,
            "slot_index": self.slot_index,
            "slot_mask": self.slot_mask,
            "z_temp_gap": self.z_temp_gap,
            "z_load_kg": self.z_load_kg,
            "z_distance_km": self.z_distance_km,
            "base_affinity": self.base_affinity,
            "excursion_dwell_min": self.excursion_dwell_min,
            "flat_lane_guarded": self.flat_lane_guarded,
        }


@dataclass(frozen=True)
class ScalingResult:
    """Combined moments and scaled vectors for a batch of backhaul candidates."""

    moments: LaneScalingMoments
    vectors: tuple[ScaledPalletVector, ...]
