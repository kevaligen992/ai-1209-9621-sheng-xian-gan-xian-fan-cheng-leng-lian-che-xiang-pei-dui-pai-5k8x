"""Contracts for cold-start backhaul lane prior states and gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class PriorStepConfig:
    """Hyperparameters for empirical-Bayes cold-lane prior updates."""

    prior_strength: float = 12.0
    learning_rate: float = 0.08
    grad_clip_norm: float = 2.5
    l2_decay: float = 0.01
    bias_bound: float = 4.0

    def __post_init__(self) -> None:
        if self.prior_strength <= 0.0:
            raise ValueError("prior_strength must be positive")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.grad_clip_norm <= 0.0:
            raise ValueError("grad_clip_norm must be positive")
        if not (0.0 <= self.l2_decay < 1.0):
            raise ValueError("l2_decay must lie in [0.0, 1.0)")


@dataclass(frozen=True)
class ColdLanePriorState:
    """Versioned snapshot of cold-start lane prior biases and observation counts."""

    calibration_version: int
    epoch_fence: int
    step_count: int
    lane_biases: dict[str, float] = field(default_factory=dict)
    lane_counts: dict[str, int] = field(default_factory=dict)
    lane_grad_norms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibration_version": self.calibration_version,
            "epoch_fence": self.epoch_fence,
            "step_count": self.step_count,
            "lane_biases": {k: self.lane_biases[k] for k in sorted(self.lane_biases)},
            "lane_counts": {k: self.lane_counts[k] for k in sorted(self.lane_counts)},
            "lane_grad_norms": {k: self.lane_grad_norms[k] for k in sorted(self.lane_grad_norms)},
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ColdLanePriorState:
        return cls(
            calibration_version=int(payload["calibration_version"]),
            epoch_fence=int(payload["epoch_fence"]),
            step_count=int(payload["step_count"]),
            lane_biases={str(k): float(v) for k, v in dict(payload.get("lane_biases", {})).items()},
            lane_counts={str(k): int(v) for k, v in dict(payload.get("lane_counts", {})).items()},
            lane_grad_norms={str(k): float(v) for k, v in dict(payload.get("lane_grad_norms", {})).items()},
        )

    @classmethod
    def initial(cls, calibration_version: int = 1, epoch_fence: int = 1) -> ColdLanePriorState:
        return cls(
            calibration_version=calibration_version,
            epoch_fence=epoch_fence,
            step_count=0,
            lane_biases={},
            lane_counts={},
            lane_grad_norms={},
        )


@dataclass(frozen=True)
class PriorGradientEntry:
    """Accumulated residual gradient statistics for a single cold-chain lane."""

    lane_id: str
    active_count: int
    masked_count: int
    grad_sum_str: str


@dataclass(frozen=True)
class PriorGradientShard:
    """Version-tagged shard of lane gradients produced by a station or micro-batch."""

    shard_id: str
    calibration_version: int
    epoch_fence: int
    entries: tuple[PriorGradientEntry, ...]
    total_active: int
    total_masked: int


@dataclass(frozen=True)
class PriorUpdateReceipt:
    """Result of applying merged gradient shards to a cold-lane prior snapshot."""

    previous_version: int
    new_version: int
    epoch_fence: int
    applied_lanes: tuple[str, ...]
    clipped_lanes: tuple[str, ...]
    updated_state: ColdLanePriorState

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_version": self.previous_version,
            "new_version": self.new_version,
            "epoch_fence": self.epoch_fence,
            "applied_lanes": list(self.applied_lanes),
            "clipped_lanes": list(self.clipped_lanes),
            "updated_state": self.updated_state.to_dict(),
        }
