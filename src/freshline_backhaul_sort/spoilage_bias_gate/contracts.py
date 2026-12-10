"""Contracts for cold-chain spoilage damping and stale calibration version fencing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class StaleCalibrationFenceError(ValueError):
    """Raised when a shard or gradient update carries a stale or rolled-back version."""


@dataclass(frozen=True)
class HubDampingPolicy:
    """Parameters governing MAD outlier damping and spoilage excursion thresholds."""

    excursion_limit_c: float = 4.5
    hub_mad_z_cap: float = 3.5
    min_damping_factor: float = 0.15
    mad_scale_floor: float = 0.25

    def __post_init__(self) -> None:
        if self.excursion_limit_c <= 0.0:
            raise ValueError("excursion_limit_c must be positive")
        if not (0.0 < self.min_damping_factor <= 1.0):
            raise ValueError("min_damping_factor must lie in (0.0, 1.0]")


@dataclass(frozen=True)
class SpoilageTelemetry:
    """Per-slot thermal excursion observation used for hub outlier damping."""

    hub_code: str
    lane_id: str
    pair_key: str
    slot_mask: int
    temp_deviation_c: float
    excursion_dwell_min: float

    def severity_score(self, excursion_limit_c: float) -> float:
        if self.slot_mask == 0:
            return 0.0
        temp_ratio = max(0.0, self.temp_deviation_c) / max(0.1, excursion_limit_c)
        dwell_term = max(0.0, self.excursion_dwell_min) / 30.0
        return temp_ratio + dwell_term


@dataclass(frozen=True)
class GateAuditRecord:
    """Per-hub excursion summary and computed damping factor."""

    hub_code: str
    active_slots: int
    masked_slots: int
    mean_severity: float
    robust_z: float
    damping_factor: float
    outlier_damped: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "hub_code": self.hub_code,
            "active_slots": self.active_slots,
            "masked_slots": self.masked_slots,
            "mean_severity": self.mean_severity,
            "robust_z": self.robust_z,
            "damping_factor": self.damping_factor,
            "outlier_damped": self.outlier_damped,
        }


@dataclass(frozen=True)
class BiasGateDecision:
    """Final gate clearance decision covering version fencing and hub damping."""

    allowed: bool
    reason: str
    calibration_version: int
    epoch_fence: int
    hub_damping: dict[str, float] = field(default_factory=dict)
    hub_audits: tuple[GateAuditRecord, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "calibration_version": self.calibration_version,
            "epoch_fence": self.epoch_fence,
            "hub_damping": {k: self.hub_damping[k] for k in sorted(self.hub_damping)},
            "hub_audits": [a.to_dict() for a in self.hub_audits],
        }
