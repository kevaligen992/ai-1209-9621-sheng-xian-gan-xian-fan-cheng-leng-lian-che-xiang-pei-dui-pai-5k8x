"""Spoilage-risk anomaly gate, outlier hub damping, and stale correction version fence."""

from .contracts import (
    BiasGateDecision,
    GateAuditRecord,
    HubDampingPolicy,
    SpoilageTelemetry,
    StaleCalibrationFenceError,
)
from .service import (
    assert_active_calibration_fence,
    compute_hub_damping_weights,
    evaluate_spoilage_gate,
    filter_active_telemetry,
)

__all__ = [
    "BiasGateDecision",
    "GateAuditRecord",
    "HubDampingPolicy",
    "SpoilageTelemetry",
    "StaleCalibrationFenceError",
    "assert_active_calibration_fence",
    "compute_hub_damping_weights",
    "evaluate_spoilage_gate",
    "filter_active_telemetry",
]
