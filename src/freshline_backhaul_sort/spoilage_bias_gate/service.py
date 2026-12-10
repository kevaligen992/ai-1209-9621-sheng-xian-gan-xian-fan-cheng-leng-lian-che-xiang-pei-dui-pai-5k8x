"""Spoilage outlier hub damping and stale calibration version fence enforcement."""

from __future__ import annotations

import math
from statistics import median
from typing import AbstractSet, Sequence

from freshline_backhaul_sort.backhaul_pair_sum.contracts import RankedBackhaulPair
from freshline_backhaul_sort.coldlane_prior_step.contracts import (
    ColdLanePriorState,
    PriorGradientShard,
)

from .contracts import (
    BiasGateDecision,
    GateAuditRecord,
    HubDampingPolicy,
    SpoilageTelemetry,
    StaleCalibrationFenceError,
)


def filter_active_telemetry(
    observations: Sequence[SpoilageTelemetry],
) -> tuple[list[SpoilageTelemetry], dict[str, int]]:
    """Keep only valid unmasked telemetry records while counting masked slots per hub."""
    active: list[SpoilageTelemetry] = []
    masked_by_hub: dict[str, int] = {}
    for obs in sorted(observations, key=lambda o: (o.hub_code, o.pair_key)):
        if (
            obs.slot_mask == 0
            or not math.isfinite(obs.temp_deviation_c)
            or not math.isfinite(obs.excursion_dwell_min)
        ):
            masked_by_hub[obs.hub_code] = masked_by_hub.get(obs.hub_code, 0) + 1
            continue
        active.append(obs)
    return active, masked_by_hub


def compute_hub_damping_weights(
    observations: Sequence[SpoilageTelemetry],
    policy: HubDampingPolicy | None = None,
) -> tuple[dict[str, float], tuple[GateAuditRecord, ...]]:
    """Compute robust median/MAD-based hub damping factors ignoring masked slots."""
    cfg = policy or HubDampingPolicy()
    active, masked_by_hub = filter_active_telemetry(observations)

    scores_by_hub: dict[str, list[float]] = {}
    for obs in active:
        sev = obs.severity_score(cfg.excursion_limit_c)
        scores_by_hub.setdefault(obs.hub_code, []).append(sev)

    all_hubs = sorted(set(scores_by_hub) | set(masked_by_hub))
    if not all_hubs:
        return {}, ()

    hub_means: dict[str, float] = {
        hub: (sum(scores_by_hub[hub]) / len(scores_by_hub[hub])) if hub in scores_by_hub else 0.0
        for hub in all_hubs
    }

    active_hub_means = [hub_means[h] for h in all_hubs if h in scores_by_hub]
    if not active_hub_means:
        audits = tuple(
            GateAuditRecord(
                hub_code=hub,
                active_slots=0,
                masked_slots=masked_by_hub.get(hub, 0),
                mean_severity=0.0,
                robust_z=0.0,
                damping_factor=1.0,
                outlier_damped=False,
            )
            for hub in all_hubs
        )
        return {hub: 1.0 for hub in all_hubs}, audits

    med_val = float(median(active_hub_means))
    abs_devs = [abs(v - med_val) for v in active_hub_means]
    mad = max(float(median(abs_devs)) * 1.4826, cfg.mad_scale_floor)

    damping_map: dict[str, float] = {}
    audits_list: list[GateAuditRecord] = []
    for hub in all_hubs:
        active_cnt = len(scores_by_hub.get(hub, ()))
        masked_cnt = masked_by_hub.get(hub, 0)
        mean_sev = hub_means[hub]
        if active_cnt == 0:
            robust_z = 0.0
            damping = 1.0
            damped = False
        else:
            robust_z = max(0.0, (mean_sev - med_val) / mad)
            if robust_z > cfg.hub_mad_z_cap:
                excess = robust_z - cfg.hub_mad_z_cap
                raw_damp = 1.0 / (1.0 + excess)
                damping = max(cfg.min_damping_factor, raw_damp)
                damped = True
            else:
                damping = 1.0
                damped = False
        damping_map[hub] = damping
        audits_list.append(
            GateAuditRecord(
                hub_code=hub,
                active_slots=active_cnt,
                masked_slots=masked_cnt,
                mean_severity=mean_sev,
                robust_z=robust_z,
                damping_factor=damping,
                outlier_damped=damped,
            )
        )

    return damping_map, tuple(audits_list)


def assert_active_calibration_fence(
    incoming_version: int,
    incoming_epoch_fence: int,
    active_state: ColdLanePriorState,
    retracted_versions: AbstractSet[int] = frozenset(),
) -> None:
    """Reject shards from superseded, rolled-back, or mismatched calibration epochs."""
    if incoming_version in retracted_versions:
        raise StaleCalibrationFenceError(
            f"calibration_version={incoming_version} has been retracted by rollback"
        )
    if incoming_version != active_state.calibration_version:
        raise StaleCalibrationFenceError(
            f"stale calibration_version={incoming_version}, "
            f"active={active_state.calibration_version}"
        )
    if incoming_epoch_fence != active_state.epoch_fence:
        raise StaleCalibrationFenceError(
            f"stale epoch_fence={incoming_epoch_fence}, "
            f"active={active_state.epoch_fence}"
        )


def evaluate_spoilage_gate(
    shard: PriorGradientShard,
    active_state: ColdLanePriorState,
    observations: Sequence[SpoilageTelemetry],
    ranked_pairs: Sequence[RankedBackhaulPair] = (),
    retracted_versions: AbstractSet[int] = frozenset(),
    policy: HubDampingPolicy | None = None,
    strict_fence: bool = True,
) -> BiasGateDecision:
    """Evaluate version fence clearance and compute per-hub spoilage damping weights."""
    try:
        assert_active_calibration_fence(
            incoming_version=shard.calibration_version,
            incoming_epoch_fence=shard.epoch_fence,
            active_state=active_state,
            retracted_versions=retracted_versions,
        )
    except StaleCalibrationFenceError as exc:
        if strict_fence:
            raise
        return BiasGateDecision(
            allowed=False,
            reason=str(exc),
            calibration_version=shard.calibration_version,
            epoch_fence=shard.epoch_fence,
            hub_damping={},
            hub_audits=(),
        )

    derived_obs = list(observations)
    if not derived_obs and ranked_pairs:
        for pair in ranked_pairs:
            derived_obs.append(
                SpoilageTelemetry(
                    hub_code=pair.hub_code,
                    lane_id=pair.lane_id,
                    pair_key=pair.pair_key,
                    slot_mask=pair.slot_mask,
                    temp_deviation_c=0.0,
                    excursion_dwell_min=0.0,
                )
            )

    damping_map, audits = compute_hub_damping_weights(derived_obs, policy=policy)
    return BiasGateDecision(
        allowed=True,
        reason="cleared",
        calibration_version=active_state.calibration_version,
        epoch_fence=active_state.epoch_fence,
        hub_damping=damping_map,
        hub_audits=audits,
    )
