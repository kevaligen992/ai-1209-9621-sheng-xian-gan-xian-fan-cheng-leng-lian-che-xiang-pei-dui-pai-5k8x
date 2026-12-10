"""Unit tests for spoilage_bias_gate outlier hub damping and version fencing."""

from __future__ import annotations

import math
import unittest

from freshline_backhaul_sort.coldlane_prior_step.contracts import (
    ColdLanePriorState,
    PriorGradientShard,
)
from freshline_backhaul_sort.spoilage_bias_gate import (
    HubDampingPolicy,
    SpoilageTelemetry,
    StaleCalibrationFenceError,
    assert_active_calibration_fence,
    compute_hub_damping_weights,
    evaluate_spoilage_gate,
    filter_active_telemetry,
)


def _obs(
    hub: str,
    idx: int,
    dev: float = 0.5,
    dwell: float = 2.0,
    mask: int = 1,
) -> SpoilageTelemetry:
    return SpoilageTelemetry(
        hub_code=hub,
        lane_id="LN-01",
        pair_key=f"{hub}:LN-01:RF-01:CG-{idx:03d}:{idx}",
        slot_mask=mask,
        temp_deviation_c=dev,
        excursion_dwell_min=dwell,
    )


class TestSpoilageBiasGate(unittest.TestCase):
    def test_outlier_hub_damped_while_normal_hubs_remain_unclipped(self) -> None:
        obs = [
            _obs("HUB-A", 0, dev=0.4, dwell=1.0),
            _obs("HUB-B", 1, dev=0.5, dwell=1.5),
            _obs("HUB-C", 2, dev=0.6, dwell=2.0),
            _obs("HUB-OUTLIER", 3, dev=18.0, dwell=90.0),
        ]
        policy = HubDampingPolicy(excursion_limit_c=4.0, hub_mad_z_cap=2.5, min_damping_factor=0.15)
        damping, audits = compute_hub_damping_weights(obs, policy=policy)
        self.assertEqual(damping["HUB-A"], 1.0)
        self.assertEqual(damping["HUB-B"], 1.0)
        self.assertLess(damping["HUB-OUTLIER"], 0.4)
        outlier_audit = [a for a in audits if a.hub_code == "HUB-OUTLIER"][0]
        self.assertTrue(outlier_audit.outlier_damped)

    def test_masked_and_nan_telemetry_ignored_in_hub_excursion_means(self) -> None:
        obs = [
            _obs("HUB-A", 0, dev=0.5, dwell=1.0, mask=1),
            _obs("HUB-A", 1, dev=50.0, dwell=500.0, mask=0),
            _obs("HUB-A", 2, dev=math.nan, dwell=10.0, mask=1),
        ]
        active, masked_counts = filter_active_telemetry(obs)
        self.assertEqual(len(active), 1)
        self.assertEqual(masked_counts["HUB-A"], 2)
        damping, audits = compute_hub_damping_weights(obs)
        self.assertEqual(damping["HUB-A"], 1.0)
        self.assertEqual(audits[0].masked_slots, 2)

    def test_retracted_version_blocked_by_calibration_fence(self) -> None:
        active_state = ColdLanePriorState.initial(calibration_version=2, epoch_fence=2)
        with self.assertRaises(StaleCalibrationFenceError):
            assert_active_calibration_fence(
                incoming_version=3,
                incoming_epoch_fence=2,
                active_state=active_state,
                retracted_versions={3},
            )

    def test_stale_epoch_fence_blocked_after_rollback(self) -> None:
        active_state = ColdLanePriorState.initial(calibration_version=1, epoch_fence=3)
        stale_shard = PriorGradientShard(
            shard_id="old-epoch-shard",
            calibration_version=1,
            epoch_fence=2,
            entries=(),
            total_active=0,
            total_masked=0,
        )
        with self.assertRaises(StaleCalibrationFenceError):
            evaluate_spoilage_gate(stale_shard, active_state, observations=(), strict_fence=True)

    def test_soft_gate_returns_denied_decision_without_raising(self) -> None:
        active_state = ColdLanePriorState.initial(calibration_version=4, epoch_fence=1)
        stale_shard = PriorGradientShard(
            shard_id="late-v2",
            calibration_version=2,
            epoch_fence=1,
            entries=(),
            total_active=0,
            total_masked=0,
        )
        decision = evaluate_spoilage_gate(stale_shard, active_state, observations=(), strict_fence=False)
        self.assertFalse(decision.allowed)
        self.assertIn("stale calibration_version=2", decision.reason)

    def test_all_masked_observations_return_neutral_damping(self) -> None:
        obs = [_obs("HUB-X", 0, mask=0), _obs("HUB-Y", 1, mask=0)]
        damping, audits = compute_hub_damping_weights(obs)
        self.assertEqual(damping, {"HUB-X": 1.0, "HUB-Y": 1.0})
        self.assertTrue(all(not a.outlier_damped for a in audits))


if __name__ == "__main__":
    unittest.main()
