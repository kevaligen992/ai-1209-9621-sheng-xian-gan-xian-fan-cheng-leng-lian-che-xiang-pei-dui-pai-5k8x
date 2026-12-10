"""Unit tests for coldlane_prior_step gradient accumulation, clipping, and parity."""

from __future__ import annotations

import unittest

from freshline_backhaul_sort.backhaul_pair_sum.contracts import RankedBackhaulPair
from freshline_backhaul_sort.coldlane_prior_step import (
    ColdLanePriorState,
    PriorStepConfig,
    accumulate_lane_gradients,
    apply_prior_gradient_step,
    merge_gradient_shards,
    shrinkage_weight,
)


def _pair(
    idx: int,
    lane: str = "LN-NEW-01",
    score: float = 0.2,
    mask: int = 1,
) -> RankedBackhaulPair:
    return RankedBackhaulPair(
        rank_index=idx + 1,
        pair_key=f"SH-01:{lane}:RF-01:CG-{idx:03d}:{idx}",
        hub_code="SH-01",
        lane_id=lane,
        reefer_id="RF-01",
        cargo_id=f"CG-{idx:03d}",
        slot_index=idx,
        slot_mask=mask,
        raw_logit=score,
        prior_bias=0.0,
        calibrated_score=score,
        normalized_weight=0.25 if mask == 1 else 0.0,
    )


class TestColdlanePriorStep(unittest.TestCase):
    def test_masked_slots_contribute_zero_to_lane_gradients_and_counts(self) -> None:
        active = [_pair(0, score=0.1), _pair(1, score=0.4)]
        masked = [_pair(2, score=9.9, mask=0)]
        labels = {p.pair_key: 0.9 for p in active + masked}

        state = ColdLanePriorState.initial()
        g_act = accumulate_lane_gradients("s1", active, realized_labels=labels)
        g_mix = accumulate_lane_gradients("s2", active + masked, realized_labels=labels)

        r_act = apply_prior_gradient_step(state, g_act)
        r_mix = apply_prior_gradient_step(state, g_mix)
        self.assertEqual(r_act.updated_state.lane_counts, r_mix.updated_state.lane_counts)
        self.assertAlmostEqual(
            r_act.updated_state.lane_biases["LN-NEW-01"],
            r_mix.updated_state.lane_biases["LN-NEW-01"],
            places=12,
        )

    def test_micro_batch_gradient_merge_matches_single_batch_update(self) -> None:
        pairs = [_pair(i, lane="LN-A" if i % 2 == 0 else "LN-B", score=-0.3 + 0.1 * i) for i in range(10)]
        labels = {p.pair_key: 0.8 if i % 3 == 0 else 0.3 for i, p in enumerate(pairs)}
        state = ColdLanePriorState.initial(calibration_version=1, epoch_fence=1)

        g_full = accumulate_lane_gradients("full", pairs, realized_labels=labels)
        r_full = apply_prior_gradient_step(state, g_full)

        shard_a = accumulate_lane_gradients("s-a", pairs[:3], realized_labels=labels)
        shard_b = accumulate_lane_gradients("s-b", pairs[3:7], realized_labels=labels)
        shard_c = accumulate_lane_gradients("s-c", pairs[7:], realized_labels=labels)
        merged = merge_gradient_shards((shard_c, shard_a, shard_b), expected_version=1, expected_epoch_fence=1)
        r_micro = apply_prior_gradient_step(state, merged)

        self.assertEqual(r_full.updated_state.lane_counts, r_micro.updated_state.lane_counts)
        for lane in ("LN-A", "LN-B"):
            self.assertAlmostEqual(
                r_full.updated_state.lane_biases[lane],
                r_micro.updated_state.lane_biases[lane],
                places=12,
            )

    def test_gradient_clip_norm_bounds_extreme_residual_step(self) -> None:
        pairs = [_pair(0, score=-20.0)]
        labels = {pairs[0].pair_key: 100.0}
        state = ColdLanePriorState.initial()
        shard = accumulate_lane_gradients("s-clip", pairs, realized_labels=labels)
        cfg = PriorStepConfig(grad_clip_norm=0.5, learning_rate=0.1, prior_strength=1.0, l2_decay=0.0)
        receipt = apply_prior_gradient_step(state, shard, config=cfg)
        self.assertIn("LN-NEW-01", receipt.clipped_lanes)
        self.assertAlmostEqual(receipt.updated_state.lane_grad_norms["LN-NEW-01"], 0.5, places=12)

    def test_stale_version_or_epoch_fence_rejected_in_merge_and_step(self) -> None:
        state = ColdLanePriorState.initial(calibration_version=3, epoch_fence=2)
        stale_shard = accumulate_lane_gradients("stale", [_pair(0)], calibration_version=2, epoch_fence=2)
        with self.assertRaises(ValueError):
            merge_gradient_shards((stale_shard,), expected_version=3, expected_epoch_fence=2)
        with self.assertRaises(ValueError):
            apply_prior_gradient_step(state, stale_shard)

    def test_shrinkage_weight_scales_monotonically_with_active_trips(self) -> None:
        self.assertEqual(shrinkage_weight(0, 10.0), 0.0)
        self.assertAlmostEqual(shrinkage_weight(10, 10.0), 0.5, places=12)
        self.assertGreater(shrinkage_weight(50, 10.0), shrinkage_weight(10, 10.0))

    def test_l2_decay_pulls_existing_bias_when_zero_gradient(self) -> None:
        state = ColdLanePriorState(
            calibration_version=2,
            epoch_fence=1,
            step_count=1,
            lane_biases={"LN-NEW-01": 1.0},
            lane_counts={"LN-NEW-01": 12},
            lane_grad_norms={"LN-NEW-01": 0.0},
        )
        pairs = [_pair(0, score=0.0)]
        labels = {pairs[0].pair_key: 0.5}
        shard = accumulate_lane_gradients("decay", pairs, realized_labels=labels, calibration_version=2, epoch_fence=1)
        receipt = apply_prior_gradient_step(state, shard, config=PriorStepConfig(l2_decay=0.1))
        self.assertAlmostEqual(receipt.updated_state.lane_biases["LN-NEW-01"], 0.9, places=12)


if __name__ == "__main__":
    unittest.main()
