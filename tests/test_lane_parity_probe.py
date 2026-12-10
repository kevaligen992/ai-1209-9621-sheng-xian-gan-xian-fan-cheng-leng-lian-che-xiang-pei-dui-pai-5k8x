"""Unit tests for lane_parity_probe cross-mode equivalence and O(N) memory probe."""

from __future__ import annotations

import unittest

from freshline_backhaul_sort.coldlane_prior_step.contracts import ColdLanePriorState
from freshline_backhaul_sort.hub_reefer_feed.contracts import DispatchWindowSpec
from freshline_backhaul_sort.lane_parity_probe import (
    DEFAULT_PARITY_TOLERANCE,
    generate_synthetic_candidates,
    run_full_pipeline_single_pass,
    run_micro_batch_pipeline,
    run_shuffled_hub_shard_pipeline,
    run_tracemalloc_bench,
    verify_cross_mode_parity,
)


class TestLaneParityProbe(unittest.TestCase):
    def test_cross_mode_parity_passes_across_full_micro_single_and_shuffled(self) -> None:
        cutoff = 1_760_000_000
        records = generate_synthetic_candidates(count=36, seed=101, cutoff_ts=cutoff, include_empty_slots=True)
        report = verify_cross_mode_parity(
            records=records,
            window=DispatchWindowSpec(cutoff_ts=cutoff),
            prior_state=ColdLanePriorState.initial(),
            micro_batch_size=5,
        )
        self.assertTrue(report.passed)
        self.assertTrue(report.rank_order_exact_match)
        self.assertTrue(report.empty_mask_zero_invariant_ok)
        self.assertLessEqual(report.max_score_diff, DEFAULT_PARITY_TOLERANCE)
        self.assertLessEqual(report.max_prior_bias_diff, DEFAULT_PARITY_TOLERANCE)

    def test_single_item_micro_batch_matches_full_batch_moments_and_priors(self) -> None:
        cutoff = 1_760_000_000
        records = generate_synthetic_candidates(count=15, seed=7, cutoff_ts=cutoff)
        win = DispatchWindowSpec(cutoff_ts=cutoff)
        state = ColdLanePriorState.initial()
        m_full, _, p_full, _ = run_full_pipeline_single_pass(records, win, state)
        m_one, _, p_one, _ = run_micro_batch_pipeline(records, win, state, batch_size=1)
        self.assertAlmostEqual(m_full.load_kg.variance(), m_one.load_kg.variance(), places=12)
        for lane, val in p_full.updated_state.lane_biases.items():
            self.assertAlmostEqual(val, p_one.updated_state.lane_biases[lane], places=12)

    def test_shuffled_hub_shard_pipeline_matches_canonical_order(self) -> None:
        cutoff = 1_760_000_000
        records = generate_synthetic_candidates(count=24, seed=55, cutoff_ts=cutoff)
        win = DispatchWindowSpec(cutoff_ts=cutoff)
        state = ColdLanePriorState.initial()
        _, r_full, _, _ = run_full_pipeline_single_pass(records, win, state)
        _, r_shuf, _, _ = run_shuffled_hub_shard_pipeline(records, win, state, seed=888)
        self.assertEqual(
            [p.pair_key for p in r_full.ranked_pairs],
            [p.pair_key for p in r_shuf.ranked_pairs],
        )

    def test_tracemalloc_bench_bounded_memory_and_parity(self) -> None:
        metrics = run_tracemalloc_bench(items=120, batch_size=16, seed=33)
        self.assertTrue(metrics.parity_ok)
        self.assertGreater(metrics.throughput_ips, 0.0)
        self.assertLess(metrics.bytes_per_item, 16384.0)

    def test_empty_records_parity_check_handles_zero_active_candidates(self) -> None:
        cutoff = 1_760_000_000
        report = verify_cross_mode_parity(
            records=(),
            window=DispatchWindowSpec(cutoff_ts=cutoff),
            prior_state=ColdLanePriorState.initial(),
            micro_batch_size=3,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.active_candidates, 0)

    def test_synthetic_generator_is_deterministic_per_seed(self) -> None:
        a = generate_synthetic_candidates(count=12, seed=909)
        b = generate_synthetic_candidates(count=12, seed=909)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
