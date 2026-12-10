"""Tests for quarantine triage parity, replay equivalence, and bounded memory."""

from __future__ import annotations

import unittest

from freshline_backhaul_sort.lane_parity_probe import (
    generate_synthetic_candidates,
    run_quarantine_tracemalloc_bench,
    verify_quarantine_parity,
)
from freshline_backhaul_sort.load_outlier_quarantine import OutlierPolicy


class TestQuarantineParityProbe(unittest.TestCase):
    def test_quarantine_verdict_is_order_invariant_and_replayable(self) -> None:
        cutoff = 1_760_000_000
        records = generate_synthetic_candidates(count=48, seed=202, cutoff_ts=cutoff)
        # Inject a couple of implausible heavy outliers across lanes.
        import dataclasses

        records = list(records)
        records[5] = dataclasses.replace(records[5], load_kg=15000.0)
        # Pick an active (non-masked) slot for the second injection.
        target = next(i for i, r in enumerate(records) if r.slot_mask == 1 and i != 5)
        records[target] = dataclasses.replace(records[target], distance_km=25000.0)
        report = verify_quarantine_parity(tuple(records), policy=OutlierPolicy())
        self.assertTrue(report.passed)
        self.assertTrue(report.shuffled_verdict_match)
        self.assertTrue(report.replay_state_match)
        self.assertTrue(report.dispatch_rank_invariant)
        self.assertEqual(report.max_evidence_digest_diff, 0)
        self.assertGreaterEqual(report.quarantined_count, 2)

    def test_quarantine_parity_handles_clean_batch_without_outliers(self) -> None:
        cutoff = 1_760_000_000
        records = generate_synthetic_candidates(count=24, seed=11, cutoff_ts=cutoff)
        report = verify_quarantine_parity(records)
        self.assertTrue(report.passed)

    def test_quarantine_bench_memory_bounded_and_linear(self) -> None:
        metrics = run_quarantine_tracemalloc_bench(items=300, seed=44)
        self.assertTrue(metrics.parity_ok)
        self.assertGreater(metrics.throughput_ips, 0.0)
        # Triage + ledger must stay well under the production per-item ceiling.
        self.assertLess(metrics.bytes_per_item, 16384.0)
        self.assertLess(metrics.peak_kb, 4096.0)


if __name__ == "__main__":
    unittest.main()
