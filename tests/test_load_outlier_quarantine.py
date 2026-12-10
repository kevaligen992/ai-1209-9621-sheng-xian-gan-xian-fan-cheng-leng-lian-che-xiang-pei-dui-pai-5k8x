"""Unit tests for robust per-lane load/distance outlier triage and evidence trails."""

from __future__ import annotations

import random
import unittest

from freshline_backhaul_sort.hub_reefer_feed import ReeferSlotRecord
from freshline_backhaul_sort.load_outlier_quarantine import (
    STATE_CLEARED,
    STATE_QUARANTINED,
    OutlierPolicy,
    triage_records,
)


def _rec(
    idx: int,
    lane: str = "LN-A",
    hub: str = "HUB-1",
    load_kg: float = 1000.0,
    distance_km: float = 500.0,
    slot_mask: int = 1,
    empty: bool = False,
) -> ReeferSlotRecord:
    return ReeferSlotRecord(
        hub_code=hub,
        lane_id=lane,
        reefer_id=f"RF-{idx:03d}",
        cargo_id=f"CG-{idx:05d}",
        slot_index=idx,
        dispatch_epoch_s=1_760_003_600,
        telemetry_ts=1_759_999_500,
        temp_c=2.0,
        target_temp_c=2.0,
        load_kg=load_kg,
        distance_km=distance_km,
        base_affinity=0.7,
        empty_pallet=empty,
        slot_mask=slot_mask,
    )


class TestLoadOutlierTriage(unittest.TestCase):
    def test_true_heavy_cargo_quarantined_with_hard_reading_evidence(self) -> None:
        # Nine near-identical normal vehicles plus one extreme heavy load.
        recs = [_rec(i, load_kg=1000.0 + i, distance_km=500.0) for i in range(9)]
        recs.append(_rec(9, load_kg=9800.0, distance_km=500.0))
        report = triage_records(recs)
        heavy_key = recs[9].pair_key()
        self.assertIn(heavy_key, report.quarantined_keys)
        self.assertNotIn(heavy_key, report.cleared_keys)
        decision = next(d for d in report.decisions if d.pair_key == heavy_key)
        self.assertEqual(decision.state, STATE_QUARANTINED)
        # Evidence must be retained so the system-chosen destination is auditable.
        self.assertTrue(decision.load_evidence.robust_z > 3.5 or decision.load_evidence.hard_ceiling_breached)
        self.assertEqual(len(decision.evidence_digest), 64)
        self.assertEqual(decision.sample_size, 10)

    def test_normal_vehicles_remain_cleared_and_keep_relative_order(self) -> None:
        recs = [_rec(i, load_kg=1000.0 + 5 * i, distance_km=480.0 + 2 * i) for i in range(8)]
        report = triage_records(recs)
        self.assertEqual(len(report.quarantined_keys), 0)
        self.assertEqual(len(report.cleared_keys), 8)
        self.assertTrue(all(d.state == STATE_CLEARED for d in report.decisions))
        # Canonical pair_key ordering is independent of input arrival order.
        shuffled = list(recs)
        random.Random(7).shuffle(shuffled)
        report_shuffled = triage_records(shuffled)
        self.assertEqual(
            [d.pair_key for d in report.decisions],
            [d.pair_key for d in report_shuffled.decisions],
        )
        self.assertEqual(report.cleared_keys, report_shuffled.cleared_keys)

    def test_masked_and_empty_slots_never_participate_in_baseline(self) -> None:
        normal = [_rec(i, load_kg=1000.0, distance_km=500.0) for i in range(6)]
        # A masked slot with an absurd reading must not inflate the lane baseline.
        masked = _rec(6, load_kg=99999.0, distance_km=99999.0, slot_mask=0, empty=True)
        report = triage_records(normal + [masked])
        self.assertEqual(len(report.decisions), 6)
        self.assertNotIn(masked.pair_key(), report.quarantined_keys)
        self.assertTrue(all(d.state == STATE_CLEARED for d in report.decisions))

    def test_distance_spike_is_quarantined_independently_of_load(self) -> None:
        recs = [_rec(i, load_kg=1000.0, distance_km=500.0) for i in range(8)]
        recs.append(_rec(8, load_kg=1000.0, distance_km=5200.0))
        report = triage_records(recs)
        spike_key = recs[8].pair_key()
        self.assertIn(spike_key, report.quarantined_keys)
        decision = next(d for d in report.decisions if d.pair_key == spike_key)
        self.assertGreater(decision.distance_evidence.robust_z, 3.5)

    def test_hard_ceiling_breach_quarantines_even_with_robust_baseline(self) -> None:
        policy = OutlierPolicy(hard_absolute_ceiling_kg=5000.0, hard_absolute_ceiling_km=8000.0)
        recs = [_rec(i, load_kg=1000.0 + 100 * i, distance_km=500.0) for i in range(6)]
        recs.append(_rec(6, load_kg=5500.0, distance_km=500.0))
        report = triage_records(recs, policy=policy)
        self.assertIn(recs[6].pair_key(), report.quarantined_keys)
        decision = next(d for d in report.decisions if d.pair_key == recs[6].pair_key())
        self.assertTrue(decision.load_evidence.hard_ceiling_breached)

    def test_cold_lane_single_extreme_reading_quarantined_pending_evidence(self) -> None:
        # Newly opened trunk line: too few samples to confirm a heavy reading.
        policy = OutlierPolicy(min_lane_sample=4)
        recs = [
            _rec(0, lane="NEW-COLD-LANE", load_kg=1000.0, distance_km=500.0),
            _rec(1, lane="NEW-COLD-LANE", load_kg=1050.0, distance_km=510.0),
            _rec(2, lane="NEW-COLD-LANE", load_kg=4200.0, distance_km=505.0),
        ]
        report = triage_records(recs, policy=policy)
        extreme_key = recs[2].pair_key()
        # With too few samples every slot is held pending supplemental evidence.
        self.assertEqual(set(report.insufficient_sample_keys), {r.pair_key() for r in recs})
        self.assertIn(extreme_key, report.quarantined_keys)
        decision = next(d for d in report.decisions if d.pair_key == extreme_key)
        self.assertEqual(decision.reason_code, "insufficient_lane_sample_outlier")
        # Even though its robust z is large, the untrusted small-sample scale
        # forces the evidence-pending reason rather than a definitive outlier call.
        self.assertGreater(decision.max_robust_z, 3.5)

    def test_cold_lane_moderate_readings_held_for_evidence_when_sample_small(self) -> None:
        policy = OutlierPolicy(min_lane_sample=4)
        recs = [
            _rec(0, lane="NEW-COLD-LANE", load_kg=1000.0, distance_km=500.0),
            _rec(1, lane="NEW-COLD-LANE", load_kg=1020.0, distance_km=505.0),
        ]
        report = triage_records(recs, policy=policy)
        # Below the minimum sample the baseline is untrusted: every slot is held
        # pending supplemental evidence rather than auto-cleared.
        self.assertEqual(len(report.cleared_keys), 0)
        self.assertEqual(set(report.quarantined_keys), {r.pair_key() for r in recs})
        self.assertTrue(
            all(
                next(d for d in report.decisions if d.pair_key == k).reason_code
                == "insufficient_lane_sample_outlier"
                for k in report.quarantined_keys
            )
        )

    def test_lane_reaches_cleared_state_once_enough_samples_accumulate(self) -> None:
        policy = OutlierPolicy(min_lane_sample=4)
        recs = [_rec(i, lane="GROWN-LANE", load_kg=1000.0 + 3 * i, distance_km=500.0) for i in range(6)]
        report = triage_records(recs, policy=policy)
        self.assertEqual(len(report.quarantined_keys), 0)
        self.assertEqual(len(report.cleared_keys), 6)

    def test_lane_statistics_are_computed_per_lane(self) -> None:
        lane_a = [_rec(i, lane="LN-A", load_kg=1000.0, distance_km=500.0) for i in range(6)]
        lane_b = [_rec(6 + i, lane="LN-B", load_kg=3000.0, distance_km=900.0) for i in range(6)]
        report = triage_records(lane_a + lane_b)
        self.assertEqual(report.lane_sample_sizes["LN-A"], 6)
        self.assertEqual(report.lane_sample_sizes["LN-B"], 6)
        self.assertTrue(all(d.state == STATE_CLEARED for d in report.decisions))

    def test_evidence_digest_is_deterministic(self) -> None:
        recs = [_rec(i, load_kg=1000.0 + i, distance_km=500.0) for i in range(7)]
        recs.append(_rec(7, load_kg=8000.0))
        d1 = triage_records(recs)
        d2 = triage_records(list(reversed(recs)))
        self.assertEqual(
            {d.pair_key: d.evidence_digest for d in d1.decisions},
            {d.pair_key: d.evidence_digest for d in d2.decisions},
        )

    def test_empty_input_returns_empty_report(self) -> None:
        report = triage_records(())
        self.assertEqual(report.decisions, ())
        self.assertEqual(report.cleared_keys, ())
        self.assertEqual(report.quarantined_keys, ())


if __name__ == "__main__":
    unittest.main()
