"""End-to-end coordinator tests for outlier quarantine, dispatch list, and replay."""

from __future__ import annotations

import unittest

from freshline_backhaul_sort.coordinator import BackhaulSortCoordinator
from freshline_backhaul_sort.hub_reefer_feed import ReeferSlotRecord
from freshline_backhaul_sort.load_outlier_quarantine import (
    STATE_QUARANTINED,
    STATE_RELEASED,
)


def _rec(idx: int, load_kg: float = 1000.0, distance_km: float = 500.0, lane: str = "LN-A") -> ReeferSlotRecord:
    return ReeferSlotRecord(
        hub_code="HUB-1",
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
    )


def _batch_with_one_extreme() -> list[ReeferSlotRecord]:
    recs = [_rec(i, load_kg=1000.0 + 5 * i, distance_km=500.0) for i in range(9)]
    recs.append(_rec(9, load_kg=9500.0, distance_km=500.0))
    return recs


class TestCoordinatorQuarantineIntegration(unittest.TestCase):
    def test_extreme_vehicle_quarantined_and_absent_from_dispatch_list(self) -> None:
        coord = BackhaulSortCoordinator(":memory:")
        try:
            recs = _batch_with_one_extreme()
            out = coord.sort_and_calibrate(
                recs, cutoff_ts=1_760_000_000, batch_size=4,
                idempotency_key="int-1", expected_lock_rev=1,
            )
            extreme_key = recs[9].pair_key()
            self.assertIn(extreme_key, out["quarantine"]["quarantined_pair_keys"])
            dispatch_keys = [row["pair_key"] for row in out["dispatch_list"]]
            self.assertNotIn(extreme_key, dispatch_keys)
            # The nine normal vehicles are all dispatchable.
            self.assertEqual(len(dispatch_keys), 9)
            self.assertTrue(out["quarantine"]["reconciliation"]["consistent"])
        finally:
            coord.close()

    def test_quarantine_does_not_rewrite_other_vehicles_ranks(self) -> None:
        coord = BackhaulSortCoordinator(":memory:")
        try:
            recs = _batch_with_one_extreme()
            normal = recs[:9]
            out_with = coord.sort_and_calibrate(
                recs, cutoff_ts=1_760_000_000, idempotency_key="rank-with", expected_lock_rev=1,
            )
            # Re-run a baseline batch containing only the normal vehicles on a fresh ledger.
        finally:
            coord.close()

        baseline = BackhaulSortCoordinator(":memory:")
        try:
            out_base = baseline.sort_and_calibrate(
                normal, cutoff_ts=1_760_000_000, idempotency_key="rank-base", expected_lock_rev=1,
            )
            base_order = [p["pair_key"] for p in out_base["ranking"]["top_pairs"]]
            with_order = [
                p["pair_key"] for p in out_with["ranking"]["top_pairs"] if p["pair_key"] in set(base_order)
            ]
            # Relative order of every normal vehicle is identical; ranks are not rewritten.
            self.assertEqual(base_order, with_order)
        finally:
            baseline.close()

    def test_quarantined_vehicle_contributes_zero_to_cold_lane_prior(self) -> None:
        coord = BackhaulSortCoordinator(":memory:")
        try:
            recs = _batch_with_one_extreme()
            out = coord.sort_and_calibrate(
                recs, cutoff_ts=1_760_000_000, idempotency_key="prior-1", expected_lock_rev=1,
            )
            lane_counts = out["commit"]["active_state"]["lane_counts"]
            # Only the nine normal active slots feed the prior gradient accumulator.
            self.assertEqual(lane_counts.get("LN-A"), 9)
        finally:
            coord.close()

    def test_release_then_rerun_admits_vehicle_without_double_release(self) -> None:
        coord = BackhaulSortCoordinator(":memory:")
        try:
            recs = _batch_with_one_extreme()
            out = coord.sort_and_calibrate(
                recs, cutoff_ts=1_760_000_000, idempotency_key="rel-flow-1", expected_lock_rev=1,
            )
            extreme_key = recs[9].pair_key()
            self.assertEqual(coord.quarantine.state_of(extreme_key), STATE_QUARANTINED)

            release = coord.release_quarantine(
                pair_key=extreme_key,
                evidence={"recalibrated_load_kg": 1010.0, "scale_ticket": "TKT-9"},
                idempotency_key="release-9",
                expected_lock_rev=0,
            )
            self.assertEqual(release["state"], STATE_RELEASED)
            self.assertFalse(release["replayed"])

            # Replaying the same release records nothing new.
            replay = coord.release_quarantine(
                pair_key=extreme_key,
                evidence={"recalibrated_load_kg": 1010.0, "scale_ticket": "TKT-9"},
                idempotency_key="release-9",
            )
            self.assertTrue(replay["replayed"])
            self.assertEqual(coord.quarantine.status_summary().release_event_count, 1)

            # Re-run dispatch: the released slot is now admitted and reconciliation holds.
            out2 = coord.sort_and_calibrate(
                recs, cutoff_ts=1_760_000_000, idempotency_key="rel-flow-2", expected_lock_rev=2,
            )
            dispatch_keys = [row["pair_key"] for row in out2["dispatch_list"]]
            self.assertIn(extreme_key, dispatch_keys)
            self.assertEqual(len(dispatch_keys), 10)
            self.assertTrue(out2["quarantine"]["reconciliation"]["consistent"])
        finally:
            coord.close()

    def test_reject_keeps_bad_reading_out_of_dispatch_on_rerun(self) -> None:
        coord = BackhaulSortCoordinator(":memory:")
        try:
            recs = _batch_with_one_extreme()
            coord.sort_and_calibrate(
                recs, cutoff_ts=1_760_000_000, idempotency_key="rej-flow-1", expected_lock_rev=1,
            )
            extreme_key = recs[9].pair_key()
            coord.release_quarantine(
                pair_key=extreme_key,
                evidence={"sensor_fault_confirmed": True},
                idempotency_key="reject-9",
                release=False,
            )
            out = coord.sort_and_calibrate(
                recs, cutoff_ts=1_760_000_000, idempotency_key="rej-flow-2", expected_lock_rev=2,
            )
            dispatch_keys = [row["pair_key"] for row in out["dispatch_list"]]
            self.assertNotIn(extreme_key, dispatch_keys)
            self.assertTrue(out["quarantine"]["reconciliation"]["consistent"])
        finally:
            coord.close()

    def test_same_request_replay_returns_identical_dispatch_and_quarantine_view(self) -> None:
        coord = BackhaulSortCoordinator(":memory:")
        try:
            recs = _batch_with_one_extreme()
            kwargs = dict(cutoff_ts=1_760_000_000, idempotency_key="idem-view", expected_lock_rev=1)
            first = coord.sort_and_calibrate(recs, **kwargs)
            replay = coord.sort_and_calibrate(recs, **kwargs)
            self.assertTrue(replay["commit"]["replayed"])
            self.assertEqual(
                [r["pair_key"] for r in first["dispatch_list"]],
                [r["pair_key"] for r in replay["dispatch_list"]],
            )
            self.assertEqual(
                first["quarantine"]["quarantined_pair_keys"],
                replay["quarantine"]["quarantined_pair_keys"],
            )
            # Replay must not append duplicate triage events.
            event_count = coord.quarantine.status_summary().event_count
            coord.sort_and_calibrate(recs, **kwargs)
            self.assertEqual(coord.quarantine.status_summary().event_count, event_count)
        finally:
            coord.close()

    def test_rollback_then_full_replay_keeps_dispatch_and_ledger_consistent(self) -> None:
        coord = BackhaulSortCoordinator(":memory:")
        try:
            recs = _batch_with_one_extreme()
            coord.sort_and_calibrate(
                recs, cutoff_ts=1_760_000_000, batch_size=5,
                idempotency_key="rb-1", expected_lock_rev=1,
            )
            second = coord.sort_and_calibrate(
                recs, cutoff_ts=1_760_000_000, batch_size=6,
                idempotency_key="rb-2", expected_lock_rev=2,
            )
            # Roll back the cold-lane calibration; quarantine ledger is independent.
            rb = coord.rollback(target_version_id=1, expected_lock_rev=3)
            self.assertIn(second["commit"]["version_id"], rb["rolled_back_versions"])

            # Replaying the original request after rollback must reproduce the same
            # dispatchable list (quarantine state survives the calibration rollback).
            replay = coord.sort_and_calibrate(
                recs, cutoff_ts=1_760_000_000, batch_size=5,
                idempotency_key="rb-1", expected_lock_rev=int(rb["new_lock_rev"]),
            )
            extreme_key = recs[9].pair_key()
            dispatch_keys = [row["pair_key"] for row in replay["dispatch_list"]]
            self.assertNotIn(extreme_key, dispatch_keys)
            self.assertEqual(len(dispatch_keys), 9)
            self.assertTrue(replay["quarantine"]["reconciliation"]["consistent"])
        finally:
            coord.close()

    def test_quarantine_disabled_passes_all_active_slots_through(self) -> None:
        coord = BackhaulSortCoordinator(":memory:")
        try:
            recs = _batch_with_one_extreme()
            out = coord.sort_and_calibrate(
                recs, cutoff_ts=1_760_000_000, idempotency_key="no-q",
                expected_lock_rev=1, enable_quarantine=False,
            )
            self.assertEqual(len(out["dispatch_list"]), 10)
            self.assertIsNone(out["quarantine"]["ledger"])
        finally:
            coord.close()


if __name__ == "__main__":
    unittest.main()
