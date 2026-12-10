"""Unit tests for empty_pallet_mask scaling, moment merging, and numerical guards."""

from __future__ import annotations

import unittest

from freshline_backhaul_sort.empty_pallet_mask import (
    ScalingProfile,
    compute_lane_moments,
    merge_lane_moments,
    scale_backhaul_batch,
    scale_with_moments,
)
from freshline_backhaul_sort.hub_reefer_feed import ReeferSlotRecord


def _rec(
    idx: int,
    temp_c: float = 2.0,
    target_temp_c: float = 2.0,
    load_kg: float = 1000.0,
    distance_km: float = 500.0,
    empty: bool = False,
) -> ReeferSlotRecord:
    return ReeferSlotRecord(
        hub_code="SH-01",
        lane_id="LN-01",
        reefer_id="RF-01",
        cargo_id=f"CG-{idx:03d}",
        slot_index=idx,
        dispatch_epoch_s=1_760_003_600,
        telemetry_ts=1_759_999_500,
        temp_c=temp_c,
        target_temp_c=target_temp_c,
        load_kg=load_kg,
        distance_km=distance_km,
        base_affinity=0.75,
        empty_pallet=empty,
        slot_mask=0 if empty else 1,
    )


class TestEmptyPalletMask(unittest.TestCase):
    def test_empty_pallet_slots_contribute_exact_zero_to_moments_and_vectors(self) -> None:
        active = [_rec(0, temp_c=3.0, load_kg=1200.0), _rec(1, temp_c=5.0, load_kg=1800.0)]
        masked = [_rec(2, temp_c=99.0, load_kg=99999.0, distance_km=99999.0, empty=True)]
        res_active = scale_backhaul_batch(active)
        res_mixed = scale_backhaul_batch(active + masked)

        self.assertEqual(res_mixed.moments.active_count, 2)
        self.assertEqual(res_mixed.moments.masked_count, 1)
        self.assertAlmostEqual(res_mixed.moments.temp_gap.mean(), res_active.moments.temp_gap.mean(), places=12)
        self.assertAlmostEqual(res_mixed.moments.load_kg.variance(), res_active.moments.load_kg.variance(), places=12)

        masked_vec = [v for v in res_mixed.vectors if v.slot_mask == 0][0]
        self.assertEqual(masked_vec.z_temp_gap, 0.0)
        self.assertEqual(masked_vec.z_load_kg, 0.0)
        self.assertEqual(masked_vec.z_distance_km, 0.0)
        self.assertEqual(masked_vec.base_affinity, 0.0)

    def test_large_offset_cancellation_protection_preserves_exact_variance(self) -> None:
        offset = 1e9
        recs = [
            _rec(0, load_kg=offset + 1.0, distance_km=offset + 10.0),
            _rec(1, load_kg=offset + 2.0, distance_km=offset + 20.0),
            _rec(2, load_kg=offset + 3.0, distance_km=offset + 30.0),
        ]
        moments = compute_lane_moments(recs)
        self.assertAlmostEqual(moments.load_kg.variance(), 2.0 / 3.0, places=12)
        self.assertAlmostEqual(moments.distance_km.variance(), 200.0 / 3.0, places=12)

    def test_flat_lane_zero_variance_guard_avoids_nan_or_zero_div(self) -> None:
        recs = [_rec(i, temp_c=2.5, target_temp_c=2.0, load_kg=1500.0, distance_km=600.0) for i in range(4)]
        result = scale_backhaul_batch(recs, profile=ScalingProfile(variance_floor=1e-6))
        for vec in result.vectors:
            self.assertTrue(vec.flat_lane_guarded)
            self.assertEqual(vec.z_temp_gap, 0.0)
            self.assertEqual(vec.z_load_kg, 0.0)
            self.assertEqual(vec.z_distance_km, 0.0)

    def test_moment_merge_matches_single_batch_across_arbitrary_splits(self) -> None:
        recs = [_rec(i, temp_c=2.0 + 0.3 * i, load_kg=900.0 + 75.0 * i, distance_km=300.0 + 40.0 * i) for i in range(9)]
        full = compute_lane_moments(recs)
        shards = [compute_lane_moments(recs[0:2]), compute_lane_moments(recs[2:5]), compute_lane_moments(recs[5:9])]
        merged = merge_lane_moments(shards)
        self.assertEqual(merged.active_count, full.active_count)
        self.assertAlmostEqual(merged.temp_gap.mean(), full.temp_gap.mean(), places=12)
        self.assertAlmostEqual(merged.temp_gap.variance(), full.temp_gap.variance(), places=12)
        self.assertAlmostEqual(merged.load_kg.variance(), full.load_kg.variance(), places=12)

    def test_all_masked_batch_produces_safe_empty_moments(self) -> None:
        recs = [_rec(i, empty=True) for i in range(3)]
        res = scale_backhaul_batch(recs)
        self.assertEqual(res.moments.active_count, 0)
        self.assertEqual(res.moments.masked_count, 3)
        self.assertEqual(res.moments.load_kg.mean(), 0.0)
        self.assertTrue(all(v.slot_mask == 0 for v in res.vectors))

    def test_scale_with_moments_is_order_invariant(self) -> None:
        recs = [_rec(i, temp_c=1.5 + i * 0.4, load_kg=1100.0 + i * 110.0) for i in range(5)]
        moments = compute_lane_moments(recs)
        v_fwd = scale_with_moments(recs, moments)
        v_rev = scale_with_moments(list(reversed(recs)), moments)
        self.assertEqual(v_fwd, v_rev)


if __name__ == "__main__":
    unittest.main()
