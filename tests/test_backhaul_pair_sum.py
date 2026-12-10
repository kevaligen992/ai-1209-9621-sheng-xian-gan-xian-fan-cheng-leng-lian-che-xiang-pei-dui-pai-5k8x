"""Unit tests for backhaul_pair_sum logit stability and cross-hub shard reduction."""

from __future__ import annotations

import math
import random
import unittest

from freshline_backhaul_sort.backhaul_pair_sum import (
    PairingScoreWeights,
    build_hub_score_shard,
    rank_backhaul_vectors,
    reduce_hub_shards,
)
from freshline_backhaul_sort.empty_pallet_mask.contracts import ScaledPalletVector


def _vec(
    idx: int,
    hub: str = "SH-01",
    lane: str = "LN-A",
    affinity: float = 0.7,
    z_temp: float = 0.0,
    z_load: float = 0.0,
    z_dist: float = 0.0,
    mask: int = 1,
) -> ScaledPalletVector:
    return ScaledPalletVector(
        pair_key=f"{hub}:{lane}:RF-01:CG-{idx:03d}:{idx}",
        hub_code=hub,
        lane_id=lane,
        reefer_id="RF-01",
        cargo_id=f"CG-{idx:03d}",
        slot_index=idx,
        slot_mask=mask,
        z_temp_gap=z_temp,
        z_load_kg=z_load,
        z_distance_km=z_dist,
        base_affinity=affinity,
        excursion_dwell_min=0.0,
        flat_lane_guarded=False,
    )


class TestBackhaulPairSum(unittest.TestCase):
    def test_extreme_logits_do_not_overflow_or_underflow_to_nan(self) -> None:
        vecs = [
            _vec(0, affinity=1200.0),
            _vec(1, affinity=1199.0),
            _vec(2, affinity=-1500.0),
        ]
        report = rank_backhaul_vectors(vecs, weights=PairingScoreWeights(logit_clamp=1000.0))
        self.assertTrue(math.isfinite(report.log_partition))
        self.assertAlmostEqual(report.weight_sum, 1.0, places=12)
        for pair in report.ranked_pairs:
            self.assertTrue(math.isfinite(pair.normalized_weight))
            self.assertTrue(math.isfinite(pair.calibrated_score))

    def test_masked_slots_excluded_from_normalization_mass(self) -> None:
        active = [_vec(0, affinity=0.9), _vec(1, affinity=0.4)]
        masked = [_vec(2, affinity=50.0, mask=0)]
        r_active = rank_backhaul_vectors(active)
        r_mixed = rank_backhaul_vectors(active + masked)

        w_active = {p.pair_key: p.normalized_weight for p in r_active.ranked_pairs}
        w_mixed = {p.pair_key: p.normalized_weight for p in r_mixed.ranked_pairs if p.slot_mask == 1}
        for key, val in w_active.items():
            self.assertAlmostEqual(w_mixed[key], val, places=12)
        masked_row = [p for p in r_mixed.ranked_pairs if p.slot_mask == 0][0]
        self.assertEqual(masked_row.normalized_weight, 0.0)
        self.assertEqual(masked_row.calibrated_score, 0.0)

    def test_arbitrary_shuffle_order_produces_exact_same_ranking(self) -> None:
        vecs = [_vec(i, affinity=0.1 + 0.09 * i, z_temp=-0.2 * i) for i in range(12)]
        ref = rank_backhaul_vectors(vecs)
        shuffled = list(vecs)
        random.Random(123).shuffle(shuffled)
        alt = rank_backhaul_vectors(shuffled)
        self.assertEqual(
            [p.pair_key for p in ref.ranked_pairs],
            [p.pair_key for p in alt.ranked_pairs],
        )
        for a, b in zip(ref.ranked_pairs, alt.ranked_pairs):
            self.assertAlmostEqual(a.normalized_weight, b.normalized_weight, places=12)

    def test_cross_hub_shard_reduction_matches_global_ranking(self) -> None:
        vecs = [
            _vec(0, hub="SH-01", affinity=0.8),
            _vec(1, hub="WH-02", affinity=0.6),
            _vec(2, hub="GZ-03", affinity=0.95),
            _vec(3, hub="SH-01", affinity=0.3),
        ]
        global_res = rank_backhaul_vectors(vecs)
        s_sh = build_hub_score_shard("s-sh", "SH-01", [vecs[0], vecs[3]])
        s_wh = build_hub_score_shard("s-wh", "WH-02", [vecs[1]])
        s_gz = build_hub_score_shard("s-gz", "GZ-03", [vecs[2]])
        reduced = reduce_hub_shards((s_gz, s_sh, s_wh))
        self.assertEqual(
            [p.pair_key for p in global_res.ranked_pairs],
            [p.pair_key for p in reduced.ranked_pairs],
        )
        self.assertAlmostEqual(reduced.log_partition, global_res.log_partition, places=12)

    def test_deterministic_tie_breaking_uses_pair_key(self) -> None:
        v_b = _vec(1, hub="WH-02", affinity=0.5)
        v_a = _vec(0, hub="SH-01", affinity=0.5)
        res = rank_backhaul_vectors([v_b, v_a])
        self.assertEqual(res.ranked_pairs[0].hub_code, "SH-01")
        self.assertEqual(res.ranked_pairs[1].hub_code, "WH-02")

    def test_all_masked_shards_yield_zero_partition_and_weights(self) -> None:
        vecs = [_vec(0, mask=0), _vec(1, mask=0)]
        res = rank_backhaul_vectors(vecs)
        self.assertEqual(res.active_count, 0)
        self.assertEqual(res.weight_sum, 0.0)
        self.assertTrue(all(p.normalized_weight == 0.0 for p in res.ranked_pairs))


if __name__ == "__main__":
    unittest.main()
