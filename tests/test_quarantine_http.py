"""HTTP router tests for quarantine status and supplemental-evidence release endpoints."""

from __future__ import annotations

import json
import unittest

from freshline_backhaul_sort.coordinator import BackhaulSortCoordinator
from freshline_backhaul_sort.http_api import ApiDispatchRouter, REGISTERED_ROUTES
from freshline_backhaul_sort.load_outlier_quarantine import STATE_RELEASED


def _extreme_payload() -> list[dict[str, object]]:
    from freshline_backhaul_sort.hub_reefer_feed import ReeferSlotRecord

    recs = []
    for i in range(9):
        recs.append(
            ReeferSlotRecord(
                hub_code="HUB-1", lane_id="LN-A", reefer_id=f"RF-{i:03d}", cargo_id=f"CG-{i:05d}",
                slot_index=i, dispatch_epoch_s=1_760_003_600, telemetry_ts=1_759_999_500,
                temp_c=2.0, target_temp_c=2.0, load_kg=1000.0 + 5 * i, distance_km=500.0,
                base_affinity=0.7,
            )
        )
    recs.append(
        ReeferSlotRecord(
            hub_code="HUB-1", lane_id="LN-A", reefer_id="RF-009", cargo_id="CG-00009",
            slot_index=9, dispatch_epoch_s=1_760_003_600, telemetry_ts=1_759_999_500,
            temp_c=2.0, target_temp_c=2.0, load_kg=9500.0, distance_km=500.0, base_affinity=0.7,
        )
    )
    return [
        {
            "hub_code": r.hub_code, "lane_id": r.lane_id, "reefer_id": r.reefer_id,
            "cargo_id": r.cargo_id, "slot_index": r.slot_index, "dispatch_epoch_s": r.dispatch_epoch_s,
            "telemetry_ts": r.telemetry_ts, "temp_c": r.temp_c, "target_temp_c": r.target_temp_c,
            "load_kg": r.load_kg, "distance_km": r.distance_km, "base_affinity": r.base_affinity,
            "empty_pallet": r.empty_pallet, "slot_mask": r.slot_mask,
            "excursion_dwell_min": r.excursion_dwell_min,
        }
        for r in recs
    ]


class TestQuarantineHttpRoutes(unittest.TestCase):
    def test_quarantine_routes_registered(self) -> None:
        paths = {r["path"] for r in REGISTERED_ROUTES}
        self.assertIn("/api/v1/quarantine/status", paths)
        self.assertIn("/api/v1/quarantine/release", paths)

    def test_sort_rank_then_status_then_release_flow(self) -> None:
        coord = BackhaulSortCoordinator(":memory:")
        try:
            router = ApiDispatchRouter(coord)
            sort_body = json.dumps(
                {
                    "candidates": _extreme_payload(),
                    "cutoff_ts": 1_760_000_000,
                    "idempotency_key": "http-q-1",
                    "expected_lock_rev": 1,
                }
            ).encode("utf-8")
            code, res = router.handle_request("POST", "/api/v1/sort-rank", sort_body)
            self.assertEqual(int(code), 200)
            quarantined = res["quarantine"]["quarantined_pair_keys"]
            self.assertEqual(len(quarantined), 1)
            extreme_key = quarantined[0]
            self.assertEqual(len(res["dispatch_list"]), 9)

            code_s, status = router.handle_request("GET", "/api/v1/quarantine/status")
            self.assertEqual(int(code_s), 200)
            self.assertEqual(status["quarantined_count"], 1)

            release_body = json.dumps(
                {
                    "pair_key": extreme_key,
                    "idempotency_key": "http-rel-1",
                    "expected_lock_rev": 0,
                    "evidence": {"recalibrated_load_kg": 1005.0, "ticket": "TKT-1"},
                }
            ).encode("utf-8")
            code_r, release = router.handle_request("POST", "/api/v1/quarantine/release", release_body)
            self.assertEqual(int(code_r), 200)
            self.assertEqual(release["state"], STATE_RELEASED)

            # Idempotent replay over HTTP returns the same stored receipt.
            code_r2, replay = router.handle_request("POST", "/api/v1/quarantine/release", release_body)
            self.assertEqual(int(code_r2), 200)
            self.assertTrue(replay["replayed"])

            # Missing evidence is rejected with a 400-class validation error.
            bad_body = json.dumps({"pair_key": extreme_key, "idempotency_key": "x"}).encode("utf-8")
            code_bad, _ = router.handle_request("POST", "/api/v1/quarantine/release", bad_body)
            self.assertEqual(int(code_bad), 400)
        finally:
            coord.close()

    def test_release_unknown_pair_returns_422(self) -> None:
        coord = BackhaulSortCoordinator(":memory:")
        try:
            router = ApiDispatchRouter(coord)
            body = json.dumps(
                {"pair_key": "ghost:key", "idempotency_key": "g1", "evidence": {"v": 1}}
            ).encode("utf-8")
            code, _ = router.handle_request("POST", "/api/v1/quarantine/release", body)
            self.assertEqual(int(code), 422)
        finally:
            coord.close()


if __name__ == "__main__":
    unittest.main()
