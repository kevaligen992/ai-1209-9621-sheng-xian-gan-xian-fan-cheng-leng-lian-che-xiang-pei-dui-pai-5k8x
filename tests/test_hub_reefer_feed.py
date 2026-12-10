"""Unit tests for hub_reefer_feed candidate intake, fencing, and slicing."""

from __future__ import annotations

import math
import unittest

from freshline_backhaul_sort.hub_reefer_feed import (
    DispatchWindowSpec,
    FeedFenceError,
    ReeferSlotRecord,
    canonicalize_candidates,
    ingest_hub_candidates,
    is_slot_masked,
    slice_batches,
)


def _make_record(**overrides: object) -> ReeferSlotRecord:
    base: dict[str, object] = {
        "hub_code": "SH-EAST-01",
        "lane_id": "SH-WH-CHILL",
        "reefer_id": "RF-101",
        "cargo_id": "CG-001",
        "slot_index": 0,
        "dispatch_epoch_s": 1_760_003_600,
        "telemetry_ts": 1_759_999_800,
        "temp_c": 2.4,
        "target_temp_c": 2.0,
        "load_kg": 1500.0,
        "distance_km": 680.0,
        "base_affinity": 0.82,
        "empty_pallet": False,
        "slot_mask": 1,
        "excursion_dwell_min": 1.5,
    }
    base.update(overrides)
    return ReeferSlotRecord(**base)  # type: ignore[arg-type]


class TestHubReeferFeed(unittest.TestCase):
    def test_future_telemetry_rejected_by_strict_cutoff_fence(self) -> None:
        window = DispatchWindowSpec(cutoff_ts=1_760_000_000, reject_future_records=True)
        future_rec = _make_record(telemetry_ts=1_760_000_001)
        with self.assertRaises(FeedFenceError):
            ingest_hub_candidates([future_rec], window)

    def test_future_telemetry_quarantined_when_soft_fence(self) -> None:
        window = DispatchWindowSpec(cutoff_ts=1_760_000_000, reject_future_records=False)
        valid_rec = _make_record(cargo_id="CG-OK", telemetry_ts=1_759_999_900)
        future_rec = _make_record(cargo_id="CG-LATE", telemetry_ts=1_760_000_050)
        summary = ingest_hub_candidates([future_rec, valid_rec], window)
        self.assertEqual(summary.active_count, 1)
        self.assertEqual(len(summary.fenced_future_ids), 1)
        self.assertIn("CG-LATE", summary.fenced_future_ids[0])

    def test_empty_pallet_and_missing_sentinel_sanitized_to_zero(self) -> None:
        window = DispatchWindowSpec(cutoff_ts=1_760_000_000)
        empty_rec = _make_record(cargo_id="CG-EMP", empty_pallet=True, temp_c=38.0, load_kg=9999.0)
        sentinel_rec = _make_record(cargo_id="CG-SEN", temp_c=-999.0, slot_index=1)
        nan_rec = _make_record(cargo_id="CG-NAN", load_kg=math.nan, slot_index=2)
        summary = ingest_hub_candidates([empty_rec, sentinel_rec, nan_rec], window)
        self.assertEqual(summary.active_count, 0)
        self.assertEqual(summary.masked_empty_count, 3)
        for rec in summary.accepted_records:
            self.assertEqual(rec.slot_mask, 0)
            self.assertEqual(rec.temp_c, 0.0)
            self.assertEqual(rec.load_kg, 0.0)
            self.assertEqual(rec.base_affinity, 0.0)

    def test_canonicalize_orders_deterministically_and_dedups(self) -> None:
        r1 = _make_record(hub_code="WH-02", cargo_id="CG-B", telemetry_ts=1_759_999_500, temp_c=3.1)
        r2 = _make_record(hub_code="SH-01", cargo_id="CG-A", telemetry_ts=1_759_999_600)
        r1_newer = _make_record(hub_code="WH-02", cargo_id="CG-B", telemetry_ts=1_759_999_700, temp_c=2.2)
        ordered = canonicalize_candidates([r1, r2, r1_newer])
        self.assertEqual(len(ordered), 2)
        self.assertEqual(ordered[0].hub_code, "SH-01")
        self.assertAlmostEqual(ordered[1].temp_c, 2.2)

    def test_slice_batches_preserves_canonical_order_across_sizes(self) -> None:
        recs = [_make_record(cargo_id=f"CG-{i:03d}", slot_index=i) for i in range(7)]
        batches = slice_batches(list(reversed(recs)), batch_size=3)
        self.assertEqual(len(batches), 3)
        flattened = [r.cargo_id for b in batches for r in b.records]
        self.assertEqual(flattened, [f"CG-{i:03d}" for i in range(7)])

    def test_is_slot_masked_flags_invalid_load_or_temp(self) -> None:
        self.assertTrue(is_slot_masked(_make_record(load_kg=0.0)))
        self.assertTrue(is_slot_masked(_make_record(temp_c=-85.0)))
        self.assertFalse(is_slot_masked(_make_record()))


if __name__ == "__main__":
    unittest.main()
