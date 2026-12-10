"""Unit tests for the event-sourced quarantine ledger, release idempotency, and replay."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from freshline_backhaul_sort.hub_reefer_feed import ReeferSlotRecord
from freshline_backhaul_sort.load_outlier_quarantine import (
    STATE_QUARANTINED,
    STATE_REJECTED,
    STATE_RELEASED,
    LoadOutlierQuarantineLedger,
    QuarantineIdempotencyConflict,
    QuarantineLockConflict,
    QuarantineStateError,
    triage_records,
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


def _triage_with_outlier() -> tuple:
    recs = [_rec(i, load_kg=1000.0 + i) for i in range(8)]
    recs.append(_rec(8, load_kg=9000.0))
    report = triage_records(recs)
    return recs, report


class TestQuarantineLedger(unittest.TestCase):
    def test_wal_mode_on_file_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "quarantine.sqlite3"
            ledger = LoadOutlierQuarantineLedger(db)
            try:
                self.assertEqual(ledger.journal_mode, "wal")
                self.assertEqual(ledger.current_lock_rev(), 0)
            finally:
                ledger.close()

    def test_triage_events_persist_quarantined_and_cleared_states(self) -> None:
        ledger = LoadOutlierQuarantineLedger(":memory:")
        try:
            _, report = _triage_with_outlier()
            ledger.record_triage(report)
            summary = ledger.status_summary()
            self.assertEqual(summary.quarantined_count, 1)
            self.assertEqual(summary.cleared_count, 8)
            self.assertEqual(summary.event_count, 9)
            # Triage events must not advance the optimistic lock.
            self.assertEqual(summary.lock_rev, 0)
            outlier_key = report.quarantined_keys[0]
            self.assertEqual(ledger.state_of(outlier_key), STATE_QUARANTINED)
        finally:
            ledger.close()

    def test_release_with_evidence_recorded_exactly_once_and_idempotent(self) -> None:
        ledger = LoadOutlierQuarantineLedger(":memory:")
        try:
            _, report = _triage_with_outlier()
            ledger.record_triage(report)
            key = report.quarantined_keys[0]
            evidence = {"recalibrated_load_kg": 1010.0, "scale_ticket": "TKT-1", "inspector": "I-7"}

            first = ledger.release_with_evidence(key, evidence, idempotency_key="rel-1")
            self.assertFalse(first.replayed)
            self.assertEqual(first.state, STATE_RELEASED)
            self.assertEqual(first.lock_rev, 1)

            # Replaying the same release returns the stored receipt, no second event.
            replay = ledger.release_with_evidence(key, evidence, idempotency_key="rel-1")
            self.assertTrue(replay.replayed)
            self.assertEqual(replay.event_seq, first.event_seq)
            self.assertEqual(replay.lock_rev, 1)
            summary = ledger.status_summary()
            self.assertEqual(summary.release_event_count, 1)
            self.assertEqual(summary.released_count, 1)
        finally:
            ledger.close()

    def test_release_idempotency_key_with_mutated_payload_conflicts(self) -> None:
        ledger = LoadOutlierQuarantineLedger(":memory:")
        try:
            _, report = _triage_with_outlier()
            ledger.record_triage(report)
            key = report.quarantined_keys[0]
            ledger.release_with_evidence(key, {"v": 1}, idempotency_key="rel-x")
            with self.assertRaises(QuarantineIdempotencyConflict):
                ledger.release_with_evidence(key, {"v": 2}, idempotency_key="rel-x")
        finally:
            ledger.close()

    def test_terminal_state_rejects_second_supplement_transition(self) -> None:
        ledger = LoadOutlierQuarantineLedger(":memory:")
        try:
            _, report = _triage_with_outlier()
            ledger.record_triage(report)
            key = report.quarantined_keys[0]
            ledger.release_with_evidence(key, {"v": 1}, idempotency_key="rel-a")
            with self.assertRaises(QuarantineStateError):
                ledger.release_with_evidence(key, {"v": 9}, idempotency_key="rel-b")
            with self.assertRaises(QuarantineStateError):
                ledger.reject_with_evidence(key, {"v": 9}, idempotency_key="rel-c")
        finally:
            ledger.close()

    def test_reject_confirms_bad_reading_and_keeps_slot_blocked(self) -> None:
        ledger = LoadOutlierQuarantineLedger(":memory:")
        try:
            _, report = _triage_with_outlier()
            ledger.record_triage(report)
            key = report.quarantined_keys[0]
            outcome = ledger.reject_with_evidence(key, {"sensor_fault": True}, idempotency_key="rej-1")
            self.assertEqual(outcome.state, STATE_REJECTED)
            self.assertEqual(ledger.state_of(key), STATE_REJECTED)
        finally:
            ledger.close()

    def test_release_requires_optimistic_lock_match(self) -> None:
        ledger = LoadOutlierQuarantineLedger(":memory:")
        try:
            _, report = _triage_with_outlier()
            ledger.record_triage(report)
            key = report.quarantined_keys[0]
            with self.assertRaises(QuarantineLockConflict):
                ledger.release_with_evidence(key, {"v": 1}, idempotency_key="rel-lock", expected_lock_rev=99)
        finally:
            ledger.close()

    def test_re_triaging_does_not_overwrite_released_state(self) -> None:
        ledger = LoadOutlierQuarantineLedger(":memory:")
        try:
            _, report = _triage_with_outlier()
            ledger.record_triage(report)
            key = report.quarantined_keys[0]
            ledger.release_with_evidence(key, {"v": 1}, idempotency_key="rel-persist")
            # A second triage pass over the same data must not re-quarantine.
            ledger.record_triage(report, idempotency_prefix="triage:rerun")
            self.assertEqual(ledger.state_of(key), STATE_RELEASED)
            self.assertEqual(ledger.status_summary().released_count, 1)
        finally:
            ledger.close()

    def test_event_log_replay_reconstructs_identical_state_and_lock(self) -> None:
        ledger = LoadOutlierQuarantineLedger(":memory:")
        try:
            _, report = _triage_with_outlier()
            ledger.record_triage(report)
            key = report.quarantined_keys[0]
            ledger.release_with_evidence(key, {"v": 1}, idempotency_key="rel-replay")
            live = ledger.snapshot_states()
            replayed = ledger.replay_state()
            self.assertEqual(live, replayed)
            events = ledger.list_events()
            self.assertEqual(events[-1].to_state, STATE_RELEASED)
            self.assertEqual(events[-1].from_state, STATE_QUARANTINED)
        finally:
            ledger.close()

    def test_replay_into_fresh_ledger_matches_original_event_stream(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_a = Path(tmp) / "a.sqlite3"
            ledger_a = LoadOutlierQuarantineLedger(db_a)
            _, report = _triage_with_outlier()
            ledger_a.record_triage(report)
            key = report.quarantined_keys[0]
            ledger_a.release_with_evidence(key, {"v": 1}, idempotency_key="rel-migrate")
            original_events = [e.to_dict() for e in ledger_a.list_events()]
            ledger_a.close()

            # Rebuild state by replaying the persisted event stream into a fresh ledger.
            ledger_b = LoadOutlierQuarantineLedger(":memory:")
            try:
                for event_dict in original_events:
                    ledger_b._append_event(
                        event_type=event_dict["event_type"],
                        pair_key=event_dict["pair_key"],
                        from_state=event_dict["from_state"],
                        to_state=event_dict["to_state"],
                        reason_code=event_dict["reason_code"],
                        evidence_digest=event_dict["evidence_digest"],
                        idempotency_key=event_dict["idempotency_key"],
                        payload_hash=event_dict["payload_hash"],
                        advance_lock=event_dict["event_type"] in ("RELEASE", "REJECT"),
                    )
                self.assertEqual(ledger_b.snapshot_states(), ledger_b.replay_state())
                self.assertEqual(ledger_b.state_of(key), STATE_RELEASED)
                self.assertEqual(ledger_b.current_lock_rev(), 1)
            finally:
                ledger_b.close()

    def test_reconcile_flags_blocked_slot_still_on_dispatch_list(self) -> None:
        ledger = LoadOutlierQuarantineLedger(":memory:")
        try:
            _, report = _triage_with_outlier()
            ledger.record_triage(report)
            blocked_key = report.quarantined_keys[0]
            good = report_reconcile_helper(report)
            # Consistent: blocked slot absent from dispatch.
            ok_report = ledger.reconcile_dispatch_list(good)
            self.assertTrue(ok_report.consistent)
            self.assertEqual(ok_report.quarantined_undispatched, (blocked_key,))
            # Inconsistent: blocked slot leaked onto the dispatch list.
            bad_report = ledger.reconcile_dispatch_list(good + [blocked_key])
            self.assertFalse(bad_report.consistent)
            self.assertEqual(bad_report.blocked_still_dispatched, (blocked_key,))
        finally:
            ledger.close()

    def test_reconcile_flags_released_slot_missing_from_dispatch(self) -> None:
        ledger = LoadOutlierQuarantineLedger(":memory:")
        try:
            _, report = _triage_with_outlier()
            ledger.record_triage(report)
            key = report.quarantined_keys[0]
            ledger.release_with_evidence(key, {"v": 1}, idempotency_key="rel-rec")
            good = report_reconcile_helper(report)
            result = ledger.reconcile_dispatch_list(good)
            self.assertFalse(result.consistent)
            self.assertEqual(result.released_undispatched, (key,))
            # Once the released slot is dispatched, reconciliation is consistent.
            fixed = ledger.reconcile_dispatch_list(good + [key])
            self.assertTrue(fixed.consistent)
        finally:
            ledger.close()

    def test_release_on_untracked_pair_raises(self) -> None:
        ledger = LoadOutlierQuarantineLedger(":memory:")
        try:
            with self.assertRaises(QuarantineStateError):
                ledger.release_with_evidence("unknown:key", {"v": 1}, idempotency_key="rel-ghost")
        finally:
            ledger.close()


def report_reconcile_helper(report) -> list[str]:
    return list(report.cleared_keys)


if __name__ == "__main__":
    unittest.main()
