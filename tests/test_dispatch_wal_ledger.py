"""Unit tests for dispatch_wal_ledger SQLite WAL persistence, locking, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from freshline_backhaul_sort.coldlane_prior_step.contracts import ColdLanePriorState
from freshline_backhaul_sort.dispatch_wal_ledger import (
    DispatchWalLedger,
    IdempotencyConflictError,
    OptimisticLockConflict,
    ShardCommitRequest,
    compute_payload_hash,
)
from freshline_backhaul_sort.spoilage_bias_gate.contracts import StaleCalibrationFenceError


def _make_req(
    idem_key: str,
    shard_id: str,
    lock_rev: int,
    cal_ver: int,
    epoch: int,
    bias_val: float,
) -> tuple[ShardCommitRequest, ColdLanePriorState]:
    delta = {"shard_id": shard_id, "bias": bias_val}
    req = ShardCommitRequest(
        idempotency_key=idem_key,
        shard_id=shard_id,
        expected_lock_rev=lock_rev,
        calibration_version=cal_ver,
        epoch_fence=epoch,
        payload_hash=compute_payload_hash(delta),
        delta_payload=delta,
    )
    next_state = ColdLanePriorState(
        calibration_version=cal_ver + 1,
        epoch_fence=epoch,
        step_count=cal_ver,
        lane_biases={"LN-01": bias_val},
        lane_counts={"LN-01": 5 * cal_ver},
        lane_grad_norms={"LN-01": 0.1},
    )
    return req, next_state


class TestDispatchWalLedger(unittest.TestCase):
    def test_wal_journal_mode_enabled_on_file_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "wal_test.sqlite3"
            ledger = DispatchWalLedger(db_path)
            try:
                summary = ledger.status_summary()
                self.assertEqual(summary.journal_mode, "wal")
                self.assertEqual(summary.active_version, 1)
                self.assertEqual(summary.lock_rev, 1)
            finally:
                ledger.close()

    def test_optimistic_lock_conflict_rejects_stale_revision_without_mutation(self) -> None:
        ledger = DispatchWalLedger(":memory:")
        try:
            req1, st1 = _make_req("k1", "sh-1", lock_rev=1, cal_ver=1, epoch=1, bias_val=0.15)
            out1 = ledger.commit_prior_update(req1, st1)
            self.assertEqual(out1.lock_rev, 2)

            stale_req, stale_st = _make_req("k2", "sh-2", lock_rev=1, cal_ver=2, epoch=1, bias_val=0.30)
            with self.assertRaises(OptimisticLockConflict):
                ledger.commit_prior_update(stale_req, stale_st)

            snap, lock_rev, _ = ledger.current_snapshot()
            self.assertEqual(lock_rev, 2)
            self.assertAlmostEqual(snap.lane_biases["LN-01"], 0.15, places=12)
        finally:
            ledger.close()

    def test_idempotency_key_replay_returns_stored_receipt_without_double_apply(self) -> None:
        ledger = DispatchWalLedger(":memory:")
        try:
            req1, st1 = _make_req("idem-100", "sh-1", lock_rev=1, cal_ver=1, epoch=1, bias_val=0.22)
            first = ledger.commit_prior_update(req1, st1)
            self.assertFalse(first.replayed)

            replay = ledger.commit_prior_update(req1, st1)
            self.assertTrue(replay.replayed)
            self.assertEqual(replay.version_id, first.version_id)
            self.assertEqual(replay.lock_rev, first.lock_rev)
        finally:
            ledger.close()

    def test_idempotency_key_with_mutated_payload_raises_conflict(self) -> None:
        ledger = DispatchWalLedger(":memory:")
        try:
            req1, st1 = _make_req("idem-200", "sh-1", lock_rev=1, cal_ver=1, epoch=1, bias_val=0.20)
            ledger.commit_prior_update(req1, st1)
            req_diff, st_diff = _make_req("idem-200", "sh-1", lock_rev=2, cal_ver=2, epoch=1, bias_val=0.99)
            with self.assertRaises(IdempotencyConflictError):
                ledger.commit_prior_update(req_diff, st_diff)
        finally:
            ledger.close()

    def test_rollback_restores_prior_snapshot_and_isolates_rolled_back_shards(self) -> None:
        ledger = DispatchWalLedger(":memory:")
        try:
            req1, st1 = _make_req("k-v2", "sh-v2", lock_rev=1, cal_ver=1, epoch=1, bias_val=0.25)
            o1 = ledger.commit_prior_update(req1, st1)
            req2, st2 = _make_req("k-v3", "sh-v3", lock_rev=o1.lock_rev, cal_ver=o1.version_id, epoch=1, bias_val=0.75)
            o2 = ledger.commit_prior_update(req2, st2)

            rb = ledger.rollback_to_version(target_version_id=o1.version_id, expected_lock_rev=o2.lock_rev)
            self.assertEqual(rb.restored_version_id, o1.version_id)
            self.assertIn(o2.version_id, rb.rolled_back_versions)
            self.assertIn("sh-v3", rb.retracted_shard_ids)
            self.assertAlmostEqual(rb.restored_state.lane_biases["LN-01"], 0.25, places=12)

            _, _, retracted_vers = ledger.current_snapshot()
            self.assertIn(o2.version_id, retracted_vers)

            # Re-submitting the retracted shard or old epoch must be blocked
            late_req, late_st = _make_req(
                "k-late", "sh-v3", lock_rev=rb.new_lock_rev, cal_ver=o1.version_id, epoch=rb.new_epoch_fence, bias_val=0.9
            )
            with self.assertRaises(StaleCalibrationFenceError):
                ledger.commit_prior_update(late_req, late_st)
        finally:
            ledger.close()

    def test_late_shard_retraction_marks_shard_blocked(self) -> None:
        ledger = DispatchWalLedger(":memory:")
        try:
            new_lock = ledger.retract_late_shard("sh-bad-99", expected_lock_rev=1, reason="corrupt_sensor")
            self.assertEqual(new_lock, 2)
            req, st = _make_req("k-99", "sh-bad-99", lock_rev=2, cal_ver=1, epoch=1, bias_val=0.1)
            with self.assertRaises(StaleCalibrationFenceError):
                ledger.commit_prior_update(req, st)
        finally:
            ledger.close()

    def test_rollback_requires_matching_optimistic_lock_rev(self) -> None:
        ledger = DispatchWalLedger(":memory:")
        try:
            req1, st1 = _make_req("k1", "sh-1", lock_rev=1, cal_ver=1, epoch=1, bias_val=0.12)
            ledger.commit_prior_update(req1, st1)
            with self.assertRaises(OptimisticLockConflict):
                ledger.rollback_to_version(target_version_id=1, expected_lock_rev=99)
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()
