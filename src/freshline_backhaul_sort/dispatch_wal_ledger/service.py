"""SQLite WAL ledger enforcing optimistic concurrency, idempotency, and version rollback."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

from freshline_backhaul_sort.coldlane_prior_step.contracts import ColdLanePriorState
from freshline_backhaul_sort.spoilage_bias_gate.contracts import StaleCalibrationFenceError

from .contracts import (
    CommitOutcome,
    IdempotencyConflictError,
    LedgerStatusSummary,
    OptimisticLockConflict,
    RollbackOutcome,
    ShardCommitRequest,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_payload_hash(payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest for idempotency verification."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class DispatchWalLedger:
    """Durable SQLite WAL ledger for cold-lane calibration commits and rollbacks."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_target = str(db_path)
        if self._db_target != ":memory:":
            Path(self._db_target).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            self._db_target, isolation_level=None, check_same_thread=False, timeout=5.0
        )
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._configure_pragmas()
        self.initialize()

    def _configure_pragmas(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        return str(row[0]).lower() if row else "unknown"

    def close(self) -> None:
        self._conn.close()

    def initialize(self) -> None:
        """Create schema tables and seed baseline calibration version 1 if empty."""
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS ledger_head (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                active_version INTEGER NOT NULL,
                lock_rev INTEGER NOT NULL,
                epoch_fence INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS calibration_versions (
                version_id INTEGER PRIMARY KEY,
                epoch_fence INTEGER NOT NULL,
                status TEXT NOT NULL,
                prior_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                parent_version_id INTEGER
            );
            CREATE TABLE IF NOT EXISTS shard_commits (
                idempotency_key TEXT PRIMARY KEY,
                version_id INTEGER NOT NULL,
                next_version_id INTEGER NOT NULL,
                shard_id TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                delta_json TEXT NOT NULL,
                status TEXT NOT NULL,
                committed_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS retracted_shards (
                shard_id TEXT PRIMARY KEY,
                version_id INTEGER NOT NULL,
                reason TEXT NOT NULL,
                retracted_at TEXT NOT NULL
            );
            """
        )
        if self._conn.execute("SELECT id FROM ledger_head WHERE id = 1").fetchone() is None:
            initial = ColdLanePriorState.initial(calibration_version=1, epoch_fence=1)
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("INSERT INTO ledger_head(id, active_version, lock_rev, epoch_fence) VALUES (1, 1, 1, 1)")
                self._conn.execute(
                    "INSERT INTO calibration_versions(version_id, epoch_fence, status, prior_json, created_at, parent_version_id) VALUES (?, ?, 'ACTIVE', ?, ?, NULL)",
                    (1, 1, json.dumps(initial.to_dict(), sort_keys=True), _utc_now_iso()),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def current_snapshot(self) -> tuple[ColdLanePriorState, int, set[int]]:
        """Return active ColdLanePriorState, lock_rev, and retracted version IDs."""
        head = self._conn.execute("SELECT active_version, lock_rev, epoch_fence FROM ledger_head WHERE id = 1").fetchone()
        assert head is not None
        ver_row = self._conn.execute("SELECT prior_json FROM calibration_versions WHERE version_id = ?", (int(head["active_version"]),)).fetchone()
        assert ver_row is not None
        state = ColdLanePriorState.from_dict(json.loads(str(ver_row["prior_json"])))
        if state.epoch_fence != int(head["epoch_fence"]):
            state = ColdLanePriorState(
                calibration_version=state.calibration_version,
                epoch_fence=int(head["epoch_fence"]),
                step_count=state.step_count,
                lane_biases=state.lane_biases,
                lane_counts=state.lane_counts,
                lane_grad_norms=state.lane_grad_norms,
            )
        retracted = {int(r["version_id"]) for r in self._conn.execute("SELECT version_id FROM calibration_versions WHERE status = 'ROLLED_BACK'").fetchall()}
        return state, int(head["lock_rev"]), retracted

    def lookup_idempotency(self, idempotency_key: str, payload_hash: str) -> CommitOutcome | None:
        """Return stored CommitOutcome if idempotency_key was previously committed with matching hash."""
        existing = self._conn.execute(
            "SELECT next_version_id, shard_id, payload_hash FROM shard_commits WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if existing is None:
            return None
        if str(existing["payload_hash"]) != payload_hash:
            raise IdempotencyConflictError(f"idempotency_key={idempotency_key} reused with mismatched payload")
        head = self._conn.execute("SELECT lock_rev, epoch_fence FROM ledger_head WHERE id = 1").fetchone()
        stored_ver = int(existing["next_version_id"])
        ver_row = self._conn.execute("SELECT prior_json FROM calibration_versions WHERE version_id = ?", (stored_ver,)).fetchone()
        snap = ColdLanePriorState.from_dict(json.loads(str(ver_row["prior_json"])))
        return CommitOutcome(
            committed=True,
            replayed=True,
            version_id=stored_ver,
            lock_rev=int(head["lock_rev"]),
            epoch_fence=int(head["epoch_fence"]),
            shard_id=str(existing["shard_id"]),
            idempotency_key=idempotency_key,
            active_state=snap,
        )

    def commit_prior_update(self, request: ShardCommitRequest, updated_state: ColdLanePriorState) -> CommitOutcome:
        """Atomically commit a cold-lane prior update with idempotency and lock checks."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            replayed = self.lookup_idempotency(request.idempotency_key, request.payload_hash)
            if replayed is not None:
                self._conn.execute("COMMIT")
                return replayed

            head = self._conn.execute("SELECT active_version, lock_rev, epoch_fence FROM ledger_head WHERE id = 1").fetchone()
            assert head is not None
            cur_ver, cur_lock, cur_epoch = int(head["active_version"]), int(head["lock_rev"]), int(head["epoch_fence"])
            if request.expected_lock_rev != cur_lock:
                raise OptimisticLockConflict(f"expected_lock_rev={request.expected_lock_rev} != current lock_rev={cur_lock}")
            if request.calibration_version != cur_ver or request.epoch_fence != cur_epoch:
                raise StaleCalibrationFenceError(f"commit fence ({request.calibration_version}, {request.epoch_fence}) != active ({cur_ver}, {cur_epoch})")
            if self._conn.execute("SELECT shard_id FROM retracted_shards WHERE shard_id = ?", (request.shard_id,)).fetchone() is not None:
                raise StaleCalibrationFenceError(f"shard_id={request.shard_id} was retracted and cannot be committed")

            max_row = self._conn.execute("SELECT COALESCE(MAX(version_id), 1) AS mv FROM calibration_versions").fetchone()
            next_version = max(int(max_row["mv"]) + 1, updated_state.calibration_version)
            persisted_state = ColdLanePriorState(
                calibration_version=next_version,
                epoch_fence=cur_epoch,
                step_count=updated_state.step_count,
                lane_biases=dict(updated_state.lane_biases),
                lane_counts=dict(updated_state.lane_counts),
                lane_grad_norms=dict(updated_state.lane_grad_norms),
            )
            next_lock, now = cur_lock + 1, _utc_now_iso()
            self._conn.execute("UPDATE calibration_versions SET status = 'SUPERSEDED' WHERE version_id = ?", (cur_ver,))
            self._conn.execute(
                "INSERT INTO calibration_versions(version_id, epoch_fence, status, prior_json, created_at, parent_version_id) VALUES (?, ?, 'ACTIVE', ?, ?, ?)",
                (next_version, cur_epoch, json.dumps(persisted_state.to_dict(), sort_keys=True), now, cur_ver),
            )
            self._conn.execute(
                "INSERT INTO shard_commits(idempotency_key, version_id, next_version_id, shard_id, payload_hash, delta_json, status, committed_at) VALUES (?, ?, ?, ?, ?, ?, 'COMMITTED', ?)",
                (request.idempotency_key, cur_ver, next_version, request.shard_id, request.payload_hash, json.dumps(request.delta_payload, sort_keys=True), now),
            )
            self._conn.execute("UPDATE ledger_head SET active_version = ?, lock_rev = ? WHERE id = 1", (next_version, next_lock))
            self._conn.execute("COMMIT")
            return CommitOutcome(
                committed=True,
                replayed=False,
                version_id=next_version,
                lock_rev=next_lock,
                epoch_fence=cur_epoch,
                shard_id=request.shard_id,
                idempotency_key=request.idempotency_key,
                active_state=persisted_state,
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def rollback_to_version(self, target_version_id: int, expected_lock_rev: int, reason: str = "operator_rollback") -> RollbackOutcome:
        """Roll back prior state to target_version_id and fence out intermediate shards."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            head = self._conn.execute("SELECT active_version, lock_rev, epoch_fence FROM ledger_head WHERE id = 1").fetchone()
            assert head is not None
            cur_lock, cur_epoch = int(head["lock_rev"]), int(head["epoch_fence"])
            if expected_lock_rev != cur_lock:
                raise OptimisticLockConflict(f"expected_lock_rev={expected_lock_rev} != current lock_rev={cur_lock}")

            target_row = self._conn.execute("SELECT version_id, status, prior_json FROM calibration_versions WHERE version_id = ?", (target_version_id,)).fetchone()
            if target_row is None or str(target_row["status"]) == "ROLLED_BACK":
                raise StaleCalibrationFenceError(f"cannot rollback to unavailable or rolled-back version {target_version_id}")

            now = _utc_now_iso()
            rolled_back_versions = tuple(
                int(r["version_id"])
                for r in self._conn.execute("SELECT version_id FROM calibration_versions WHERE version_id > ? AND status != 'ROLLED_BACK' ORDER BY version_id", (target_version_id,)).fetchall()
            )
            retracted_shards: list[str] = []
            for srow in self._conn.execute("SELECT shard_id, next_version_id FROM shard_commits WHERE next_version_id > ? AND status = 'COMMITTED'", (target_version_id,)).fetchall():
                sid = str(srow["shard_id"])
                retracted_shards.append(sid)
                self._conn.execute(
                    "INSERT OR REPLACE INTO retracted_shards(shard_id, version_id, reason, retracted_at) VALUES (?, ?, ?, ?)",
                    (sid, int(srow["next_version_id"]), reason, now),
                )
            if rolled_back_versions:
                self._conn.execute("UPDATE calibration_versions SET status = 'ROLLED_BACK' WHERE version_id > ?", (target_version_id,))
                self._conn.execute("UPDATE shard_commits SET status = 'RETRACTED' WHERE next_version_id > ?", (target_version_id,))

            new_epoch, new_lock = cur_epoch + 1, cur_lock + 1
            base_state = ColdLanePriorState.from_dict(json.loads(str(target_row["prior_json"])))
            restored_state = ColdLanePriorState(
                calibration_version=target_version_id,
                epoch_fence=new_epoch,
                step_count=base_state.step_count,
                lane_biases=dict(base_state.lane_biases),
                lane_counts=dict(base_state.lane_counts),
                lane_grad_norms=dict(base_state.lane_grad_norms),
            )
            self._conn.execute(
                "UPDATE calibration_versions SET status = 'ACTIVE', epoch_fence = ?, prior_json = ? WHERE version_id = ?",
                (new_epoch, json.dumps(restored_state.to_dict(), sort_keys=True), target_version_id),
            )
            self._conn.execute(
                "UPDATE ledger_head SET active_version = ?, lock_rev = ?, epoch_fence = ? WHERE id = 1",
                (target_version_id, new_lock, new_epoch),
            )
            self._conn.execute("COMMIT")
            return RollbackOutcome(
                restored_version_id=target_version_id,
                new_lock_rev=new_lock,
                new_epoch_fence=new_epoch,
                rolled_back_versions=rolled_back_versions,
                retracted_shard_ids=tuple(sorted(retracted_shards)),
                restored_state=restored_state,
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def retract_late_shard(self, shard_id: str, expected_lock_rev: int, reason: str = "late_shard_retraction") -> int:
        """Record a late shard retraction and advance optimistic lock revision."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            head = self._conn.execute("SELECT active_version, lock_rev FROM ledger_head WHERE id = 1").fetchone()
            assert head is not None
            cur_lock = int(head["lock_rev"])
            if expected_lock_rev != cur_lock:
                raise OptimisticLockConflict(f"expected_lock_rev={expected_lock_rev} != current lock_rev={cur_lock}")
            self._conn.execute(
                "INSERT OR REPLACE INTO retracted_shards(shard_id, version_id, reason, retracted_at) VALUES (?, ?, ?, ?)",
                (shard_id, int(head["active_version"]), reason, _utc_now_iso()),
            )
            self._conn.execute("UPDATE shard_commits SET status = 'RETRACTED' WHERE shard_id = ?", (shard_id,))
            next_lock = cur_lock + 1
            self._conn.execute("UPDATE ledger_head SET lock_rev = ? WHERE id = 1", (next_lock,))
            self._conn.execute("COMMIT")
            return next_lock
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def status_summary(self) -> LedgerStatusSummary:
        """Return current WAL ledger diagnostics and active calibration snapshot."""
        state, lock_rev, retracted_vers = self.current_snapshot()
        committed_cnt = int(self._conn.execute("SELECT COUNT(*) FROM shard_commits WHERE status = 'COMMITTED'").fetchone()[0])
        retracted_cnt = int(self._conn.execute("SELECT COUNT(*) FROM retracted_shards").fetchone()[0])
        return LedgerStatusSummary(
            journal_mode=self._journal_mode,
            active_version=state.calibration_version,
            lock_rev=lock_rev,
            epoch_fence=state.epoch_fence,
            committed_shard_count=committed_cnt,
            retracted_shard_count=retracted_cnt,
            rolled_back_versions=tuple(sorted(retracted_vers)),
            active_state=state,
        )
