"""Contracts for SQLite WAL dispatch correction commits, locks, and version rollbacks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from freshline_backhaul_sort.coldlane_prior_step.contracts import ColdLanePriorState


class OptimisticLockConflict(RuntimeError):
    """Raised when expected_lock_rev does not match the current WAL ledger head."""


class IdempotencyConflictError(ValueError):
    """Raised when an idempotency_key is reused with a different payload digest."""


@dataclass(frozen=True)
class ShardCommitRequest:
    """Atomic commit request binding a shard update to lock and version fences."""

    idempotency_key: str
    shard_id: str
    expected_lock_rev: int
    calibration_version: int
    epoch_fence: int
    payload_hash: str
    delta_payload: dict[str, Any]


@dataclass(frozen=True)
class CommitOutcome:
    """Receipt returned after an idempotent or fresh WAL ledger commit."""

    committed: bool
    replayed: bool
    version_id: int
    lock_rev: int
    epoch_fence: int
    shard_id: str
    idempotency_key: str
    active_state: ColdLanePriorState

    def to_dict(self) -> dict[str, Any]:
        return {
            "committed": self.committed,
            "replayed": self.replayed,
            "version_id": self.version_id,
            "lock_rev": self.lock_rev,
            "epoch_fence": self.epoch_fence,
            "shard_id": self.shard_id,
            "idempotency_key": self.idempotency_key,
            "active_state": self.active_state.to_dict(),
        }


@dataclass(frozen=True)
class RollbackOutcome:
    """Result of rolling back cold-lane prior calibration and isolating stale shards."""

    restored_version_id: int
    new_lock_rev: int
    new_epoch_fence: int
    rolled_back_versions: tuple[int, ...]
    retracted_shard_ids: tuple[str, ...]
    restored_state: ColdLanePriorState

    def to_dict(self) -> dict[str, Any]:
        return {
            "restored_version_id": self.restored_version_id,
            "new_lock_rev": self.new_lock_rev,
            "new_epoch_fence": self.new_epoch_fence,
            "rolled_back_versions": list(self.rolled_back_versions),
            "retracted_shard_ids": list(self.retracted_shard_ids),
            "restored_state": self.restored_state.to_dict(),
        }


@dataclass(frozen=True)
class LedgerStatusSummary:
    """Diagnostic summary of the SQLite WAL ledger state."""

    journal_mode: str
    active_version: int
    lock_rev: int
    epoch_fence: int
    committed_shard_count: int
    retracted_shard_count: int
    rolled_back_versions: tuple[int, ...]
    active_state: ColdLanePriorState

    def to_dict(self) -> dict[str, Any]:
        return {
            "journal_mode": self.journal_mode,
            "active_version": self.active_version,
            "lock_rev": self.lock_rev,
            "epoch_fence": self.epoch_fence,
            "committed_shard_count": self.committed_shard_count,
            "retracted_shard_count": self.retracted_shard_count,
            "rolled_back_versions": list(self.rolled_back_versions),
            "active_state": self.active_state.to_dict(),
        }
