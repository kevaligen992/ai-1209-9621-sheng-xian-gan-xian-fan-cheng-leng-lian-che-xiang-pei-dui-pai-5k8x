"""Contracts for load/distance outlier triage, quarantine ledger, and evidence release."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


# ---------------------------------------------------------------------------
# Domain errors
# ---------------------------------------------------------------------------
class QuarantineStateError(ValueError):
    """Raised when a quarantine lifecycle transition violates the state machine."""


class QuarantineLockConflict(RuntimeError):
    """Raised when an event carries an unexpected quarantine ledger lock revision."""


class QuarantineIdempotencyConflict(ValueError):
    """Raised when an idempotency key is reused with a different payload digest."""


# Quarantine lifecycle states.
STATE_CLEARED = "CLEARED"
STATE_QUARANTINED = "QUARANTINED"
STATE_RELEASED = "RELEASED"
STATE_REJECTED = "REJECTED"

TERMINAL_STATES = frozenset({STATE_RELEASED, STATE_REJECTED})

# Event types appended to the append-only event log.
EVENT_TRIAGE = "TRIAGE"
EVENT_RELEASE = "RELEASE"
EVENT_REJECT = "REJECT"


@dataclass(frozen=True)
class OutlierPolicy:
    """Hyperparameters governing robust per-lane load/distance outlier triage."""

    robust_z_cap: float = 3.5
    hard_reading_ratio: float = 3.0
    min_lane_sample: int = 4
    mad_scale_floor: float = 1e-6
    hard_absolute_ceiling_kg: float = 60000.0
    hard_absolute_ceiling_km: float = 20000.0

    def __post_init__(self) -> None:
        if self.robust_z_cap <= 0.0:
            raise ValueError("robust_z_cap must be positive")
        if self.hard_reading_ratio <= 1.0:
            raise ValueError("hard_reading_ratio must be > 1.0")
        if self.min_lane_sample < 1:
            raise ValueError("min_lane_sample must be >= 1")
        if self.mad_scale_floor <= 0.0:
            raise ValueError("mad_scale_floor must be strictly positive")
        if self.hard_absolute_ceiling_kg <= 0.0 or self.hard_absolute_ceiling_km <= 0.0:
            raise ValueError("hard absolute ceilings must be positive")


@dataclass(frozen=True)
class ChannelEvidence:
    """Robust statistics and scored deviation for a single numerical channel."""

    channel: str
    observed_value: float
    median: float
    mad_scale: float
    robust_z: float
    hard_ceiling: float
    hard_ceiling_breached: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "observed_value": self.observed_value,
            "median": self.median,
            "mad_scale": self.mad_scale,
            "robust_z": self.robust_z,
            "hard_ceiling": self.hard_ceiling,
            "hard_ceiling_breached": self.hard_ceiling_breached,
        }


@dataclass(frozen=True)
class TriageDecision:
    """Deterministic triage verdict with full reproducible evidence for one slot."""

    pair_key: str
    hub_code: str
    lane_id: str
    reefer_id: str
    cargo_id: str
    slot_index: int
    load_kg: float
    distance_km: float
    state: str
    reason_code: str
    load_evidence: ChannelEvidence
    distance_evidence: ChannelEvidence
    max_robust_z: float
    sample_size: int
    evidence_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_key": self.pair_key,
            "hub_code": self.hub_code,
            "lane_id": self.lane_id,
            "reefer_id": self.reefer_id,
            "cargo_id": self.cargo_id,
            "slot_index": self.slot_index,
            "load_kg": self.load_kg,
            "distance_km": self.distance_km,
            "state": self.state,
            "reason_code": self.reason_code,
            "max_robust_z": self.max_robust_z,
            "sample_size": self.sample_size,
            "evidence_digest": self.evidence_digest,
            "load_evidence": self.load_evidence.to_dict(),
            "distance_evidence": self.distance_evidence.to_dict(),
        }


@dataclass(frozen=True)
class TriageReport:
    """Whole-batch triage outcome separating dispatchable slots from quarantined ones."""

    decisions: tuple[TriageDecision, ...]
    cleared_keys: tuple[str, ...]
    quarantined_keys: tuple[str, ...]
    insufficient_sample_keys: tuple[str, ...]
    lane_sample_sizes: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_decisions": len(self.decisions),
            "cleared_count": len(self.cleared_keys),
            "quarantined_count": len(self.quarantined_keys),
            "insufficient_sample_count": len(self.insufficient_sample_keys),
            "lane_sample_sizes": {k: self.lane_sample_sizes[k] for k in sorted(self.lane_sample_sizes)},
            "cleared_keys": list(self.cleared_keys),
            "quarantined_keys": list(self.quarantined_keys),
            "quarantine_decisions": [d.to_dict() for d in self.decisions if d.state == STATE_QUARANTINED],
        }


@dataclass(frozen=True)
class QuarantineEvent:
    """Append-only, replayable ledger event describing one lifecycle transition."""

    seq: int
    event_type: str
    pair_key: str
    from_state: str
    to_state: str
    reason_code: str
    evidence_digest: str
    idempotency_key: str
    payload_hash: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "event_type": self.event_type,
            "pair_key": self.pair_key,
            "from_state": self.from_state,
            "to_state": self.to_state,
            "reason_code": self.reason_code,
            "evidence_digest": self.evidence_digest,
            "idempotency_key": self.idempotency_key,
            "payload_hash": self.payload_hash,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class ReleaseOutcome:
    """Receipt for a supplement-evidence release/reject transition (idempotent)."""

    replayed: bool
    pair_key: str
    state: str
    reason_code: str
    evidence_digest: str
    idempotency_key: str
    lock_rev: int
    event_seq: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "replayed": self.replayed,
            "pair_key": self.pair_key,
            "state": self.state,
            "reason_code": self.reason_code,
            "evidence_digest": self.evidence_digest,
            "idempotency_key": self.idempotency_key,
            "lock_rev": self.lock_rev,
            "event_seq": self.event_seq,
        }


@dataclass(frozen=True)
class QuarantineStatusSummary:
    """Diagnostic snapshot used to reconcile the quarantine ledger vs dispatch list."""

    lock_rev: int
    event_count: int
    quarantined_count: int
    released_count: int
    rejected_count: int
    cleared_count: int
    states: dict[str, str]
    release_event_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "lock_rev": self.lock_rev,
            "event_count": self.event_count,
            "quarantined_count": self.quarantined_count,
            "released_count": self.released_count,
            "rejected_count": self.rejected_count,
            "cleared_count": self.cleared_count,
            "release_event_count": self.release_event_count,
            "states": {k: self.states[k] for k in sorted(self.states)},
        }


@dataclass(frozen=True)
class ReconciliationReport:
    """Result of reconciling the durable quarantine ledger against the dispatch list."""

    dispatch_count: int
    ledger_tracked_count: int
    missing_from_ledger: tuple[str, ...]
    blocked_still_dispatched: tuple[str, ...]
    quarantined_undispatched: tuple[str, ...]
    released_undispatched: tuple[str, ...]
    consistent: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "dispatch_count": self.dispatch_count,
            "ledger_tracked_count": self.ledger_tracked_count,
            "missing_from_ledger": list(self.missing_from_ledger),
            "blocked_still_dispatched": list(self.blocked_still_dispatched),
            "quarantined_undispatched": list(self.quarantined_undispatched),
            "released_undispatched": list(self.released_undispatched),
            "consistent": self.consistent,
        }
