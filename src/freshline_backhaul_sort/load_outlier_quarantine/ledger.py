"""Append-only SQLite event-sourced quarantine ledger with idempotent evidence release."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, Mapping, Sequence

from freshline_backhaul_sort.dispatch_wal_ledger.service import compute_payload_hash

from .contracts import (
    EVENT_REJECT,
    EVENT_RELEASE,
    EVENT_TRIAGE,
    STATE_CLEARED,
    STATE_QUARANTINED,
    STATE_REJECTED,
    STATE_RELEASED,
    QuarantineEvent,
    QuarantineIdempotencyConflict,
    QuarantineLockConflict,
    QuarantineStateError,
    QuarantineStatusSummary,
    ReconciliationReport,
    ReleaseOutcome,
    TriageReport,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class LoadOutlierQuarantineLedger:
    """Durable append-only quarantine store.

    All state transitions are written as immutable events. The current state of
    a pair is the reduction of its event stream, which means replaying the log
    from zero reconstructs the exact same state machine and lock revision.
    """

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

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def initialize(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS quarantine_head (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                lock_rev INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS quarantine_events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                pair_key TEXT NOT NULL,
                from_state TEXT NOT NULL,
                to_state TEXT NOT NULL,
                reason_code TEXT NOT NULL,
                evidence_digest TEXT NOT NULL,
                idempotency_key TEXT NOT NULL UNIQUE,
                payload_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_quarantine_pair ON quarantine_events(pair_key, seq);
            """
        )
        if self._conn.execute("SELECT id FROM quarantine_head WHERE id = 1").fetchone() is None:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("INSERT INTO quarantine_head(id, lock_rev) VALUES (1, 0)")
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------------
    # Read model
    # ------------------------------------------------------------------
    def current_lock_rev(self) -> int:
        row = self._conn.execute("SELECT lock_rev FROM quarantine_head WHERE id = 1").fetchone()
        assert row is not None
        return int(row["lock_rev"])

    def _states_snapshot(self) -> dict[str, str]:
        states: dict[str, str] = {}
        rows = self._conn.execute(
            "SELECT pair_key, to_state FROM quarantine_events ORDER BY seq"
        ).fetchall()
        for row in rows:
            states[str(row["pair_key"])] = str(row["to_state"])
        return states

    def snapshot_states(self) -> dict[str, str]:
        """Public read model: current state of every tracked pair."""
        return self._states_snapshot()

    def state_of(self, pair_key: str) -> str | None:
        row = self._conn.execute(
            "SELECT to_state FROM quarantine_events WHERE pair_key = ? ORDER BY seq DESC LIMIT 1",
            (pair_key,),
        ).fetchone()
        return None if row is None else str(row["to_state"])

    def list_events(self) -> tuple[QuarantineEvent, ...]:
        rows = self._conn.execute("SELECT * FROM quarantine_events ORDER BY seq").fetchall()
        return tuple(
            QuarantineEvent(
                seq=int(r["seq"]),
                event_type=str(r["event_type"]),
                pair_key=str(r["pair_key"]),
                from_state=str(r["from_state"]),
                to_state=str(r["to_state"]),
                reason_code=str(r["reason_code"]),
                evidence_digest=str(r["evidence_digest"]),
                idempotency_key=str(r["idempotency_key"]),
                payload_hash=str(r["payload_hash"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        )

    def status_summary(self) -> QuarantineStatusSummary:
        states = self._states_snapshot()
        counts = {STATE_CLEARED: 0, STATE_QUARANTINED: 0, STATE_RELEASED: 0, STATE_REJECTED: 0}
        for st in states.values():
            counts[st] = counts.get(st, 0) + 1
        release_events = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM quarantine_events WHERE event_type IN (?, ?)",
                (EVENT_RELEASE, EVENT_REJECT),
            ).fetchone()[0]
        )
        return QuarantineStatusSummary(
            lock_rev=self.current_lock_rev(),
            event_count=int(self._conn.execute("SELECT COUNT(*) FROM quarantine_events").fetchone()[0]),
            quarantined_count=counts[STATE_QUARANTINED],
            released_count=counts[STATE_RELEASED],
            rejected_count=counts[STATE_REJECTED],
            cleared_count=counts[STATE_CLEARED],
            states=states,
            release_event_count=release_events,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _lookup_idempotent(self, idempotency_key: str, payload_hash: str) -> QuarantineEvent | None:
        existing = self._conn.execute(
            "SELECT * FROM quarantine_events WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if existing is None:
            return None
        if str(existing["payload_hash"]) != payload_hash:
            raise QuarantineIdempotencyConflict(
                f"idempotency_key={idempotency_key} reused with mismatched payload"
            )
        return QuarantineEvent(
            seq=int(existing["seq"]),
            event_type=str(existing["event_type"]),
            pair_key=str(existing["pair_key"]),
            from_state=str(existing["from_state"]),
            to_state=str(existing["to_state"]),
            reason_code=str(existing["reason_code"]),
            evidence_digest=str(existing["evidence_digest"]),
            idempotency_key=str(existing["idempotency_key"]),
            payload_hash=str(existing["payload_hash"]),
            created_at=str(existing["created_at"]),
        )

    def _append_event(
        self,
        event_type: str,
        pair_key: str,
        from_state: str,
        to_state: str,
        reason_code: str,
        evidence_digest: str,
        idempotency_key: str,
        payload_hash: str,
        advance_lock: bool,
    ) -> QuarantineEvent:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            replayed = self._lookup_idempotent(idempotency_key, payload_hash)
            if replayed is not None:
                self._conn.execute("COMMIT")
                return replayed

            cur = self._conn.execute("SELECT lock_rev FROM quarantine_head WHERE id = 1").fetchone()
            assert cur is not None
            cur_lock = int(cur["lock_rev"])
            now = _utc_now_iso()
            cur_row = self._conn.execute(
                "SELECT to_state FROM quarantine_events WHERE pair_key = ? ORDER BY seq DESC LIMIT 1",
                (pair_key,),
            ).fetchone()
            current_state = None if cur_row is None else str(cur_row["to_state"])
            expected_current = None if from_state == "NEW" else from_state
            if current_state != expected_current:
                raise QuarantineStateError(
                    f"illegal {event_type} transition for {pair_key}: "
                    f"current={current_state} expected_from={from_state}"
                )

            cur_seq_row = self._conn.execute("SELECT COALESCE(MAX(seq), 0) AS ms FROM quarantine_events").fetchone()
            next_seq = int(cur_seq_row["ms"]) + 1
            self._conn.execute(
                "INSERT INTO quarantine_events(seq, event_type, pair_key, from_state, to_state, reason_code, "
                "evidence_digest, idempotency_key, payload_hash, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (next_seq, event_type, pair_key, from_state, to_state, reason_code,
                 evidence_digest, idempotency_key, payload_hash, now),
            )
            if advance_lock:
                self._conn.execute(
                    "UPDATE quarantine_head SET lock_rev = ? WHERE id = 1", (cur_lock + 1,)
                )
            self._conn.execute("COMMIT")
            return QuarantineEvent(
                seq=next_seq,
                event_type=event_type,
                pair_key=pair_key,
                from_state=from_state,
                to_state=to_state,
                reason_code=reason_code,
                evidence_digest=evidence_digest,
                idempotency_key=idempotency_key,
                payload_hash=payload_hash,
                created_at=now,
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    # ------------------------------------------------------------------
    # Triage ingestion
    # ------------------------------------------------------------------
    def record_triage(
        self,
        report: TriageReport,
        idempotency_prefix: str = "triage",
        expected_lock_rev: int | None = None,
    ) -> tuple[QuarantineEvent, ...]:
        """Persist triage verdicts as append-only TRIAGE events.

        A pair already tracked by the ledger (e.g. released earlier) is never
        overwritten by a fresh triage pass, so supplemental-evidence releases
        survive re-runs. New triage events do not move the optimistic lock,
        keeping quarantine bookkeeping independent of cold-lane calibration.
        """
        if expected_lock_rev is not None and expected_lock_rev != self.current_lock_rev():
            raise QuarantineLockConflict(
                f"expected_lock_rev={expected_lock_rev} != current={self.current_lock_rev()}"
            )
        events: list[QuarantineEvent] = []
        for decision in report.decisions:
            if self.state_of(decision.pair_key) is not None:
                continue
            payload = {
                "pair_key": decision.pair_key,
                "state": decision.state,
                "reason_code": decision.reason_code,
                "evidence_digest": decision.evidence_digest,
                "load_kg": decision.load_kg,
                "distance_km": decision.distance_km,
            }
            payload_hash = compute_payload_hash(payload)
            event = self._append_event(
                event_type=EVENT_TRIAGE,
                pair_key=decision.pair_key,
                from_state="NEW",
                to_state=decision.state,
                reason_code=decision.reason_code,
                evidence_digest=decision.evidence_digest,
                idempotency_key=f"{idempotency_prefix}:{decision.pair_key}",
                payload_hash=payload_hash,
                advance_lock=False,
            )
            events.append(event)
        return tuple(events)

    # ------------------------------------------------------------------
    # Supplement-evidence release / rejection (recorded exactly once)
    # ------------------------------------------------------------------
    def _supplement_transition(
        self,
        pair_key: str,
        target_state: str,
        reason_code: str,
        evidence_digest: str,
        idempotency_key: str,
        expected_lock_rev: int | None,
        payload: Mapping[str, Any],
    ) -> ReleaseOutcome:
        payload_hash = compute_payload_hash(dict(payload))
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            replayed = self._lookup_idempotent(idempotency_key, payload_hash)
            if replayed is not None:
                self._conn.execute("COMMIT")
                return ReleaseOutcome(
                    replayed=True,
                    pair_key=replayed.pair_key,
                    state=replayed.to_state,
                    reason_code=replayed.reason_code,
                    evidence_digest=replayed.evidence_digest,
                    idempotency_key=idempotency_key,
                    lock_rev=self.current_lock_rev(),
                    event_seq=replayed.seq,
                )

            cur_lock = self.current_lock_rev()
            if expected_lock_rev is not None and expected_lock_rev != cur_lock:
                raise QuarantineLockConflict(
                    f"expected_lock_rev={expected_lock_rev} != current={cur_lock}"
                )

            cur_row = self._conn.execute(
                "SELECT to_state, evidence_digest FROM quarantine_events WHERE pair_key = ? ORDER BY seq DESC LIMIT 1",
                (pair_key,),
            ).fetchone()
            if cur_row is None:
                raise QuarantineStateError(f"pair_key={pair_key} is not tracked by quarantine ledger")
            current_state = str(cur_row["to_state"])
            if current_state != STATE_QUARANTINED:
                raise QuarantineStateError(
                    f"pair_key={pair_key} in state={current_state} cannot accept supplemental evidence; "
                    f"only QUARANTINED slots are eligible"
                )

            now = _utc_now_iso()
            next_seq = int(
                self._conn.execute("SELECT COALESCE(MAX(seq), 0) AS ms FROM quarantine_events").fetchone()["ms"]
            ) + 1
            event_type = EVENT_RELEASE if target_state == STATE_RELEASED else EVENT_REJECT
            self._conn.execute(
                "INSERT INTO quarantine_events(seq, event_type, pair_key, from_state, to_state, reason_code, "
                "evidence_digest, idempotency_key, payload_hash, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (next_seq, event_type, pair_key, STATE_QUARANTINED, target_state, reason_code,
                 evidence_digest, idempotency_key, payload_hash, now),
            )
            self._conn.execute(
                "UPDATE quarantine_head SET lock_rev = ? WHERE id = 1", (cur_lock + 1,)
            )
            self._conn.execute("COMMIT")
            return ReleaseOutcome(
                replayed=False,
                pair_key=pair_key,
                state=target_state,
                reason_code=reason_code,
                evidence_digest=evidence_digest,
                idempotency_key=idempotency_key,
                lock_rev=cur_lock + 1,
                event_seq=next_seq,
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def release_with_evidence(
        self,
        pair_key: str,
        evidence: Mapping[str, Any],
        idempotency_key: str,
        expected_lock_rev: int | None = None,
        reason_code: str = "supplemental_evidence_confirmed",
    ) -> ReleaseOutcome:
        """Release a quarantined slot once; replay returns the same receipt."""
        evidence_digest = compute_payload_hash({"pair_key": pair_key, "evidence": dict(evidence)})
        return self._supplement_transition(
            pair_key=pair_key,
            target_state=STATE_RELEASED,
            reason_code=reason_code,
            evidence_digest=evidence_digest,
            idempotency_key=idempotency_key,
            expected_lock_rev=expected_lock_rev,
            payload={"pair_key": pair_key, "action": EVENT_RELEASE, "evidence": dict(evidence)},
        )

    def reject_with_evidence(
        self,
        pair_key: str,
        evidence: Mapping[str, Any],
        idempotency_key: str,
        expected_lock_rev: int | None = None,
        reason_code: str = "supplemental_evidence_rejected",
    ) -> ReleaseOutcome:
        """Confirm a bad reading and keep the slot out of dispatch; recorded once."""
        evidence_digest = compute_payload_hash({"pair_key": pair_key, "evidence": dict(evidence)})
        return self._supplement_transition(
            pair_key=pair_key,
            target_state=STATE_REJECTED,
            reason_code=reason_code,
            evidence_digest=evidence_digest,
            idempotency_key=idempotency_key,
            expected_lock_rev=expected_lock_rev,
            payload={"pair_key": pair_key, "action": EVENT_REJECT, "evidence": dict(evidence)},
        )

    # ------------------------------------------------------------------
    # Replay & reconciliation
    # ------------------------------------------------------------------
    def replay_state(self) -> dict[str, str]:
        """Reduce the full event log from zero; must equal the live snapshot."""
        states: dict[str, str] = {}
        for event in self.list_events():
            states[event.pair_key] = event.to_state
        return states

    def reconcile_dispatch_list(self, dispatch_pair_keys: Sequence[str]) -> ReconciliationReport:
        """Reconcile the durable quarantine ledger against the produced dispatch list."""
        states = self._states_snapshot()
        dispatch_set = set(dispatch_pair_keys)

        missing_from_ledger = tuple(sorted(k for k in dispatch_pair_keys if k not in states))
        blocked = {k for k, st in states.items() if st in (STATE_QUARANTINED, STATE_REJECTED)}
        blocked_still_dispatched = tuple(sorted(blocked & dispatch_set))

        quarantined_undispatched = tuple(
            sorted(k for k, st in states.items() if st == STATE_QUARANTINED and k not in dispatch_set)
        )
        released_undispatched = tuple(
            sorted(k for k, st in states.items() if st == STATE_RELEASED and k not in dispatch_set)
        )

        consistent = not (
            missing_from_ledger
            or blocked_still_dispatched
            or released_undispatched
        )
        return ReconciliationReport(
            dispatch_count=len(dispatch_set),
            ledger_tracked_count=len(states),
            missing_from_ledger=missing_from_ledger,
            blocked_still_dispatched=blocked_still_dispatched,
            quarantined_undispatched=quarantined_undispatched,
            released_undispatched=released_undispatched,
            consistent=consistent,
        )
