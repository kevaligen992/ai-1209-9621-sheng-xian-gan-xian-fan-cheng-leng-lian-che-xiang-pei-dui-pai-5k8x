"""End-to-end backhaul sorting, cold-lane prior calibration, and WAL fault-replay coordinator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from .backhaul_pair_sum.contracts import PairingScoreWeights
from .backhaul_pair_sum.service import build_hub_score_shard, reduce_hub_shards
from .coldlane_prior_step.contracts import PriorStepConfig
from .coldlane_prior_step.service import (
    accumulate_lane_gradients,
    apply_prior_gradient_step,
    merge_gradient_shards,
)
from .dispatch_wal_ledger.contracts import OptimisticLockConflict, ShardCommitRequest
from .dispatch_wal_ledger.service import DispatchWalLedger, compute_payload_hash
from .empty_pallet_mask.contracts import ScaledPalletVector, ScalingProfile
from .empty_pallet_mask.service import (
    compute_lane_moments,
    merge_lane_moments,
    scale_with_moments,
)
from .hub_reefer_feed.contracts import DispatchWindowSpec, FeedFenceError, ReeferSlotRecord
from .hub_reefer_feed.service import ingest_hub_candidates, record_from_mapping, slice_batches
from .lane_parity_probe.contracts import FaultReplayOutcome
from .lane_parity_probe.service import generate_synthetic_candidates, verify_cross_mode_parity
from .load_outlier_quarantine import (
    STATE_CLEARED,
    STATE_QUARANTINED,
    STATE_REJECTED,
    STATE_RELEASED,
    LoadOutlierQuarantineLedger,
    OutlierPolicy,
)
from .load_outlier_quarantine.service import triage_records
from .spoilage_bias_gate.contracts import HubDampingPolicy, SpoilageTelemetry, StaleCalibrationFenceError
from .spoilage_bias_gate.service import (
    assert_active_calibration_fence,
    compute_hub_damping_weights,
    evaluate_spoilage_gate,
)

# Records whose quarantine state makes them ineligible for the dispatch list.
_BLOCKED_STATES = frozenset({STATE_QUARANTINED, STATE_REJECTED})
# Supplement-evidence states that make a previously quarantined slot dispatchable.
_DISPATCHABLE_STATES = frozenset({STATE_CLEARED, STATE_RELEASED})


class BackhaulSortCoordinator:
    """Orchestrates M1..M8 stages against durable SQLite WAL and quarantine ledgers."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        quarantine_db_path: str | Path | None = None,
    ) -> None:
        self.ledger = DispatchWalLedger(db_path=db_path)
        quarantine_target = quarantine_db_path if quarantine_db_path is not None else db_path
        self.quarantine = LoadOutlierQuarantineLedger(db_path=quarantine_target)

    def close(self) -> None:
        self.quarantine.close()
        self.ledger.close()

    def status(self) -> dict[str, Any]:
        base = self.ledger.status_summary().to_dict()
        base["quarantine"] = self.quarantine.status_summary().to_dict()
        return base

    def rollback(self, target_version_id: int, expected_lock_rev: int, reason: str = "operator_rollback") -> dict[str, Any]:
        return self.ledger.rollback_to_version(
            target_version_id=target_version_id, expected_lock_rev=expected_lock_rev, reason=reason
        ).to_dict()

    def release_quarantine(
        self,
        pair_key: str,
        evidence: Mapping[str, Any],
        idempotency_key: str,
        expected_lock_rev: int | None = None,
        release: bool = True,
        reason_code: str | None = None,
    ) -> dict[str, Any]:
        """Apply supplemental evidence to a quarantined slot exactly once."""
        if release:
            outcome = self.quarantine.release_with_evidence(
                pair_key=pair_key,
                evidence=dict(evidence),
                idempotency_key=idempotency_key,
                expected_lock_rev=expected_lock_rev,
                reason_code=reason_code or "supplemental_evidence_confirmed",
            )
        else:
            outcome = self.quarantine.reject_with_evidence(
                pair_key=pair_key,
                evidence=dict(evidence),
                idempotency_key=idempotency_key,
                expected_lock_rev=expected_lock_rev,
                reason_code=reason_code or "supplemental_evidence_rejected",
            )
        return outcome.to_dict()

    def sort_and_calibrate(
        self,
        candidates: Sequence[ReeferSlotRecord | Mapping[str, object]],
        cutoff_ts: int,
        batch_size: int = 8,
        idempotency_key: str = "auto-sort-commit",
        expected_lock_rev: int | None = None,
        calibration_version: int | None = None,
        epoch_fence: int | None = None,
        shard_id: str | None = None,
        realized_labels: Mapping[str, float] | None = None,
        reject_future: bool = True,
        scaling_profile: ScalingProfile | None = None,
        score_weights: PairingScoreWeights | None = None,
        prior_config: PriorStepConfig | None = None,
        damping_policy: HubDampingPolicy | None = None,
        outlier_policy: OutlierPolicy | None = None,
        enable_quarantine: bool = True,
    ) -> dict[str, Any]:
        window = DispatchWindowSpec(cutoff_ts=cutoff_ts, reject_future_records=reject_future)
        intake = ingest_hub_candidates(candidates, window)

        # M8: robust load/distance outlier triage. Durable quarantine state wins
        # over a fresh triage verdict so supplemental-evidence releases survive
        # re-runs and never get silently re-quarantined.
        triage = triage_records(intake.accepted_records, policy=outlier_policy)
        if enable_quarantine:
            self.quarantine.record_triage(triage, idempotency_prefix=f"triage:{idempotency_key}")
            ledger_states = self.quarantine.snapshot_states()
            blocked_keys = {
                r.pair_key()
                for r in intake.accepted_records
                if ledger_states.get(r.pair_key()) in _BLOCKED_STATES
            }
        else:
            ledger_states = {}
            blocked_keys = set()
        dispatchable_records = tuple(
            r for r in intake.accepted_records if r.pair_key() not in blocked_keys
        )

        batches = slice_batches(dispatchable_records, batch_size=max(1, batch_size), prefix="dispatch")
        merged_moments = merge_lane_moments([compute_lane_moments(b.records) for b in batches]) if batches else compute_lane_moments(())

        active_state, current_lock_rev, retracted_versions = self.ledger.current_snapshot()
        request_digest_payload = {
            "cutoff_ts": cutoff_ts,
            "batch_size": max(1, batch_size),
            "pair_keys": [r.pair_key() for r in intake.accepted_records],
            "blocked_pair_keys": sorted(blocked_keys),
            "realized_labels": {str(k): float(v) for k, v in sorted((realized_labels or {}).items())},
            "shard_id": shard_id or "",
        }
        req_hash = compute_payload_hash(request_digest_payload)
        replayed_commit = self.ledger.lookup_idempotency(idempotency_key, req_hash)

        scoring_state = replayed_commit.active_state if replayed_commit is not None else active_state
        all_vectors: list[ScaledPalletVector] = []
        score_shards = []
        for batch in batches:
            vecs = scale_with_moments(batch.records, merged_moments, profile=scaling_profile)
            all_vectors.extend(vecs)
            score_shards.append(
                build_hub_score_shard(
                    shard_id=batch.batch_id, hub_code="MULTI", vectors=vecs,
                    weights=score_weights, lane_biases=scoring_state.lane_biases,
                )
            )
        reduction = reduce_hub_shards(score_shards)
        vec_map = {v.pair_key: v for v in all_vectors}
        telemetry = [
            SpoilageTelemetry(
                hub_code=rec.hub_code, lane_id=rec.lane_id, pair_key=rec.pair_key(), slot_mask=rec.slot_mask,
                temp_deviation_c=abs(rec.temp_c - rec.target_temp_c) if rec.slot_mask == 1 else 0.0,
                excursion_dwell_min=rec.excursion_dwell_min if rec.slot_mask == 1 else 0.0,
            )
            for rec in dispatchable_records
        ]
        hub_damping, _ = compute_hub_damping_weights(telemetry, policy=damping_policy)

        dispatch_ranking_keys = [p.pair_key for p in reduction.ranked_pairs if p.slot_mask == 1]
        quarantine_summary = self.quarantine.status_summary().to_dict() if enable_quarantine else None
        reconciliation = (
            self.quarantine.reconcile_dispatch_list(dispatch_ranking_keys).to_dict()
            if enable_quarantine
            else None
        )
        quarantine_block: dict[str, Any] = {
            "triage": triage.to_dict(),
            "ledger": quarantine_summary,
            "reconciliation": reconciliation,
            "quarantined_pair_keys": sorted(blocked_keys),
            "dispatchable_pair_keys": list(dispatch_ranking_keys),
        }

        if replayed_commit is not None:
            return {
                "intake": intake.to_dict(),
                "moments": merged_moments.to_dict(),
                "ranking": reduction.to_dict(),
                "dispatch_list": self._dispatch_list(reduction, ledger_states, triage, enable_quarantine),
                "quarantine": quarantine_block,
                "spoilage_gate": {"allowed": True, "reason": "idempotent_replay", "calibration_version": replayed_commit.version_id, "epoch_fence": replayed_commit.epoch_fence, "hub_damping": hub_damping},
                "commit": replayed_commit.to_dict(),
            }

        target_lock_rev = current_lock_rev if expected_lock_rev is None else int(expected_lock_rev)
        req_ver = active_state.calibration_version if calibration_version is None else int(calibration_version)
        req_epoch = active_state.epoch_fence if epoch_fence is None else int(epoch_fence)
        assert_active_calibration_fence(req_ver, req_epoch, active_state, retracted_versions)

        pairs_by_key = {p.pair_key: p for p in reduction.ranked_pairs}
        grad_shards = [
            accumulate_lane_gradients(
                shard_id=f"grad-{batch.batch_id}",
                pairs=[pairs_by_key[r.pair_key()] for r in batch.records if r.pair_key() in pairs_by_key],
                vectors_by_key=vec_map, realized_labels=realized_labels,
                calibration_version=req_ver, epoch_fence=req_epoch, hub_damping=hub_damping,
            )
            for batch in batches
        ]
        merged_grad = (
            merge_gradient_shards(grad_shards, req_ver, req_epoch, merged_shard_id=shard_id or f"commit-shard-v{req_ver}")
            if grad_shards
            else accumulate_lane_gradients(shard_id=shard_id or f"commit-shard-v{req_ver}", pairs=(), calibration_version=req_ver, epoch_fence=req_epoch)
        )
        gate_decision = evaluate_spoilage_gate(
            shard=merged_grad, active_state=active_state, observations=telemetry,
            ranked_pairs=reduction.ranked_pairs, retracted_versions=retracted_versions, policy=damping_policy, strict_fence=True,
        )
        receipt = apply_prior_gradient_step(active_state, merged_grad, config=prior_config)
        commit_req = ShardCommitRequest(
            idempotency_key=idempotency_key,
            shard_id=merged_grad.shard_id,
            expected_lock_rev=target_lock_rev,
            calibration_version=req_ver,
            epoch_fence=req_epoch,
            payload_hash=req_hash,
            delta_payload={"lanes": {e.lane_id: e.grad_sum_str for e in merged_grad.entries}, **request_digest_payload},
        )
        commit_outcome = self.ledger.commit_prior_update(commit_req, receipt.updated_state)
        return {
            "intake": intake.to_dict(),
            "moments": merged_moments.to_dict(),
            "ranking": reduction.to_dict(),
            "dispatch_list": self._dispatch_list(reduction, ledger_states, triage, enable_quarantine),
            "quarantine": quarantine_block,
            "spoilage_gate": gate_decision.to_dict(),
            "prior_receipt": receipt.to_dict(),
            "commit": commit_outcome.to_dict(),
        }

    def _dispatch_list(
        self,
        reduction: Any,
        ledger_states: Mapping[str, str],
        triage: Any,
        enable_quarantine: bool,
    ) -> list[dict[str, Any]]:
        """Emit the auditable dispatchable list; blocked slots never appear."""
        triage_state = {d.pair_key: d.state for d in triage.decisions}
        dispatch_rows: list[dict[str, Any]] = []
        for pair in reduction.ranked_pairs:
            if pair.slot_mask != 1:
                continue
            if enable_quarantine:
                state = ledger_states.get(pair.pair_key)
                if state is None:
                    state = triage_state.get(pair.pair_key, STATE_CLEARED)
                if state in _BLOCKED_STATES:
                    continue
            else:
                state = STATE_CLEARED
            row = pair.to_dict()
            row["quarantine_state"] = state
            row["dispatchable"] = state in _DISPATCHABLE_STATES
            dispatch_rows.append(row)
        return dispatch_rows

    def verify_parity(self, candidates: Sequence[ReeferSlotRecord | Mapping[str, object]], cutoff_ts: int, micro_batch_size: int = 3) -> dict[str, Any]:
        active_state, _, _ = self.ledger.current_snapshot()
        records = [c if isinstance(c, ReeferSlotRecord) else record_from_mapping(c) for c in candidates]
        report = verify_cross_mode_parity(records=records, window=DispatchWindowSpec(cutoff_ts=cutoff_ts), prior_state=active_state, micro_batch_size=micro_batch_size)
        return report.to_dict()

    def run_fault_replay(self) -> FaultReplayOutcome:
        """Execute deterministic fault-injection checks against a fresh WAL ledger."""
        results: dict[str, bool] = {}
        details: dict[str, str] = {}
        cutoff_ts = 1_760_000_000
        coord = BackhaulSortCoordinator(":memory:")
        try:
            sample = generate_synthetic_candidates(count=18, seed=11, cutoff_ts=cutoff_ts)
            first = coord.sort_and_calibrate(sample, cutoff_ts=cutoff_ts, batch_size=5, idempotency_key="fault-idem-001", expected_lock_rev=1)
            replay = coord.sort_and_calibrate(sample, cutoff_ts=cutoff_ts, batch_size=5, idempotency_key="fault-idem-001", expected_lock_rev=1)
            results["idempotent_replay"] = bool(replay["commit"]["replayed"]) and replay["commit"]["version_id"] == first["commit"]["version_id"]
            details["idempotent_replay"] = f"replayed={replay['commit']['replayed']}, ver={replay['commit']['version_id']}"

            lock_blocked = False
            try:
                coord.sort_and_calibrate(sample, cutoff_ts=cutoff_ts, batch_size=5, idempotency_key="fault-stale-lock", expected_lock_rev=1)
            except OptimisticLockConflict as exc:
                lock_blocked = True
                details["optimistic_lock_conflict"] = str(exc)
            results["optimistic_lock_conflict"] = lock_blocked

            second = coord.sort_and_calibrate(sample, cutoff_ts=cutoff_ts, batch_size=6, idempotency_key="fault-commit-v2", expected_lock_rev=2)
            v2_id = int(second["commit"]["version_id"])
            rb = coord.rollback(target_version_id=1, expected_lock_rev=3, reason="spoiled_batch_rollback")

            stale_ver_blocked = False
            try:
                coord.sort_and_calibrate(
                    sample, cutoff_ts=cutoff_ts, batch_size=4, idempotency_key="fault-stale-ver",
                    expected_lock_rev=int(rb["new_lock_rev"]), calibration_version=v2_id, epoch_fence=1,
                )
            except StaleCalibrationFenceError as exc:
                stale_ver_blocked = True
                details["rollback_stale_version_fence"] = str(exc)
            results["rollback_stale_version_fence"] = stale_ver_blocked and (v2_id in rb["rolled_back_versions"])

            future_blocked = False
            bad_rec = ReeferSlotRecord(
                hub_code="SH-EAST-01", lane_id="SH-WH-CHILL", reefer_id="RF-999", cargo_id="CG-FUTURE",
                slot_index=0, dispatch_epoch_s=cutoff_ts + 3600, telemetry_ts=cutoff_ts + 120,
                temp_c=2.1, target_temp_c=2.0, load_kg=1200.0, distance_km=400.0, base_affinity=0.8,
            )
            try:
                coord.sort_and_calibrate([bad_rec], cutoff_ts=cutoff_ts, idempotency_key="fault-future", expected_lock_rev=int(rb["new_lock_rev"]))
            except FeedFenceError as exc:
                future_blocked = True
                details["future_telemetry_fence"] = str(exc)
            results["future_telemetry_fence"] = future_blocked

            parity = coord.verify_parity(sample, cutoff_ts=cutoff_ts, micro_batch_size=4)
            results["cross_mode_parity"] = bool(parity["passed"])
            details["cross_mode_parity"] = f"max_score_diff={parity['max_score_diff']}"
        finally:
            coord.close()
        return FaultReplayOutcome(scenario_results=results, details=details, all_passed=all(results.values()))
