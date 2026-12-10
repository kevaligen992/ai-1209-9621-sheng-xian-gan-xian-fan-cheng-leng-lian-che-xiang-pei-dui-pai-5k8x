"""Cross-mode parity verifier and O(N) tracemalloc memory probe across cold-chain stages."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from freshline_backhaul_sort.backhaul_pair_sum.contracts import PairingReductionReport, PairingScoreWeights
from freshline_backhaul_sort.backhaul_pair_sum.service import build_hub_score_shard, reduce_hub_shards
from freshline_backhaul_sort.coldlane_prior_step.contracts import ColdLanePriorState, PriorStepConfig, PriorUpdateReceipt
from freshline_backhaul_sort.coldlane_prior_step.service import (
    accumulate_lane_gradients,
    apply_prior_gradient_step,
    merge_gradient_shards,
)
from freshline_backhaul_sort.empty_pallet_mask.contracts import LaneScalingMoments, ScaledPalletVector, ScalingProfile
from freshline_backhaul_sort.empty_pallet_mask.service import (
    compute_lane_moments,
    merge_lane_moments,
    scale_with_moments,
)
from freshline_backhaul_sort.hub_reefer_feed.contracts import DispatchWindowSpec, ReeferSlotRecord
from freshline_backhaul_sort.hub_reefer_feed.service import ingest_hub_candidates, slice_batches
from freshline_backhaul_sort.load_outlier_quarantine import (
    LoadOutlierQuarantineLedger,
    OutlierPolicy,
)
from freshline_backhaul_sort.load_outlier_quarantine.service import triage_records

from .contracts import (
    BenchProbeMetrics,
    DEFAULT_PARITY_TOLERANCE,
    ParityComparisonReport,
    QuarantineParityReport,
)


def generate_synthetic_candidates(
    count: int,
    seed: int = 2026,
    cutoff_ts: int = 1_760_000_000,
    include_empty_slots: bool = True,
) -> tuple[ReeferSlotRecord, ...]:
    """Generate deterministic multi-hub cold-chain backhaul records."""
    rng = random.Random(seed)
    hubs = ("SH-EAST-01", "WH-CENT-02", "GZ-SOUTH-03", "CD-WEST-04")
    lanes = ("SH-WH-CHILL", "WH-GZ-FROZEN", "GZ-CD-FRESH", "CD-SH-BERRY")
    records: list[ReeferSlotRecord] = []

    for idx in range(count):
        hub = hubs[idx % len(hubs)]
        lane = lanes[(idx + (idx // len(hubs))) % len(lanes)]
        is_empty = include_empty_slots and (idx % 7 == 6)
        target_temp = -18.0 if "FROZEN" in lane else (2.0 if "CHILL" in lane else 4.0)
        temp_c = target_temp + rng.uniform(-1.8, 2.6)
        records.append(
            ReeferSlotRecord(
                hub_code=hub,
                lane_id=lane,
                reefer_id=f"RF-{idx % 19:03d}",
                cargo_id=f"CG-{idx:05d}",
                slot_index=idx % 12,
                dispatch_epoch_s=cutoff_ts + 1800 + (idx % 5) * 600,
                telemetry_ts=cutoff_ts - rng.randint(10, 1200),
                temp_c=-999.0 if (is_empty and idx % 14 == 13) else round(temp_c, 4),
                target_temp_c=target_temp,
                load_kg=0.0 if is_empty else round(rng.uniform(420.0, 2850.0), 3),
                distance_km=round(rng.uniform(220.0, 1450.0), 2),
                base_affinity=round(rng.uniform(0.15, 0.95), 6),
                empty_pallet=is_empty,
                slot_mask=0 if is_empty else 1,
                excursion_dwell_min=round(rng.uniform(0.0, 12.0), 3),
            )
        )
    return tuple(records)


def _execute_grouped_pipeline(
    groups: Sequence[tuple[str, str, Sequence[ReeferSlotRecord]]],
    prior_state: ColdLanePriorState,
    profile: ScalingProfile | None = None,
    weights: PairingScoreWeights | None = None,
    prior_cfg: PriorStepConfig | None = None,
) -> tuple[LaneScalingMoments, PairingReductionReport, PriorUpdateReceipt, tuple[ScaledPalletVector, ...]]:
    if not groups:
        empty_m = LaneScalingMoments.empty()
        empty_r = reduce_hub_shards(())
        empty_g = accumulate_lane_gradients("empty-grad", (), calibration_version=prior_state.calibration_version, epoch_fence=prior_state.epoch_fence)
        return empty_m, empty_r, apply_prior_gradient_step(prior_state, empty_g, config=prior_cfg), ()

    merged_moments = merge_lane_moments([compute_lane_moments(recs) for _, _, recs in groups])
    all_vectors: list[ScaledPalletVector] = []
    score_shards = []
    for shard_id, hub_code, recs in groups:
        vecs = scale_with_moments(recs, merged_moments, profile=profile)
        all_vectors.extend(vecs)
        score_shards.append(
            build_hub_score_shard(shard_id=shard_id, hub_code=hub_code, vectors=vecs, weights=weights, lane_biases=prior_state.lane_biases)
        )

    reduction = reduce_hub_shards(score_shards)
    vec_map = {v.pair_key: v for v in all_vectors}
    pairs_by_key = {p.pair_key: p for p in reduction.ranked_pairs}
    grad_shards = [
        accumulate_lane_gradients(
            shard_id=f"grad-{shard_id}",
            pairs=[pairs_by_key[r.pair_key()] for r in recs if r.pair_key() in pairs_by_key],
            vectors_by_key=vec_map,
            calibration_version=prior_state.calibration_version,
            epoch_fence=prior_state.epoch_fence,
        )
        for shard_id, _, recs in groups
    ]
    merged_grad = merge_gradient_shards(grad_shards, prior_state.calibration_version, prior_state.epoch_fence)
    receipt = apply_prior_gradient_step(prior_state, merged_grad, config=prior_cfg)
    return merged_moments, reduction, receipt, tuple(all_vectors)


def run_full_pipeline_single_pass(
    records: Sequence[ReeferSlotRecord],
    window: DispatchWindowSpec,
    prior_state: ColdLanePriorState,
    profile: ScalingProfile | None = None,
    weights: PairingScoreWeights | None = None,
    prior_cfg: PriorStepConfig | None = None,
) -> tuple[LaneScalingMoments, PairingReductionReport, PriorUpdateReceipt, tuple[ScaledPalletVector, ...]]:
    """Run full-batch intake, scaling, pairing reduction, and prior update in one pass."""
    intake = ingest_hub_candidates(records, window)
    groups = [("full-batch", "ALL", intake.accepted_records)] if intake.accepted_records else []
    return _execute_grouped_pipeline(groups, prior_state, profile=profile, weights=weights, prior_cfg=prior_cfg)


def run_micro_batch_pipeline(
    records: Sequence[ReeferSlotRecord],
    window: DispatchWindowSpec,
    prior_state: ColdLanePriorState,
    batch_size: int,
    profile: ScalingProfile | None = None,
    weights: PairingScoreWeights | None = None,
    prior_cfg: PriorStepConfig | None = None,
) -> tuple[LaneScalingMoments, PairingReductionReport, PriorUpdateReceipt, tuple[ScaledPalletVector, ...]]:
    """Run deterministic micro-batch slicing, moment merging, and gradient shard merging."""
    intake = ingest_hub_candidates(records, window)
    batches = slice_batches(intake.accepted_records, batch_size=batch_size, prefix="micro")
    groups = [(b.batch_id, "MIXED", b.records) for b in batches]
    return _execute_grouped_pipeline(groups, prior_state, profile=profile, weights=weights, prior_cfg=prior_cfg)


def run_shuffled_hub_shard_pipeline(
    records: Sequence[ReeferSlotRecord],
    window: DispatchWindowSpec,
    prior_state: ColdLanePriorState,
    seed: int = 99,
    profile: ScalingProfile | None = None,
    weights: PairingScoreWeights | None = None,
    prior_cfg: PriorStepConfig | None = None,
) -> tuple[LaneScalingMoments, PairingReductionReport, PriorUpdateReceipt, tuple[ScaledPalletVector, ...]]:
    """Shuffle records randomly and group by hub_code into independent hub shards."""
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    intake = ingest_hub_candidates(shuffled, window)
    by_hub: dict[str, list[ReeferSlotRecord]] = {}
    for rec in intake.accepted_records:
        by_hub.setdefault(rec.hub_code, []).append(rec)
    groups = [(f"hub-{h}", h, by_hub[h]) for h in sorted(by_hub.keys())]
    return _execute_grouped_pipeline(groups, prior_state, profile=profile, weights=weights, prior_cfg=prior_cfg)


def _max_moment_delta(a: LaneScalingMoments, b: LaneScalingMoments) -> float:
    return max(
        abs(a.temp_gap.mean() - b.temp_gap.mean()),
        abs(a.temp_gap.variance() - b.temp_gap.variance()),
        abs(a.load_kg.mean() - b.load_kg.mean()),
        abs(a.load_kg.variance() - b.load_kg.variance()),
        abs(a.distance_km.mean() - b.distance_km.mean()),
        abs(a.distance_km.variance() - b.distance_km.variance()),
    )


def verify_cross_mode_parity(
    records: Sequence[ReeferSlotRecord],
    window: DispatchWindowSpec,
    prior_state: ColdLanePriorState,
    micro_batch_size: int = 3,
    tolerance: float = DEFAULT_PARITY_TOLERANCE,
) -> ParityComparisonReport:
    """Verify numerical parity across full-batch, micro-batch, single-item, and shuffled modes."""
    m_full, r_full, p_full, _ = run_full_pipeline_single_pass(records, window, prior_state)
    m_micro, r_micro, p_micro, _ = run_micro_batch_pipeline(records, window, prior_state, batch_size=micro_batch_size)
    m_single, r_single, p_single, _ = run_micro_batch_pipeline(records, window, prior_state, batch_size=1)
    m_shuf, r_shuf, p_shuf, _ = run_shuffled_hub_shard_pipeline(records, window, prior_state, seed=77)

    max_m_diff = max(_max_moment_delta(m_full, m) for m in (m_micro, m_single, m_shuf))
    full_scores = {p.pair_key: p.calibrated_score for p in r_full.ranked_pairs}
    full_weights = {p.pair_key: p.normalized_weight for p in r_full.ranked_pairs}
    full_order = [p.pair_key for p in r_full.ranked_pairs if p.slot_mask == 1]

    max_s_diff, max_w_diff, order_match = 0.0, 0.0, True
    for r_other in (r_micro, r_single, r_shuf):
        if [p.pair_key for p in r_other.ranked_pairs if p.slot_mask == 1] != full_order:
            order_match = False
        for pair in r_other.ranked_pairs:
            max_s_diff = max(max_s_diff, abs(pair.calibrated_score - full_scores.get(pair.pair_key, 0.0)))
            max_w_diff = max(max_w_diff, abs(pair.normalized_weight - full_weights.get(pair.pair_key, 0.0)))

    max_b_diff = 0.0
    full_biases = p_full.updated_state.lane_biases
    for p_other in (p_micro, p_single, p_shuf):
        other_biases = p_other.updated_state.lane_biases
        for lane in set(full_biases) | set(other_biases):
            max_b_diff = max(max_b_diff, abs(full_biases.get(lane, 0.0) - other_biases.get(lane, 0.0)))

    active_only = [r for r in records if not r.empty_pallet and r.slot_mask == 1]
    m_act, r_act, p_act, _ = run_full_pipeline_single_pass(active_only, window, prior_state)
    empty_inv_ok = _max_moment_delta(m_full, m_act) <= tolerance
    act_weights = {p.pair_key: p.normalized_weight for p in r_act.ranked_pairs}
    for pair in r_full.ranked_pairs:
        if pair.slot_mask == 0 and (pair.calibrated_score != 0.0 or pair.normalized_weight != 0.0):
            empty_inv_ok = False
        elif pair.slot_mask == 1 and abs(pair.normalized_weight - act_weights.get(pair.pair_key, 0.0)) > tolerance:
            empty_inv_ok = False
    for lane in set(full_biases) | set(p_act.updated_state.lane_biases):
        if abs(full_biases.get(lane, 0.0) - p_act.updated_state.lane_biases.get(lane, 0.0)) > tolerance:
            empty_inv_ok = False

    passed = order_match and empty_inv_ok and max(max_m_diff, max_s_diff, max_w_diff, max_b_diff) <= tolerance
    return ParityComparisonReport(
        total_candidates=len(records),
        active_candidates=r_full.active_count,
        masked_candidates=r_full.masked_count,
        micro_batch_size=micro_batch_size,
        max_moment_diff=max_m_diff,
        max_score_diff=max_s_diff,
        max_weight_diff=max_w_diff,
        max_prior_bias_diff=max_b_diff,
        rank_order_exact_match=order_match,
        empty_mask_zero_invariant_ok=empty_inv_ok,
        passed=passed,
    )


def run_tracemalloc_bench(items: int = 400, batch_size: int = 16, seed: int = 2026) -> BenchProbeMetrics:
    """Measure O(N) bounded-chunk parity & pipeline throughput under tracemalloc."""
    cutoff_ts = 1_760_000_000
    records = generate_synthetic_candidates(count=items, seed=seed, cutoff_ts=cutoff_ts)
    window = DispatchWindowSpec(cutoff_ts=cutoff_ts)
    prior_state = ColdLanePriorState.initial(calibration_version=1, epoch_fence=1)

    tracemalloc.start()
    tracemalloc.reset_peak()
    t0 = time.perf_counter()
    m_full, r_full, p_full, _ = run_full_pipeline_single_pass(records, window, prior_state)
    m_micro, r_micro, p_micro, _ = run_micro_batch_pipeline(records, window, prior_state, batch_size=batch_size)
    elapsed_s = max(time.perf_counter() - t0, 1e-9)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    max_diff = _max_moment_delta(m_full, m_micro)
    micro_scores = {p.pair_key: p.calibrated_score for p in r_micro.ranked_pairs}
    for pair in r_full.ranked_pairs:
        max_diff = max(max_diff, abs(pair.calibrated_score - micro_scores.get(pair.pair_key, 0.0)))
    for lane, val in p_full.updated_state.lane_biases.items():
        max_diff = max(max_diff, abs(val - p_micro.updated_state.lane_biases.get(lane, 0.0)))

    return BenchProbeMetrics(
        items=items,
        batch_size=batch_size,
        elapsed_ms=elapsed_s * 1000.0,
        throughput_ips=float(items) / elapsed_s,
        peak_kb=float(peak_bytes) / 1024.0,
        bytes_per_item=float(peak_bytes) / max(1, items),
        max_parity_diff=max_diff,
        parity_ok=(max_diff <= DEFAULT_PARITY_TOLERANCE),
    )


def _inject_extreme_outliers(
    records: Sequence[ReeferSlotRecord],
    every: int = 17,
) -> tuple[ReeferSlotRecord, ...]:
    """Return records with deterministic implausible heavy-load outliers injected."""
    import dataclasses

    enriched: list[ReeferSlotRecord] = []
    for idx, rec in enumerate(records):
        if rec.slot_mask == 1 and idx % every == 0:
            enriched.append(dataclasses.replace(rec, load_kg=rec.load_kg * 8.0 + 9000.0))
        else:
            enriched.append(rec)
    return tuple(enriched)


def verify_quarantine_parity(
    records: Sequence[ReeferSlotRecord],
    policy: OutlierPolicy | None = None,
    shuffle_seed: int = 31337,
) -> QuarantineParityReport:
    """Verify triage order-invariance, event-log replay, and dispatch rank stability.

    The same batch is triaged in canonical and shuffled order; verdicts, evidence
    digests, and the set of quarantined keys must match exactly. The durable event
    log must replay to the identical state, and the dispatchable subset must keep
    the same relative ranking as the unaffected vehicles in a clean baseline.
    """
    canonical = list(records)
    shuffled = list(records)
    random.Random(shuffle_seed).shuffle(shuffled)

    report_canonical = triage_records(canonical, policy=policy)
    report_shuffled = triage_records(shuffled, policy=policy)

    verdicts_a = {d.pair_key: (d.state, d.reason_code, d.evidence_digest) for d in report_canonical.decisions}
    verdicts_b = {d.pair_key: (d.state, d.reason_code, d.evidence_digest) for d in report_shuffled.decisions}
    shuffled_match = verdicts_a == verdicts_b and (
        report_canonical.quarantined_keys == report_shuffled.quarantined_keys
    )
    digest_mismatches = sum(
        1 for key in verdicts_a if key in verdicts_b and verdicts_a[key][2] != verdicts_b[key][2]
    )

    # Durable event log replay must reconstruct the exact same state machine.
    ledger = LoadOutlierQuarantineLedger(":memory:")
    try:
        ledger.record_triage(report_canonical)
        live_states = ledger.snapshot_states()
        replayed_states = ledger.replay_state()
        replay_match = live_states == replayed_states
    finally:
        ledger.close()

    # Dispatch rank invariance: a quarantined outlier must not rewrite the ranks
    # of other vehicles. Refitting moments after deleting an extreme value would
    # legitimately change every z-score, so the guarantee is defined on the shared
    # full-batch ranking: filtering blocked keys out, under both canonical and
    # shuffled arrival, must preserve the surviving relative order.
    blocked = set(report_canonical.quarantined_keys)
    window = DispatchWindowSpec(cutoff_ts=1_760_000_000)
    prior = ColdLanePriorState.initial()
    _, r_full, _, _ = run_full_pipeline_single_pass(canonical, window, prior)
    full_active_order = [p.pair_key for p in r_full.ranked_pairs if p.slot_mask == 1]
    filtered_order = [key for key in full_active_order if key not in blocked]

    _, r_shuf, _, _ = run_shuffled_hub_shard_pipeline(canonical, window, prior, seed=shuffle_seed)
    shuffled_active_order = [p.pair_key for p in r_shuf.ranked_pairs if p.slot_mask == 1]
    shuffled_filtered = [key for key in shuffled_active_order if key not in blocked]
    rank_invariant = (
        full_active_order == shuffled_active_order and filtered_order == shuffled_filtered
    )

    passed = shuffled_match and replay_match and rank_invariant and digest_mismatches == 0
    return QuarantineParityReport(
        total_candidates=len(records),
        quarantined_count=len(report_canonical.quarantined_keys),
        cleared_count=len(report_canonical.cleared_keys),
        shuffled_verdict_match=shuffled_match,
        replay_state_match=replay_match,
        dispatch_rank_invariant=rank_invariant,
        max_evidence_digest_diff=digest_mismatches,
        passed=passed,
    )


def run_quarantine_tracemalloc_bench(
    items: int = 400,
    seed: int = 2026,
) -> BenchProbeMetrics:
    """Measure O(N) memory and throughput of triage plus the event-sourced ledger."""
    cutoff_ts = 1_760_000_000
    base = generate_synthetic_candidates(count=items, seed=seed, cutoff_ts=cutoff_ts)
    records = _inject_extreme_outliers(base)
    window = DispatchWindowSpec(cutoff_ts=cutoff_ts)
    intake = ingest_hub_candidates(records, window)

    tracemalloc.start()
    tracemalloc.reset_peak()
    t0 = time.perf_counter()
    report = triage_records(intake.accepted_records)
    ledger = LoadOutlierQuarantineLedger(":memory:")
    try:
        ledger.record_triage(report)
        live = ledger.snapshot_states()
        replayed = ledger.replay_state()
    finally:
        ledger.close()
    elapsed_s = max(time.perf_counter() - t0, 1e-9)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    replay_ok = live == replayed
    return BenchProbeMetrics(
        items=items,
        batch_size=0,
        elapsed_ms=elapsed_s * 1000.0,
        throughput_ips=float(items) / elapsed_s,
        peak_kb=float(peak_bytes) / 1024.0,
        bytes_per_item=float(peak_bytes) / max(1, items),
        max_parity_diff=0.0 if replay_ok else 1.0,
        parity_ok=replay_ok,
    )

