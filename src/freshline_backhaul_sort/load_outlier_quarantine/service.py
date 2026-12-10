"""Robust per-lane load/distance outlier triage with full evidence trails."""

from __future__ import annotations

import hashlib
import json
import math
from statistics import median
from typing import Mapping, Sequence

from freshline_backhaul_sort.hub_reefer_feed.contracts import ReeferSlotRecord

from .contracts import (
    STATE_CLEARED,
    STATE_QUARANTINED,
    ChannelEvidence,
    OutlierPolicy,
    TriageDecision,
    TriageReport,
)

_MAD_CONSISTENCY = 1.4826

# Reason codes make every system-chosen destination auditable.
REASON_HARD_CEILING = "hard_reading_ceiling_breached"
REASON_ROBUST_OUTLIER = "robust_z_cap_exceeded"
REASON_INSUFFICIENT_SAMPLE = "insufficient_lane_sample_outlier"
REASON_CLEARED = "within_lane_baseline"


def _robust_mad_scale(values: Sequence[float], floor: float) -> tuple[float, float]:
    """Return (median, guarded MAD scale) for a lane channel."""
    med = float(median(values))
    abs_devs = [abs(v - med) for v in values]
    scale = max(float(median(abs_devs)) * _MAD_CONSISTENCY, floor)
    return med, scale


def _evidence_digest(decision_payload: Mapping[str, object]) -> str:
    encoded = json.dumps(decision_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _score_channel(
    channel: str,
    value: float,
    med: float,
    scale: float,
    cap: float,
    ceiling: float,
) -> ChannelEvidence:
    robust_z = abs(value - med) / scale if scale > 0.0 else 0.0
    return ChannelEvidence(
        channel=channel,
        observed_value=float(value),
        median=float(med),
        mad_scale=float(scale),
        robust_z=float(robust_z),
        hard_ceiling=float(ceiling),
        hard_ceiling_breached=bool(value > ceiling),
    )


def triage_records(
    records: Sequence[ReeferSlotRecord],
    policy: OutlierPolicy | None = None,
) -> TriageReport:
    """Triage active slots per lane; masked/empty slots never participate.

    The function is order-invariant: lane statistics depend only on the set of
    active (unmasked) records, and outputs are emitted in canonical pair_key order.
    Quarantined slots are identified from baseline statistics but never removed
    from the input, so other vehicles keep their original relative ranking.
    """
    cfg = policy or OutlierPolicy()

    # Group active, finite slots by lane. Masked slots are out of scope entirely.
    by_lane: dict[str, list[ReeferSlotRecord]] = {}
    for rec in sorted(records, key=lambda r: r.canonical_key()):
        if rec.slot_mask == 0 or rec.empty_pallet:
            continue
        if not (math.isfinite(rec.load_kg) and math.isfinite(rec.distance_km)):
            continue
        by_lane.setdefault(rec.lane_id, []).append(rec)

    lane_stats: dict[str, tuple[float, float, float, float]] = {}
    lane_sample_sizes: dict[str, int] = {}
    for lane, lane_recs in by_lane.items():
        loads = [r.load_kg for r in lane_recs]
        dists = [r.distance_km for r in lane_recs]
        load_med, load_scale = _robust_mad_scale(loads, cfg.mad_scale_floor)
        dist_med, dist_scale = _robust_mad_scale(dists, cfg.mad_scale_floor)
        lane_stats[lane] = (load_med, load_scale, dist_med, dist_scale)
        lane_sample_sizes[lane] = len(lane_recs)

    decisions: list[TriageDecision] = []
    cleared: list[str] = []
    quarantined: list[str] = []
    insufficient: list[str] = []

    ordered_active = [r for lane in sorted(by_lane) for r in by_lane[lane]]
    for rec in sorted(ordered_active, key=lambda r: r.pair_key()):
        load_med, load_scale, dist_med, dist_scale = lane_stats[rec.lane_id]
        sample_n = lane_sample_sizes[rec.lane_id]

        load_ev = _score_channel(
            "load_kg", rec.load_kg, load_med, load_scale,
            cfg.robust_z_cap, cfg.hard_absolute_ceiling_kg,
        )
        dist_ev = _score_channel(
            "distance_km", rec.distance_km, dist_med, dist_scale,
            cfg.robust_z_cap, cfg.hard_absolute_ceiling_km,
        )
        max_z = max(load_ev.robust_z, dist_ev.robust_z)

        hard_breach = load_ev.hard_ceiling_breached or dist_ev.hard_ceiling_breached
        robust_breach = max_z > cfg.robust_z_cap
        small_sample = sample_n < cfg.min_lane_sample

        if hard_breach:
            # Physically implausible reading: quarantine regardless of sample size.
            state, reason = STATE_QUARANTINED, REASON_HARD_CEILING
        elif small_sample:
            # Cold lane with too few observations: the MAD scale is unreliable,
            # so an unconfirmed extreme reading is held for supplemental evidence
            # rather than being allowed to bias the whole dispatch batch.
            state, reason = STATE_QUARANTINED, REASON_INSUFFICIENT_SAMPLE
        elif robust_breach:
            state, reason = STATE_QUARANTINED, REASON_ROBUST_OUTLIER
        else:
            state, reason = STATE_CLEARED, REASON_CLEARED

        digest = _evidence_digest(
            {
                "pair_key": rec.pair_key(),
                "lane_id": rec.lane_id,
                "load_kg": rec.load_kg,
                "distance_km": rec.distance_km,
                "load_median": load_ev.median,
                "load_mad_scale": load_ev.mad_scale,
                "load_robust_z": load_ev.robust_z,
                "distance_median": dist_ev.median,
                "distance_mad_scale": dist_ev.mad_scale,
                "distance_robust_z": dist_ev.robust_z,
                "hard_breach": hard_breach,
                "robust_breach": robust_breach,
                "sample_size": sample_n,
                "reason_code": reason,
            }
        )

        decision = TriageDecision(
            pair_key=rec.pair_key(),
            hub_code=rec.hub_code,
            lane_id=rec.lane_id,
            reefer_id=rec.reefer_id,
            cargo_id=rec.cargo_id,
            slot_index=rec.slot_index,
            load_kg=rec.load_kg,
            distance_km=rec.distance_km,
            state=state,
            reason_code=reason,
            load_evidence=load_ev,
            distance_evidence=dist_ev,
            max_robust_z=max_z,
            sample_size=sample_n,
            evidence_digest=digest,
        )
        decisions.append(decision)
        if state == STATE_QUARANTINED:
            quarantined.append(rec.pair_key())
            if reason == REASON_INSUFFICIENT_SAMPLE:
                insufficient.append(rec.pair_key())
        else:
            cleared.append(rec.pair_key())

    return TriageReport(
        decisions=tuple(decisions),
        cleared_keys=tuple(cleared),
        quarantined_keys=tuple(quarantined),
        insufficient_sample_keys=tuple(insufficient),
        lane_sample_sizes=lane_sample_sizes,
    )
