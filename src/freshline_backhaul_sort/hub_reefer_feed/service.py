"""Candidate intake, temporal cutoff fencing, empty-pallet sanitization, and batch slicing."""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Mapping, Sequence

from .contracts import (
    DEFAULT_MISSING_SENTINEL,
    MAX_SANE_TEMP_C,
    MIN_SANE_TEMP_C,
    DispatchWindowSpec,
    FeedFenceError,
    FeedIntakeSummary,
    HubCandidateBatch,
    ReeferSlotRecord,
    is_finite_number,
)


def _is_sentinel(value: float, sentinel: float) -> bool:
    if not is_finite_number(value):
        return True
    return math.isclose(float(value), sentinel, rel_tol=0.0, abs_tol=1e-9)


def is_slot_masked(record: ReeferSlotRecord, missing_sentinel: float = DEFAULT_MISSING_SENTINEL) -> bool:
    """Determine whether a candidate slot is empty, probe-faulted, or masked inactive."""
    if record.empty_pallet or record.slot_mask == 0:
        return True
    if _is_sentinel(record.temp_c, missing_sentinel) or _is_sentinel(record.target_temp_c, missing_sentinel):
        return True
    if _is_sentinel(record.load_kg, missing_sentinel) or _is_sentinel(record.distance_km, missing_sentinel):
        return True
    if not is_finite_number(record.base_affinity) or not is_finite_number(record.excursion_dwell_min):
        return True
    if record.load_kg <= 0.0 or record.distance_km <= 0.0:
        return True
    if record.temp_c < MIN_SANE_TEMP_C or record.temp_c > MAX_SANE_TEMP_C:
        return True
    if record.target_temp_c < MIN_SANE_TEMP_C or record.target_temp_c > MAX_SANE_TEMP_C:
        return True
    return False


def record_from_mapping(raw: Mapping[str, object]) -> ReeferSlotRecord:
    """Parse and validate a dict payload into a ReeferSlotRecord."""
    required = (
        "hub_code",
        "lane_id",
        "reefer_id",
        "cargo_id",
        "slot_index",
        "dispatch_epoch_s",
        "telemetry_ts",
        "temp_c",
        "target_temp_c",
        "load_kg",
        "distance_km",
        "base_affinity",
    )
    missing = [key for key in required if key not in raw]
    if missing:
        raise FeedFenceError(f"missing candidate fields: {', '.join(missing)}")
    return ReeferSlotRecord(
        hub_code=str(raw["hub_code"]).strip(),
        lane_id=str(raw["lane_id"]).strip(),
        reefer_id=str(raw["reefer_id"]).strip(),
        cargo_id=str(raw["cargo_id"]).strip(),
        slot_index=int(raw["slot_index"]),
        dispatch_epoch_s=int(raw["dispatch_epoch_s"]),
        telemetry_ts=int(raw["telemetry_ts"]),
        temp_c=float(raw["temp_c"]),
        target_temp_c=float(raw["target_temp_c"]),
        load_kg=float(raw["load_kg"]),
        distance_km=float(raw["distance_km"]),
        base_affinity=float(raw["base_affinity"]),
        empty_pallet=bool(raw.get("empty_pallet", False)),
        slot_mask=int(raw.get("slot_mask", 1)),
        excursion_dwell_min=float(raw.get("excursion_dwell_min", 0.0)),
    )


def _validate_identity_fields(record: ReeferSlotRecord) -> None:
    if not record.hub_code or not record.lane_id or not record.reefer_id or not record.cargo_id:
        raise FeedFenceError("hub_code, lane_id, reefer_id, and cargo_id must be non-empty")
    if record.slot_index < 0:
        raise FeedFenceError(f"negative slot_index for {record.pair_key()}")
    if record.dispatch_epoch_s <= 0 or record.telemetry_ts <= 0:
        raise FeedFenceError(f"timestamps must be positive for {record.pair_key()}")


def canonicalize_candidates(records: Iterable[ReeferSlotRecord]) -> tuple[ReeferSlotRecord, ...]:
    """Sort records into canonical dispatch order and deduplicate identical slot keys."""
    deduped: dict[tuple[str, str, int, str, str, int], ReeferSlotRecord] = {}
    for rec in records:
        key = rec.canonical_key()
        prev = deduped.get(key)
        if prev is None or rec.telemetry_ts >= prev.telemetry_ts:
            deduped[key] = rec
    ordered_keys = sorted(deduped.keys())
    return tuple(deduped[k] for k in ordered_keys)


def ingest_hub_candidates(
    records: Sequence[ReeferSlotRecord | Mapping[str, object]],
    window: DispatchWindowSpec,
) -> FeedIntakeSummary:
    """Enforce temporal cutoff fence, mask empty/faulted slots, and canonicalize order."""
    accepted: list[ReeferSlotRecord] = []
    fenced_future: list[str] = []
    stale_dropped: list[str] = []
    min_allowed_ts = window.cutoff_ts - window.max_lookback_s

    for item in records:
        rec = item if isinstance(item, ReeferSlotRecord) else record_from_mapping(item)
        _validate_identity_fields(rec)

        if rec.telemetry_ts > window.cutoff_ts:
            if window.reject_future_records:
                raise FeedFenceError(
                    f"future telemetry leakage blocked for {rec.pair_key()}: "
                    f"telemetry_ts={rec.telemetry_ts} > cutoff_ts={window.cutoff_ts}"
                )
            fenced_future.append(rec.pair_key())
            continue

        if rec.telemetry_ts < min_allowed_ts:
            stale_dropped.append(rec.pair_key())
            continue

        masked = is_slot_masked(rec, window.missing_sentinel)
        sanitized = rec.sanitized_copy(active_mask=0 if masked else 1)
        accepted.append(sanitized)

    canonical = canonicalize_candidates(accepted)
    active_count = sum(1 for r in canonical if r.slot_mask == 1)
    masked_count = len(canonical) - active_count

    return FeedIntakeSummary(
        total_received=len(records),
        accepted_records=canonical,
        active_count=active_count,
        masked_empty_count=masked_count,
        fenced_future_ids=tuple(sorted(fenced_future)),
        stale_dropped_ids=tuple(sorted(stale_dropped)),
    )


def slice_batches(
    records: Sequence[ReeferSlotRecord],
    batch_size: int,
    prefix: str = "hub-slice",
) -> tuple[HubCandidateBatch, ...]:
    """Partition canonicalized candidates into deterministic micro-batches."""
    if batch_size <= 0:
        raise FeedFenceError("batch_size must be >= 1")
    if not records:
        return ()

    canonical = canonicalize_candidates(records)
    batches: list[HubCandidateBatch] = []
    for idx in range(0, len(canonical), batch_size):
        chunk = canonical[idx : idx + batch_size]
        digest_src = "|".join(r.pair_key() for r in chunk).encode("utf-8")
        short_hash = hashlib.sha256(digest_src).hexdigest()[:10]
        active_cnt = sum(1 for r in chunk if r.slot_mask == 1)
        batches.append(
            HubCandidateBatch(
                batch_id=f"{prefix}-{len(batches):04d}-{short_hash}",
                batch_index=len(batches),
                records=chunk,
                active_count=active_cnt,
                masked_count=len(chunk) - active_cnt,
            )
        )
    return tuple(batches)
