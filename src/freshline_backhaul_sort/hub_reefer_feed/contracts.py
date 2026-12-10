"""Contracts for hub reefer candidate intake, empty-pallet masking, and dispatch fencing."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Any

DEFAULT_MISSING_SENTINEL: float = -999.0
MAX_SANE_TEMP_C: float = 65.0
MIN_SANE_TEMP_C: float = -60.0


class FeedFenceError(ValueError):
    """Raised when candidate records violate dispatch window or schema invariants."""


@dataclass(frozen=True)
class DispatchWindowSpec:
    """Temporal and sentinel bounds for a hub backhaul matching window."""

    cutoff_ts: int
    max_lookback_s: int = 86400 * 7
    missing_sentinel: float = DEFAULT_MISSING_SENTINEL
    reject_future_records: bool = True

    def __post_init__(self) -> None:
        if self.cutoff_ts <= 0:
            raise FeedFenceError("cutoff_ts must be positive epoch seconds")
        if self.max_lookback_s <= 0:
            raise FeedFenceError("max_lookback_s must be positive")


@dataclass(frozen=True)
class ReeferSlotRecord:
    """Single cold-chain reefer pallet slot candidate for backhaul cargo pairing."""

    hub_code: str
    lane_id: str
    reefer_id: str
    cargo_id: str
    slot_index: int
    dispatch_epoch_s: int
    telemetry_ts: int
    temp_c: float
    target_temp_c: float
    load_kg: float
    distance_km: float
    base_affinity: float
    empty_pallet: bool = False
    slot_mask: int = 1
    excursion_dwell_min: float = 0.0

    def canonical_key(self) -> tuple[str, str, int, str, str, int]:
        """Return deterministic ordering key independent of arrival order."""
        return (
            self.hub_code,
            self.lane_id,
            self.dispatch_epoch_s,
            self.reefer_id,
            self.cargo_id,
            self.slot_index,
        )

    def pair_key(self) -> str:
        """Stable identifier for a reefer-cargo-slot pairing candidate."""
        return f"{self.hub_code}:{self.lane_id}:{self.reefer_id}:{self.cargo_id}:{self.slot_index}"

    def sanitized_copy(self, active_mask: int) -> ReeferSlotRecord:
        """Zero out numerical payloads when a slot is masked inactive."""
        if active_mask == 1:
            return replace(
                self,
                temp_c=float(self.temp_c),
                target_temp_c=float(self.target_temp_c),
                load_kg=float(self.load_kg),
                distance_km=float(self.distance_km),
                base_affinity=float(self.base_affinity),
                empty_pallet=False,
                slot_mask=1,
                excursion_dwell_min=max(0.0, float(self.excursion_dwell_min)),
            )
        return replace(
            self,
            temp_c=0.0,
            target_temp_c=0.0,
            load_kg=0.0,
            distance_km=0.0,
            base_affinity=0.0,
            empty_pallet=True,
            slot_mask=0,
            excursion_dwell_min=0.0,
        )


@dataclass(frozen=True)
class HubCandidateBatch:
    """Canonicalized micro-batch of backhaul slot records."""

    batch_id: str
    batch_index: int
    records: tuple[ReeferSlotRecord, ...]
    active_count: int
    masked_count: int


@dataclass(frozen=True)
class FeedIntakeSummary:
    """Audit summary of ingested, masked, and fenced candidate records."""

    total_received: int
    accepted_records: tuple[ReeferSlotRecord, ...]
    active_count: int
    masked_empty_count: int
    fenced_future_ids: tuple[str, ...] = field(default_factory=tuple)
    stale_dropped_ids: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_received": self.total_received,
            "accepted_count": len(self.accepted_records),
            "active_count": self.active_count,
            "masked_empty_count": self.masked_empty_count,
            "fenced_future_count": len(self.fenced_future_ids),
            "stale_dropped_count": len(self.stale_dropped_ids),
            "fenced_future_ids": list(self.fenced_future_ids),
        }


def is_finite_number(value: float) -> bool:
    """Return True if value is a finite real number."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
