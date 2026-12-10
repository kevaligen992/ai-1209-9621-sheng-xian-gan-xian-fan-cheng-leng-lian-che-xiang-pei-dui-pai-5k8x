"""Distribution hub backhaul candidate intake, fencing, and deterministic slicing."""

from .contracts import (
    DEFAULT_MISSING_SENTINEL,
    DispatchWindowSpec,
    FeedFenceError,
    FeedIntakeSummary,
    HubCandidateBatch,
    ReeferSlotRecord,
)
from .service import (
    canonicalize_candidates,
    ingest_hub_candidates,
    is_slot_masked,
    slice_batches,
)

__all__ = [
    "DEFAULT_MISSING_SENTINEL",
    "DispatchWindowSpec",
    "FeedFenceError",
    "FeedIntakeSummary",
    "HubCandidateBatch",
    "ReeferSlotRecord",
    "canonicalize_candidates",
    "ingest_hub_candidates",
    "is_slot_masked",
    "slice_batches",
]
