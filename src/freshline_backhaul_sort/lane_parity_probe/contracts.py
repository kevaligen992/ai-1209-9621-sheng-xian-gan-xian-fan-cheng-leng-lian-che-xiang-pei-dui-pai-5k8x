"""Contracts for cross-mode parity verification, fault replay, and memory probing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_PARITY_TOLERANCE: float = 1e-12


@dataclass(frozen=True)
class ParityComparisonReport:
    """Comparison summary across full-batch, micro-batch, single-item, and shuffled shards."""

    total_candidates: int
    active_candidates: int
    masked_candidates: int
    micro_batch_size: int
    max_moment_diff: float
    max_score_diff: float
    max_weight_diff: float
    max_prior_bias_diff: float
    rank_order_exact_match: bool
    empty_mask_zero_invariant_ok: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_candidates": self.total_candidates,
            "active_candidates": self.active_candidates,
            "masked_candidates": self.masked_candidates,
            "micro_batch_size": self.micro_batch_size,
            "max_moment_diff": self.max_moment_diff,
            "max_score_diff": self.max_score_diff,
            "max_weight_diff": self.max_weight_diff,
            "max_prior_bias_diff": self.max_prior_bias_diff,
            "rank_order_exact_match": self.rank_order_exact_match,
            "empty_mask_zero_invariant_ok": self.empty_mask_zero_invariant_ok,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class BenchProbeMetrics:
    """Throughput and tracemalloc peak memory metrics for bounded-window execution."""

    items: int
    batch_size: int
    elapsed_ms: float
    throughput_ips: float
    peak_kb: float
    bytes_per_item: float
    max_parity_diff: float
    parity_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "batch_size": self.batch_size,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_ips": round(self.throughput_ips, 2),
            "peak_kb": round(self.peak_kb, 3),
            "bytes_per_item": round(self.bytes_per_item, 2),
            "max_parity_diff": self.max_parity_diff,
            "parity_ok": self.parity_ok,
        }


@dataclass(frozen=True)
class FaultReplayOutcome:
    """Audit outcome for deterministic fault injection and WAL recovery replay."""

    scenario_results: dict[str, bool]
    details: dict[str, str]
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "scenario_results": dict(self.scenario_results),
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class QuarantineParityReport:
    """Order-invariance and bounded-memory report for the outlier quarantine stage."""

    total_candidates: int
    quarantined_count: int
    cleared_count: int
    shuffled_verdict_match: bool
    replay_state_match: bool
    dispatch_rank_invariant: bool
    max_evidence_digest_diff: int
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_candidates": self.total_candidates,
            "quarantined_count": self.quarantined_count,
            "cleared_count": self.cleared_count,
            "shuffled_verdict_match": self.shuffled_verdict_match,
            "replay_state_match": self.replay_state_match,
            "dispatch_rank_invariant": self.dispatch_rank_invariant,
            "max_evidence_digest_diff": self.max_evidence_digest_diff,
            "passed": self.passed,
        }

