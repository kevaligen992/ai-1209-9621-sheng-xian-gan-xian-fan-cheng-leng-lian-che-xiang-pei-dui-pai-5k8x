"""Multi-station parity verification and bounded-memory tracemalloc benchmark probe."""

from .contracts import (
    BenchProbeMetrics,
    DEFAULT_PARITY_TOLERANCE,
    FaultReplayOutcome,
    ParityComparisonReport,
    QuarantineParityReport,
)
from .service import (
    generate_synthetic_candidates,
    run_full_pipeline_single_pass,
    run_micro_batch_pipeline,
    run_quarantine_tracemalloc_bench,
    run_shuffled_hub_shard_pipeline,
    run_tracemalloc_bench,
    verify_cross_mode_parity,
    verify_quarantine_parity,
)

__all__ = [
    "BenchProbeMetrics",
    "DEFAULT_PARITY_TOLERANCE",
    "FaultReplayOutcome",
    "ParityComparisonReport",
    "QuarantineParityReport",
    "generate_synthetic_candidates",
    "run_full_pipeline_single_pass",
    "run_micro_batch_pipeline",
    "run_quarantine_tracemalloc_bench",
    "run_shuffled_hub_shard_pipeline",
    "run_tracemalloc_bench",
    "verify_cross_mode_parity",
    "verify_quarantine_parity",
]
