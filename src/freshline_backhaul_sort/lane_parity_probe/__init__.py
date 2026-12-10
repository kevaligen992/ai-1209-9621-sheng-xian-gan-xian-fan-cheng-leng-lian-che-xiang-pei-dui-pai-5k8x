"""Multi-station parity verification and bounded-memory tracemalloc benchmark probe."""

from .contracts import (
    BenchProbeMetrics,
    DEFAULT_PARITY_TOLERANCE,
    FaultReplayOutcome,
    ParityComparisonReport,
)
from .service import (
    generate_synthetic_candidates,
    run_full_pipeline_single_pass,
    run_micro_batch_pipeline,
    run_shuffled_hub_shard_pipeline,
    run_tracemalloc_bench,
    verify_cross_mode_parity,
)

__all__ = [
    "BenchProbeMetrics",
    "DEFAULT_PARITY_TOLERANCE",
    "FaultReplayOutcome",
    "ParityComparisonReport",
    "generate_synthetic_candidates",
    "run_full_pipeline_single_pass",
    "run_micro_batch_pipeline",
    "run_shuffled_hub_shard_pipeline",
    "run_tracemalloc_bench",
    "verify_cross_mode_parity",
]
