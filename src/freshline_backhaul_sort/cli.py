"""Command-line interface for demo, O(N) benchmark, fault replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence

from .coordinator import BackhaulSortCoordinator
from .lane_parity_probe.service import (
    generate_synthetic_candidates,
    run_tracemalloc_bench,
)
from .http_api import serve_forever


def run_demo_command(db_path: str | None = None, count: int = 24) -> dict[str, Any]:
    """Execute an end-to-end multi-hub cold-chain backhaul sorting & prior update demo."""
    cutoff_ts = 1_760_000_000
    candidates = generate_synthetic_candidates(count=count, seed=42, cutoff_ts=cutoff_ts)

    if db_path:
        coord = BackhaulSortCoordinator(db_path=db_path)
        try:
            res = coord.sort_and_calibrate(
                candidates=candidates,
                cutoff_ts=cutoff_ts,
                batch_size=6,
                idempotency_key="cli-demo-commit-01",
                expected_lock_rev=1,
            )
            parity = coord.verify_parity(candidates, cutoff_ts=cutoff_ts, micro_batch_size=5)
            status = coord.status()
        finally:
            coord.close()
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            wal_file = Path(tmpdir) / "demo_ledger.sqlite3"
            coord = BackhaulSortCoordinator(db_path=wal_file)
            try:
                res = coord.sort_and_calibrate(
                    candidates=candidates,
                    cutoff_ts=cutoff_ts,
                    batch_size=6,
                    idempotency_key="cli-demo-commit-01",
                    expected_lock_rev=1,
                )
                parity = coord.verify_parity(candidates, cutoff_ts=cutoff_ts, micro_batch_size=5)
                status = coord.status()
            finally:
                coord.close()

    return {
        "mode": "demo",
        "journal_mode": status["journal_mode"],
        "active_version": status["active_version"],
        "lock_rev": status["lock_rev"],
        "intake": res["intake"],
        "ranking_summary": {
            "active_count": res["ranking"]["active_count"],
            "masked_count": res["ranking"]["masked_count"],
            "weight_sum": res["ranking"]["weight_sum"],
            "top_3_pairs": res["ranking"]["top_pairs"][:3],
        },
        "parity": parity,
        "lane_biases": status["active_state"]["lane_biases"],
    }


def run_bench_command(items: int = 400, batch_size: int = 16) -> dict[str, Any]:
    """Run O(N) bounded-memory tracemalloc and throughput probe."""
    metrics = run_tracemalloc_bench(items=items, batch_size=batch_size, seed=2026)
    return {"mode": "bench", "metrics": metrics.to_dict()}


def run_fault_replay_command() -> dict[str, Any]:
    """Run deterministic fault injection and WAL recovery verification."""
    coord = BackhaulSortCoordinator(":memory:")
    try:
        outcome = coord.run_fault_replay()
    finally:
        coord.close()
    return {"mode": "fault-replay", **outcome.to_dict()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="freshline_backhaul_sort",
        description="Fresh cold-chain trunk backhaul reefer sorting & calibration CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end multi-hub sorting and calibration demo")
    p_demo.add_argument("--db", default=None, help="Optional SQLite WAL file path")
    p_demo.add_argument("--items", type=int, default=24, help="Synthetic candidate count")

    p_bench = sub.add_parser("bench", help="Run tracemalloc O(N) memory & parity benchmark")
    p_bench.add_argument("--items", type=int, default=400, help="Workload item count")
    p_bench.add_argument("--batch-size", type=int, default=16, help="Micro-batch size")

    sub.add_parser("fault-replay", help="Replay lock conflict, rollback, and fence faults")

    p_serve = sub.add_parser("serve", help="Run ThreadingHTTPServer backhaul API")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind address")
    p_serve.add_argument("--port", type=int, default=8000, help="Listen port")
    p_serve.add_argument(
        "--db",
        default=os.environ.get("FRESHLINE_DB_PATH", ":memory:"),
        help="SQLite WAL database path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        output = run_demo_command(db_path=args.db, count=args.items)
        print(json.dumps(output, indent=2, sort_keys=True, ensure_ascii=False))
        return 0 if output["parity"]["passed"] else 1

    if args.command == "bench":
        output = run_bench_command(items=args.items, batch_size=args.batch_size)
        print(json.dumps(output, indent=2, sort_keys=True, ensure_ascii=False))
        return 0 if output["metrics"]["parity_ok"] else 1

    if args.command == "fault-replay":
        output = run_fault_replay_command()
        print(json.dumps(output, indent=2, sort_keys=True, ensure_ascii=False))
        return 0 if output["all_passed"] else 1

    if args.command == "serve":
        serve_forever(host=args.host, port=args.port, db_path=args.db)
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
