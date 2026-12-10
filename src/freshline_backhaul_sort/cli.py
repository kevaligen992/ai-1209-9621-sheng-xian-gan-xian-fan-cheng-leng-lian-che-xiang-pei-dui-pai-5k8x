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
    run_quarantine_tracemalloc_bench,
    run_tracemalloc_bench,
)
from .http_api import serve_forever


def _extreme_outlier_batch(count: int = 10) -> list[dict[str, object]]:
    """Build a normal backhaul batch plus one implausibly heavy outlier slot."""
    from freshline_backhaul_sort.hub_reefer_feed import ReeferSlotRecord

    records: list[ReeferSlotRecord] = []
    cutoff_ts = 1_760_000_000
    for idx in range(count - 1):
        records.append(
            ReeferSlotRecord(
                hub_code="WH-CENT-02",
                lane_id="WH-GZ-FROZEN",
                reefer_id=f"RF-{idx:03d}",
                cargo_id=f"CG-{idx:05d}",
                slot_index=idx,
                dispatch_epoch_s=cutoff_ts + 1800,
                telemetry_ts=cutoff_ts - 600,
                temp_c=-18.0,
                target_temp_c=-18.0,
                load_kg=1000.0 + 25 * idx,
                distance_km=760.0,
                base_affinity=0.7,
            )
        )
    records.append(
        ReeferSlotRecord(
            hub_code="WH-CENT-02",
            lane_id="WH-GZ-FROZEN",
            reefer_id="RF-BAD",
            cargo_id="CG-OUTLIER",
            slot_index=count - 1,
            dispatch_epoch_s=cutoff_ts + 1800,
            telemetry_ts=cutoff_ts - 600,
            temp_c=-18.0,
            target_temp_c=-18.0,
            load_kg=12000.0,
            distance_km=760.0,
            base_affinity=0.7,
        )
    )
    return [
        {
            "hub_code": r.hub_code, "lane_id": r.lane_id, "reefer_id": r.reefer_id,
            "cargo_id": r.cargo_id, "slot_index": r.slot_index,
            "dispatch_epoch_s": r.dispatch_epoch_s, "telemetry_ts": r.telemetry_ts,
            "temp_c": r.temp_c, "target_temp_c": r.target_temp_c,
            "load_kg": r.load_kg, "distance_km": r.distance_km,
            "base_affinity": r.base_affinity, "empty_pallet": r.empty_pallet,
            "slot_mask": r.slot_mask, "excursion_dwell_min": r.excursion_dwell_min,
        }
        for r in records
    ]


def run_quarantine_demo_command() -> dict[str, Any]:
    """Demo outlier quarantine, supplemental-evidence release, and reconciliation."""
    cutoff_ts = 1_760_000_000
    candidates = _extreme_outlier_batch()
    coord = BackhaulSortCoordinator(":memory:")
    try:
        first = coord.sort_and_calibrate(
            candidates=candidates,
            cutoff_ts=cutoff_ts,
            idempotency_key="quarantine-demo-v1",
            expected_lock_rev=1,
        )
        quarantined = list(first["quarantine"]["quarantined_pair_keys"])
        initial_dispatch = [row["pair_key"] for row in first["dispatch_list"]]

        releases: list[dict[str, Any]] = []
        for idx, pair_key in enumerate(quarantined):
            releases.append(
                coord.release_quarantine(
                    pair_key=pair_key,
                    evidence={"recalibrated_load_kg": 1010.0, "scale_ticket": f"TKT-{idx}"},
                    idempotency_key=f"quarantine-release-{idx}",
                )
            )

        second = coord.sort_and_calibrate(
            candidates=candidates,
            cutoff_ts=cutoff_ts,
            idempotency_key="quarantine-demo-v2",
            expected_lock_rev=2,
        )
        final_dispatch = [row["pair_key"] for row in second["dispatch_list"]]
        status = coord.quarantine.status_summary().to_dict()
    finally:
        coord.close()

    return {
        "mode": "quarantine-demo",
        "initial_quarantined_keys": quarantined,
        "initial_dispatch_count": len(initial_dispatch),
        "release_receipts": releases,
        "final_dispatch_count": len(final_dispatch),
        "reconciliation": second["quarantine"]["reconciliation"],
        "quarantine_status": status,
        "release_recorded_once": status["release_event_count"] == len(quarantined),
    }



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


def run_quarantine_bench_command(items: int = 400) -> dict[str, Any]:
    """Run bounded-memory tracemalloc probe for triage and the quarantine ledger."""
    metrics = run_quarantine_tracemalloc_bench(items=items, seed=2026)
    return {"mode": "quarantine-bench", "metrics": metrics.to_dict()}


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

    p_qbench = sub.add_parser("quarantine-bench", help="Run triage & quarantine ledger memory benchmark")
    p_qbench.add_argument("--items", type=int, default=400, help="Workload item count")

    sub.add_parser("fault-replay", help="Replay lock conflict, rollback, and fence faults")

    sub.add_parser("quarantine-demo", help="Demo outlier quarantine, evidence release, and reconciliation")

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

    if args.command == "quarantine-bench":
        output = run_quarantine_bench_command(items=args.items)
        print(json.dumps(output, indent=2, sort_keys=True, ensure_ascii=False))
        return 0 if output["metrics"]["parity_ok"] else 1

    if args.command == "fault-replay":
        output = run_fault_replay_command()
        print(json.dumps(output, indent=2, sort_keys=True, ensure_ascii=False))
        return 0 if output["all_passed"] else 1

    if args.command == "quarantine-demo":
        output = run_quarantine_demo_command()
        print(json.dumps(output, indent=2, sort_keys=True, ensure_ascii=False))
        return 0 if output["reconciliation"]["consistent"] and output["release_recorded_once"] else 1

    if args.command == "serve":
        serve_forever(host=args.host, port=args.port, db_path=args.db)
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
