"""Unit tests for coordinator, CLI commands, and ThreadingHTTPServer API routes."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from freshline_backhaul_sort.cli import (
    run_bench_command,
    run_demo_command,
    run_fault_replay_command,
)
from freshline_backhaul_sort.coordinator import BackhaulSortCoordinator
from freshline_backhaul_sort.http_api import ApiDispatchRouter, create_http_server
from freshline_backhaul_sort.lane_parity_probe import generate_synthetic_candidates


def _candidate_dicts(count: int = 8) -> list[dict[str, object]]:
    recs = generate_synthetic_candidates(count=count, seed=19, cutoff_ts=1_760_000_000)
    return [
        {
            "hub_code": r.hub_code,
            "lane_id": r.lane_id,
            "reefer_id": r.reefer_id,
            "cargo_id": r.cargo_id,
            "slot_index": r.slot_index,
            "dispatch_epoch_s": r.dispatch_epoch_s,
            "telemetry_ts": r.telemetry_ts,
            "temp_c": r.temp_c,
            "target_temp_c": r.target_temp_c,
            "load_kg": r.load_kg,
            "distance_km": r.distance_km,
            "base_affinity": r.base_affinity,
            "empty_pallet": r.empty_pallet,
            "slot_mask": r.slot_mask,
            "excursion_dwell_min": r.excursion_dwell_min,
        }
        for r in recs
    ]


class TestCliAndHttpApi(unittest.TestCase):
    def test_router_healthz_routes_and_unknown_404(self) -> None:
        coord = BackhaulSortCoordinator(":memory:")
        try:
            router = ApiDispatchRouter(coord)
            code, health = router.handle_request("GET", "/healthz")
            self.assertEqual(int(code), 200)
            self.assertEqual(health["status"], "ok")

            code_r, routes = router.handle_request("GET", "/routes")
            self.assertEqual(int(code_r), 200)
            self.assertGreaterEqual(len(routes["routes"]), 5)

            code_404, missing = router.handle_request("GET", "/no-such-route")
            self.assertEqual(int(code_404), 404)
            self.assertEqual(missing["error"], "not_found")
        finally:
            coord.close()

    def test_router_sort_rank_idempotency_conflict_and_rollback(self) -> None:
        coord = BackhaulSortCoordinator(":memory:")
        try:
            router = ApiDispatchRouter(coord)
            body = json.dumps(
                {
                    "candidates": _candidate_dicts(10),
                    "cutoff_ts": 1_760_000_000,
                    "batch_size": 4,
                    "idempotency_key": "api-idem-01",
                    "expected_lock_rev": 1,
                }
            ).encode("utf-8")
            code1, res1 = router.handle_request("POST", "/api/v1/sort-rank", body)
            self.assertEqual(int(code1), 200)
            self.assertEqual(res1["commit"]["version_id"], 2)

            code_rep, res_rep = router.handle_request("POST", "/api/v1/sort-rank", body)
            self.assertEqual(int(code_rep), 200)
            self.assertTrue(res_rep["commit"]["replayed"])

            stale_body = json.dumps(
                {
                    "candidates": _candidate_dicts(10),
                    "cutoff_ts": 1_760_000_000,
                    "idempotency_key": "api-stale-lock",
                    "expected_lock_rev": 1,
                }
            ).encode("utf-8")
            code_409, _ = router.handle_request("POST", "/api/v1/sort-rank", stale_body)
            self.assertEqual(int(code_409), 409)

            rb_body = json.dumps({"target_version_id": 1, "expected_lock_rev": 2}).encode("utf-8")
            code_rb, rb_res = router.handle_request("POST", "/api/v1/coldlane/rollback", rb_body)
            self.assertEqual(int(code_rb), 200)
            self.assertEqual(rb_res["restored_version_id"], 1)
        finally:
            coord.close()

    def test_router_parity_verify_endpoint(self) -> None:
        coord = BackhaulSortCoordinator(":memory:")
        try:
            router = ApiDispatchRouter(coord)
            body = json.dumps(
                {
                    "candidates": _candidate_dicts(14),
                    "cutoff_ts": 1_760_000_000,
                    "micro_batch_size": 3,
                }
            ).encode("utf-8")
            code, res = router.handle_request("POST", "/api/v1/parity/verify", body)
            self.assertEqual(int(code), 200)
            self.assertTrue(res["passed"])
        finally:
            coord.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        coord = BackhaulSortCoordinator(":memory:")
        server = create_http_server("127.0.0.1", 0, coord)
        port = int(server.server_port)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            coord.close()

    def test_cli_demo_and_bench_commands(self) -> None:
        demo_out = run_demo_command(count=16)
        self.assertTrue(demo_out["parity"]["passed"])
        self.assertEqual(demo_out["journal_mode"], "wal")

        bench_out = run_bench_command(items=100, batch_size=10)
        self.assertTrue(bench_out["metrics"]["parity_ok"])

    def test_cli_fault_replay_all_scenarios_pass(self) -> None:
        out = run_fault_replay_command()
        self.assertTrue(out["all_passed"])
        self.assertTrue(all(out["scenario_results"].values()))


if __name__ == "__main__":
    unittest.main()
