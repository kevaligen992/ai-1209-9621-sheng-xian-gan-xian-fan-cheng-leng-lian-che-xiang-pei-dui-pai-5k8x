"""Pure standard library HTTP API server for backhaul sorting and WAL calibration."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any, Callable
from urllib.parse import urlparse

from .coordinator import BackhaulSortCoordinator
from .dispatch_wal_ledger.contracts import (
    IdempotencyConflictError,
    OptimisticLockConflict,
)
from .hub_reefer_feed.contracts import FeedFenceError
from .load_outlier_quarantine.contracts import (
    QuarantineIdempotencyConflict,
    QuarantineLockConflict,
    QuarantineStateError,
)
from .spoilage_bias_gate.contracts import StaleCalibrationFenceError

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness & active calibration head"},
    {"method": "GET", "path": "/routes", "summary": "List registered diagnostic and ranking endpoints"},
    {"method": "GET", "path": "/api/v1/ledger/status", "summary": "Inspect SQLite WAL ledger status"},
    {"method": "POST", "path": "/api/v1/sort-rank", "summary": "Sort backhaul pairs and commit prior update"},
    {"method": "POST", "path": "/api/v1/coldlane/rollback", "summary": "Roll back calibration version"},
    {"method": "POST", "path": "/api/v1/parity/verify", "summary": "Verify cross-mode numerical parity"},
    {"method": "GET", "path": "/api/v1/quarantine/status", "summary": "Inspect outlier quarantine ledger and reconciliation state"},
    {"method": "POST", "path": "/api/v1/quarantine/release", "summary": "Release or reject a quarantined slot with supplemental evidence"},
)


class ApiDispatchRouter:
    """Framework-free request router testable directly without network binding."""

    def __init__(self, coordinator: BackhaulSortCoordinator) -> None:
        self.coordinator = coordinator

    def handle_request(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        upper_method = method.upper()

        if upper_method == "GET" and path == "/healthz":
            snap = self.coordinator.status()
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "freshline_backhaul_sort",
                "active_version": snap["active_version"],
                "lock_rev": snap["lock_rev"],
                "epoch_fence": snap["epoch_fence"],
                "journal_mode": snap["journal_mode"],
            }

        if upper_method == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}

        if upper_method == "GET" and path == "/api/v1/ledger/status":
            return HTTPStatus.OK, self.coordinator.status()

        if upper_method == "GET" and path == "/api/v1/quarantine/status":
            return HTTPStatus.OK, self.coordinator.quarantine.status_summary().to_dict()

        if upper_method == "POST":
            try:
                payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)}
            if not isinstance(payload, dict):
                return HTTPStatus.BAD_REQUEST, {"error": "invalid_payload", "detail": "JSON object required"}

            return self._dispatch_post(path, payload)

        return HTTPStatus.NOT_FOUND, {"error": "not_found", "path": path, "method": upper_method}

    def _dispatch_post(self, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            if path == "/api/v1/sort-rank":
                candidates = payload.get("candidates")
                if not isinstance(candidates, list):
                    return HTTPStatus.BAD_REQUEST, {"error": "missing_candidates", "detail": "candidates list required"}
                cutoff_ts = int(payload.get("cutoff_ts", 1_760_000_000))
                batch_size = int(payload.get("batch_size", 8))
                idem_key = str(payload.get("idempotency_key", "")).strip()
                if not idem_key:
                    return HTTPStatus.BAD_REQUEST, {"error": "missing_idempotency_key"}
                lock_rev = payload.get("expected_lock_rev")
                cal_ver = payload.get("calibration_version")
                epoch_fence = payload.get("epoch_fence")
                result = self.coordinator.sort_and_calibrate(
                    candidates=candidates,
                    cutoff_ts=cutoff_ts,
                    batch_size=batch_size,
                    idempotency_key=idem_key,
                    expected_lock_rev=int(lock_rev) if lock_rev is not None else None,
                    calibration_version=int(cal_ver) if cal_ver is not None else None,
                    epoch_fence=int(epoch_fence) if epoch_fence is not None else None,
                    shard_id=str(payload["shard_id"]) if "shard_id" in payload else None,
                    realized_labels=payload.get("realized_labels"),
                )
                return HTTPStatus.OK, result

            if path == "/api/v1/coldlane/rollback":
                if "target_version_id" not in payload or "expected_lock_rev" not in payload:
                    return HTTPStatus.BAD_REQUEST, {
                        "error": "missing_fields",
                        "detail": "target_version_id and expected_lock_rev are required",
                    }
                outcome = self.coordinator.rollback(
                    target_version_id=int(payload["target_version_id"]),
                    expected_lock_rev=int(payload["expected_lock_rev"]),
                    reason=str(payload.get("reason", "api_rollback")),
                )
                return HTTPStatus.OK, outcome

            if path == "/api/v1/parity/verify":
                candidates = payload.get("candidates")
                if not isinstance(candidates, list):
                    return HTTPStatus.BAD_REQUEST, {"error": "missing_candidates", "detail": "candidates list required"}
                cutoff_ts = int(payload.get("cutoff_ts", 1_760_000_000))
                micro_bs = int(payload.get("micro_batch_size", 3))
                report = self.coordinator.verify_parity(
                    candidates=candidates,
                    cutoff_ts=cutoff_ts,
                    micro_batch_size=micro_bs,
                )
                return HTTPStatus.OK, report

            if path == "/api/v1/quarantine/release":
                pair_key = str(payload.get("pair_key", "")).strip()
                idem_key = str(payload.get("idempotency_key", "")).strip()
                if not pair_key or not idem_key:
                    return HTTPStatus.BAD_REQUEST, {
                        "error": "missing_fields",
                        "detail": "pair_key and idempotency_key are required",
                    }
                evidence = payload.get("evidence")
                if not isinstance(evidence, dict):
                    return HTTPStatus.BAD_REQUEST, {
                        "error": "missing_evidence",
                        "detail": "evidence object required for supplemental verification",
                    }
                lock_rev = payload.get("expected_lock_rev")
                outcome = self.coordinator.release_quarantine(
                    pair_key=pair_key,
                    evidence=evidence,
                    idempotency_key=idem_key,
                    expected_lock_rev=int(lock_rev) if lock_rev is not None else None,
                    release=bool(payload.get("release", True)),
                    reason_code=str(payload["reason_code"]) if "reason_code" in payload else None,
                )
                return HTTPStatus.OK, outcome

            return HTTPStatus.NOT_FOUND, {"error": "not_found", "path": path, "method": "POST"}
        except (OptimisticLockConflict, IdempotencyConflictError, QuarantineLockConflict, QuarantineIdempotencyConflict) as exc:
            return HTTPStatus.CONFLICT, {"error": "ledger_conflict", "detail": str(exc)}
        except (StaleCalibrationFenceError, FeedFenceError, QuarantineStateError, ValueError, KeyError, TypeError) as exc:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "validation_rejected", "detail": str(exc)}


def make_handler_class(router: ApiDispatchRouter) -> type[BaseHTTPRequestHandler]:
    """Bind an ApiDispatchRouter into a stdlib BaseHTTPRequestHandler class."""

    class BackhaulHttpHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _write_json(self, status_code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            status_code, body = router.handle_request("GET", self.path)
            self._write_json(int(status_code), body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(length) if length > 0 else b""
            status_code, body = router.handle_request("POST", self.path, raw_body)
            self._write_json(int(status_code), body)

    return BackhaulHttpHandler


def create_http_server(
    host: str,
    port: int,
    coordinator: BackhaulSortCoordinator,
) -> ThreadingHTTPServer:
    """Instantiate a ThreadingHTTPServer serving the backhaul ranking API."""
    router = ApiDispatchRouter(coordinator)
    handler_cls = make_handler_class(router)
    return ThreadingHTTPServer((host, port), handler_cls)


def serve_forever(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str = ":memory:",
    on_ready: Callable[[int], None] | None = None,
) -> None:
    """Start the HTTP service and block until interrupted."""
    coordinator = BackhaulSortCoordinator(db_path=db_path)
    server = create_http_server(host, port, coordinator)
    if on_ready is not None:
        on_ready(int(server.server_port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        coordinator.close()
