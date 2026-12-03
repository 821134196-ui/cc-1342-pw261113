"""A real local HTTP service used as the deployable instance.

Endpoints
    GET /health   liveness, always 200
    GET /warmup   one step of cache warm-up; once all steps complete the
                  cache is loaded and starts a cooldown ("cooling") period
    GET /probe    readiness.  Returns 200 as soon as warm-up completed --
                  deliberately *even while the cache is still cooling* --
                  and reports ``cache_cooling`` so a controller must not
                  treat a single 200 as proof of usable capacity
    GET /work     production traffic; honours a per-instance concurrency
                  limit and can inject a short failure window
    GET /stats    counters, cache state, in-flight requests
    GET /drain    stop accepting new work (instance enters draining phase)

Run as ``python -m rollctl.service``.
"""

from __future__ import annotations

import argparse
import json
import random
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class InstanceState:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.lock = threading.RLock()
        self.started = time.monotonic()

        self.warm_steps_done = 0
        self.warmed_at: float | None = None
        self.cache_ready_at: float | None = None

        self.draining = False
        self.work_total = 0
        self.work_ok = 0
        self.work_fail = 0
        self.work_rejected = 0
        self.in_flight = 0
        self._slots = threading.BoundedSemaphore(args.max_concurrent)

        # fault injection: arm after N successful work requests -- roughly
        # "just after the new generation started taking real traffic" -- for
        # a bounded duration, i.e. a short failure.
        self.fault_until: float | None = None
        self.fault_armed_after = args.fault_after  # <0 disables

        self._recent: list[tuple[float, bool]] = []

    # -- cache ----------------------------------------------------------
    def cache_cooling(self) -> bool:
        if self.cache_ready_at is None:
            return False
        return time.monotonic() < self.cache_ready_at

    def warmup_complete(self) -> bool:
        return self.warmed_at is not None

    def do_warm_step(self) -> tuple[bool, int]:
        with self.lock:
            if self.warmed_at is not None:
                return True, self.warm_steps_done
        time.sleep(self.args.warmup_step_seconds)
        with self.lock:
            self.warm_steps_done += 1
            if self.warm_steps_done >= self.args.warmup_steps:
                now = time.monotonic()
                self.warmed_at = now
                self.cache_ready_at = now + self.args.cache_cooldown_seconds
            return self.warmed_at is not None, self.warm_steps_done

    # -- fault ----------------------------------------------------------
    def fault_active(self) -> bool:
        return self.fault_until is not None and time.monotonic() < self.fault_until

    def record_recent(self, ok: bool) -> None:
        now = time.monotonic()
        with self.lock:
            self._recent.append((now, ok))
            if len(self._recent) > 2048:
                self._recent = self._recent[-2048:]

    def snapshot(self) -> dict:
        now = time.monotonic()
        with self.lock:
            live = [(t, ok) for (t, ok) in self._recent if t >= now - 3.0]
            ready_in = None
            if self.cache_ready_at is not None:
                ready_in = max(0.0, self.cache_ready_at - now)
            return {
                "name": self.args.name,
                "now": now,
                "uptime": now - self.started,
                "warmup_complete": self.warmed_at is not None,
                "warm_steps": self.warm_steps_done,
                "cache_cooling": self.cache_cooling(),
                "cache_ready_in": ready_in,
                "draining": self.draining,
                "work_total": self.work_total,
                "work_ok": self.work_ok,
                "work_fail": self.work_fail,
                "work_rejected": self.work_rejected,
                "in_flight": self.in_flight,
                "max_concurrent": self.args.max_concurrent,
                "recent_total": len(live),
                "recent_ok": sum(1 for _, ok in live if ok),
                "fault_active": self.fault_active(),
            }


def _make_handler(state: InstanceState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:  # keep test output clean
            pass

        def _send(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send(200, {"ok": True})
            elif path == "/warmup":
                self._warmup()
            elif path == "/probe":
                self._probe()
            elif path == "/work":
                self._work()
            elif path == "/stats":
                self._send(200, state.snapshot())
            elif path == "/drain":
                with state.lock:
                    state.draining = True
                self._send(200, {"ok": True, "draining": True})
            elif path == "/undrain":
                with state.lock:
                    state.draining = False
                self._send(200, {"ok": True, "draining": False})
            else:
                self._send(404, {"ok": False, "error": "not_found"})

        def _warmup(self) -> None:
            done, steps = state.do_warm_step()
            self._send(200, {
                "ok": True,
                "warmup_complete": done,
                "warm_steps": steps,
                "cache_cooling": state.cache_cooling(),
            })

        def _probe(self) -> None:
            stats = state.snapshot()
            # Warm-up finished and not draining -> 200 even while cooling.
            ok = stats["warmup_complete"] and not stats["draining"]
            self._send(200 if ok else 503, {
                "ok": ok,
                "warmup_complete": stats["warmup_complete"],
                "cache_cooling": stats["cache_cooling"],
                "cache_ready_in": stats["cache_ready_in"],
                "in_flight": stats["in_flight"],
                "max_concurrent": stats["max_concurrent"],
                "draining": stats["draining"],
            })

        def _work(self) -> None:
            with state.lock:
                if state.draining:
                    state.work_rejected += 1
                    self._send(503, {"ok": False, "reason": "draining"})
                    return
                if state.warmed_at is None:
                    state.work_rejected += 1
                    self._send(503, {"ok": False, "reason": "not_warmed"})
                    return
            if not state._slots.acquire(blocking=False):
                with state.lock:
                    state.work_rejected += 1
                self._send(503, {"ok": False, "reason": "overloaded"})
                return
            try:
                with state.lock:
                    state.in_flight += 1
                    cooling = state.cache_cooling()
                delay = state.args.base_latency_seconds
                if cooling:
                    delay += state.args.cache_miss_penalty_seconds
                delay += random.uniform(0, state.args.latency_jitter_seconds)
                time.sleep(delay)

                with state.lock:
                    fail = state.fault_active()
                    if not fail and state.fault_armed_after >= 0 \
                            and state.work_ok >= state.fault_armed_after \
                            and state.fault_until is None:
                        # start a short failure window now
                        state.fault_until = time.monotonic() + state.args.fault_duration_seconds
                        fail = True
                    state.work_total += 1
                    if fail:
                        state.work_fail += 1
                    else:
                        state.work_ok += 1
                    state.in_flight -= 1
                state.record_recent(not fail)
                self._send(500 if fail else 200, {
                    "ok": not fail,
                    "cache_cooling": cooling,
                    "reason": "injected_fault" if fail else None,
                })
            finally:
                state._slots.release()

    return Handler


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--warmup-steps", type=int, default=3)
    p.add_argument("--warmup-step-seconds", type=float, default=0.15)
    p.add_argument("--cache-cooldown-seconds", type=float, default=2.0)
    p.add_argument("--cache-miss-penalty-seconds", type=float, default=0.08)
    p.add_argument("--base-latency-seconds", type=float, default=0.02)
    p.add_argument("--latency-jitter-seconds", type=float, default=0.01)
    p.add_argument("--max-concurrent", type=int, default=2)
    p.add_argument("--fault-after", type=int, default=-1,
                   help="arm a short failure after N successful work requests")
    p.add_argument("--fault-duration-seconds", type=float, default=1.0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    state = InstanceState(args)
    server = ThreadingHTTPServer((args.host, args.port), _make_handler(state))
    server.daemon_threads = True
    port = server.server_address[1]
    # Print the bound port for the parent process to discover.
    print(json.dumps({"port": port, "name": args.name}), flush=True)
    try:
        server.serve_forever(poll_interval=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
