"""Real local router tier with capacity control.

The router forwards traffic only to routes the controller has marked
ready, and enforces:

* a per-route concurrency ceiling,
* a total concurrency ceiling across routes,
* exclusion of draining routes from selection and from *formal* capacity.

It records per-route success/latency samples in a sliding window so the
controller can base progression on recently demonstrated traffic rather
than nominal replica counts.
"""

from __future__ import annotations

import http.client
import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .window import CapacityModel, SlidingWindow


@dataclass
class Route:
    name: str
    host: str
    port: int
    max_concurrent: int
    ready: bool = False
    draining: bool = False
    in_flight: int = 0
    accepted: int = 0
    succeeded: int = 0
    failed: int = 0
    rejected: int = 0
    window: SlidingWindow = field(default_factory=lambda: SlidingWindow(3.0, clock=_late_clock()))


def _late_clock():
    from .window import WallClock

    return WallClock()


class Router:
    def __init__(self, total_capacity: int, clock=None) -> None:
        from .window import WallClock

        self.clock = clock or WallClock()
        self.lock = threading.RLock()
        self.total_capacity = total_capacity
        self.capacity_model = CapacityModel(clock=self.clock)
        self.routes: dict[str, Route] = {}
        self._rr = 0
        self._total_in_flight = 0

    # ---- route management -------------------------------------------
    def add_route(self, name: str, host: str, port: int, max_concurrent: int,
                  ready: bool = False) -> None:
        with self.lock:
            route = Route(name, host, port, max_concurrent, ready=ready)
            route.window = SlidingWindow(3.0, self.clock)
            self.routes[name] = route

    def set_ready(self, name: str, ready: bool) -> None:
        with self.lock:
            if name in self.routes:
                self.routes[name].ready = ready

    def mark_draining(self, name: str) -> None:
        with self.lock:
            if name in self.routes:
                self.routes[name].draining = True
                self.routes[name].ready = False

    def unmark_draining(self, name: str) -> None:
        """Return a draining route to service (aborted drain)."""
        with self.lock:
            if name in self.routes:
                self.routes[name].draining = False
                self.routes[name].ready = True

    def remove_route(self, name: str) -> None:
        with self.lock:
            self.routes.pop(name, None)

    def has_route(self, name: str) -> bool:
        with self.lock:
            return name in self.routes

    # ---- capacity ----------------------------------------------------
    def _serving_locked(self) -> list[Route]:
        return [r for r in self.routes.values() if r.ready and not r.draining]

    def formal_capacity(self) -> int:
        """Capacity promised for the future.

        Draining instances are excluded even while their in-flight work
        finishes: their slots are committed to be removed and must not
        justify advancing a wave or retiring further instances.
        """
        with self.lock:
            return sum(r.max_concurrent for r in self._serving_locked())

    def usable_capacity(self) -> float:
        """Demonstrated capacity from recent successful traffic."""
        with self.lock:
            serving = list(self._serving_locked())
        return sum(self.capacity_model.demonstrated(r.window, r.max_concurrent) for r in serving)

    def demonstrated_capacity_of(self, names: list[str]) -> float:
        """Demonstrated capacity of a specific set of routes.

        Used by the traffic strategy: the *new* generation must prove it
        can carry load; busy old instances must not stand in for it.
        """
        with self.lock:
            routes = [self.routes[n] for n in names if n in self.routes
                      and not self.routes[n].draining]
        return sum(self.capacity_model.demonstrated(r.window, r.max_concurrent) for r in routes)

    def ceiling_of(self, names: list[str]) -> int:
        with self.lock:
            return sum(self.routes[n].max_concurrent for n in names
                       if n in self.routes and not self.routes[n].draining)

    def route_capacity(self, name: str) -> float:
        with self.lock:
            r = self.routes.get(name)
        if r is None:
            return 0.0
        return self.capacity_model.demonstrated(r.window, r.max_concurrent)

    # ---- stats -------------------------------------------------------
    def stats(self) -> dict:
        with self.lock:
            routes = {
                n: {
                    "ready": r.ready,
                    "draining": r.draining,
                    "in_flight": r.in_flight,
                    "max_concurrent": r.max_concurrent,
                    "accepted": r.accepted,
                    "succeeded": r.succeeded,
                    "failed": r.failed,
                    "rejected": r.rejected,
                    "window_samples": r.window.count(),
                    "window_ok": r.window.successes(),
                    "window_ratio": round(r.window.success_ratio(), 3),
                    "p95": r.window.percentile_latency(95),
                }
                for n, r in self.routes.items()
            }
            formal = sum(r.max_concurrent for r in self._serving_locked())
            usable = self.usable_capacity()
            return {
                "routes": routes,
                "formal_capacity": formal,
                "usable_capacity": round(usable, 3),
                "total_in_flight": self._total_in_flight,
            }

    # ---- forwarding --------------------------------------------------
    def _pick(self) -> Route | None:
        with self.lock:
            candidates = self._serving_locked()
            if not candidates:
                return None
            # prefer routes with slack, round-robin among them
            self._rr = (self._rr + 1) % len(candidates)
            pick = candidates[self._rr]
            if pick.in_flight >= pick.max_concurrent:
                free = [r for r in candidates if r.in_flight < r.max_concurrent]
                if not free:
                    return pick  # reserve() will wait on it
                return free[0]
            return pick

    def _reserve(self, route: Route, deadline: float) -> bool:
        while True:
            with self.lock:
                if (
                    not route.draining
                    and route.ready
                    and route.in_flight < route.max_concurrent
                    and self._total_in_flight < self.total_capacity
                ):
                    route.in_flight += 1
                    self._total_in_flight += 1
                    return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.005)

    def _release(self, route: Route) -> None:
        with self.lock:
            route.in_flight -= 1
            self._total_in_flight -= 1

    def forward_work(self, timeout: float = 5.0, reserve_wait: float = 0.5) -> tuple[int, dict]:
        deadline = time.monotonic() + min(reserve_wait, timeout)
        route = self._pick()
        if route is None:
            return 503, {"ok": False, "reason": "no_ready_route"}
        if not self._reserve(route, deadline):
            with self.lock:
                route.rejected += 1
            return 503, {"ok": False, "reason": "capacity", "instance": route.name}
        started = self.clock.now()
        try:
            conn = http.client.HTTPConnection(route.host, route.port, timeout=timeout)
            conn.request("GET", "/work")
            resp = conn.getresponse()
            body = resp.read()
            conn.close()
            code = resp.status
            try:
                payload = json.loads(body) if body else {}
            except json.JSONDecodeError:
                payload = {"raw": body[:200].decode(errors="replace")}
            ok = code == 200 and bool(payload.get("ok", True))
            latency = self.clock.now() - started
            with self.lock:
                route.accepted += 1
                if ok:
                    route.succeeded += 1
                else:
                    route.failed += 1
            route.window.record(ok, latency)
            payload["instance"] = route.name
            payload["latency"] = round(latency, 4)
            return code, payload
        except (OSError, http.client.HTTPException) as exc:
            route.window.record(False, self.clock.now() - started)
            with self.lock:
                route.accepted += 1
                route.failed += 1
            return 502, {"ok": False, "reason": "upstream_error",
                         "error": str(exc), "instance": route.name}
        finally:
            self._release(route)

    def forward_probe(self, name: str, timeout: float = 2.0) -> tuple[int, dict]:
        with self.lock:
            r = self.routes.get(name)
        if r is None:
            return 404, {"ok": False, "error": "unknown_route"}
        try:
            conn = http.client.HTTPConnection(r.host, r.port, timeout=timeout)
            conn.request("GET", "/probe")
            resp = conn.getresponse()
            body = resp.read()
            conn.close()
            return resp.status, json.loads(body) if body else {}
        except (OSError, json.JSONDecodeError) as exc:
            return 502, {"ok": False, "error": str(exc)}


def make_router_handler(router: Router):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:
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
            if path == "/work":
                code, payload = router.forward_work()
                self._send(code, payload)
            elif path == "/stats":
                self._send(200, router.stats())
            elif path == "/capacity":
                self._send(200, {
                    "formal_capacity": router.formal_capacity(),
                    "usable_capacity": router.usable_capacity(),
                })
            else:
                self._send(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                payload = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                self._send(400, {"ok": False, "error": "bad_json"})
                return
            path = self.path.split("?", 1)[0]
            try:
                if path == "/routes":
                    router.add_route(payload["name"], payload.get("host", "127.0.0.1"),
                                     int(payload["port"]), int(payload["max_concurrent"]),
                                     ready=bool(payload.get("ready", False)))
                elif path == "/routes/ready":
                    router.set_ready(payload["name"], bool(payload["ready"]))
                elif path == "/routes/drain":
                    router.mark_draining(payload["name"])
                elif path == "/routes/remove":
                    router.remove_route(payload["name"])
                else:
                    self._send(404, {"ok": False, "error": "not_found"})
                    return
            except (KeyError, TypeError, ValueError) as exc:
                self._send(400, {"ok": False, "error": f"bad_request: {exc}"})
                return
            self._send(200, {"ok": True})

    return Handler


class RouterServer:
    def __init__(self, router: Router, host: str = "127.0.0.1", port: int = 0) -> None:
        self.router = router
        self.server = ThreadingHTTPServer((host, port), make_router_handler(router))
        self.server.daemon_threads = True
        self.host = host
        self.port = self.server.server_address[1]

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start_background(self) -> threading.Thread:
        t = threading.Thread(target=self.server.serve_forever,
                             kwargs={"poll_interval": 0.02}, daemon=True)
        t.start()
        return t

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
