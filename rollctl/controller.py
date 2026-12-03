"""Rolling deployment controller.

Generation model
----------------
A deployment consists of generations of instance processes.  A *wave*
starts ``new_count`` fresh processes and routes traffic to them only
after:

1. warm-up requests, sent directly to the instance, have completed -- no
   warm-up traffic ever reaches the router;
2. the instance's readiness gate is trusted (see ``window.GatedReadiness``);
3. the router is told the route is ready.

The previous generation stays in service until the new wave is
accepted.  On acceptance the old generation is put into *draining*:
it finishes in-flight work but the router removes its slots from formal
capacity, so the deployment's promised capacity never counts instances
that are on their way out.

Progression strategies
----------------------
``count``     accept the wave as soon as ``new_count`` instances have
              trusted readiness.  Capacity == number of replicas; an
              instance that has never carried a request counts fully.

``traffic``   accept the wave only when the router's *usable* capacity --
              derived from successful requests inside a sliding window --
              reaches ``target_fraction`` of the required total, and every
              new instance is trusted.  A single successful probe, or a
              cooling cache, cannot satisfy it.

Sustained failures only
-----------------------
Draining is never cancelled because of a momentary failure.  An old
instance is only retired when its drain completed or when failures have
been sustained beyond ``failure_grace_seconds``; the wave itself is
never rolled back on a short blip.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

from .router import Router, RouterServer
from .window import Clock, GatedReadiness, WallClock


@dataclass
class InstanceSpec:
    """How a child process is launched."""

    fault_after: int = -1
    fault_duration_seconds: float = 1.0
    max_concurrent: int | None = None


@dataclass
class Instance:
    name: str
    port: int
    generation: int
    proc: subprocess.Popen | None = None
    gate: GatedReadiness | None = None
    draining: bool = False
    retired: bool = False
    spawned_at: float = 0.0
    ready_at: float | None = None
    drain_at: float | None = None
    warmup_requests: int = 0

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None


@dataclass
class ControllerConfig:
    total_capacity: int = 4
    max_concurrent_per_instance: int = 2
    warmup_steps: int = 3
    warmup_step_seconds: float = 0.15
    cache_cooldown_seconds: float = 2.0
    soak_seconds: float = 1.0
    min_probe_successes: int = 3
    cooling_soak_seconds: float = 2.5
    cooling_min_probe_successes: int = 5
    probe_interval_seconds: float = 0.15
    target_latency: float = 0.15
    traffic_target_fraction: float = 0.6
    wave_timeout_seconds: float = 20.0
    failure_grace_seconds: float = 2.0
    drain_timeout_seconds: float = 10.0
    stability_seconds: float = 1.0
    watch_ratio_floor: float = 0.5
    watch_min_samples: int = 8
    # Capacity the new generation must demonstrate before an old instance
    # may be retired.  0 means "any demonstrated capacity".
    release_min_capacity: float = 0.0


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Controller:
    def __init__(self, cfg: ControllerConfig | None = None, clock: Clock | None = None,
                 python: str | None = None) -> None:
        self.cfg = cfg or ControllerConfig()
        self.clock = clock or WallClock()
        self.python = python or sys.executable
        self.root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.router = Router(total_capacity=self.cfg.total_capacity, clock=self.clock)
        self.server = RouterServer(self.router)
        self.instances: dict[str, Instance] = {}
        self.events: list[dict] = []
        self._seq = 0
        self._stop = threading.Event()
        self._probe_thread: threading.Thread | None = None
        self._started = False

    # ---- process lifecycle --------------------------------------------
    def start(self) -> None:
        self.server.start_background()
        self._probe_thread = threading.Thread(target=self._probe_loop, daemon=True)
        self._probe_thread.start()
        self._started = True
        self.log("controller_started", router=self.server.url)

    def stop(self) -> None:
        self._stop.set()
        if self._probe_thread is not None:
            self._probe_thread.join(timeout=5)
        for inst in list(self.instances.values()):
            self._terminate(inst)
        if self._started:
            self.server.stop()
        self._started = False

    def __enter__(self) -> "Controller":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def log(self, kind: str, **payload) -> dict:
        ev = {"t": round(self.clock.now(), 3), "kind": kind, **payload}
        self.events.append(ev)
        return ev

    def spawn(self, generation: int, spec: InstanceSpec | None = None,
              name: str | None = None) -> Instance:
        spec = spec or InstanceSpec()
        self._seq += 1
        name = name or f"g{generation}-{self._seq}"
        port = free_port()
        mc = spec.max_concurrent or self.cfg.max_concurrent_per_instance
        argv = [
            self.python, "-m", "rollctl.service",
            "--name", name, "--port", str(port),
            "--warmup-steps", str(self.cfg.warmup_steps),
            "--warmup-step-seconds", str(self.cfg.warmup_step_seconds),
            "--cache-cooldown-seconds", str(self.cfg.cache_cooldown_seconds),
            "--base-latency-seconds", "0.02",
            "--latency-jitter-seconds", "0.01",
            "--max-concurrent", str(mc),
            "--fault-after", str(spec.fault_after),
            "--fault-duration-seconds", str(spec.fault_duration_seconds),
        ]
        env = dict(os.environ)
        env["PYTHONPATH"] = self.root
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                cwd=self.root, env=env, text=True)
        deadline = time.monotonic() + 10
        while True:
            if proc.poll() is not None:
                _, err = proc.communicate(timeout=1)
                raise RuntimeError(f"{name} died during start:\n{err[-2000:]}")
            line = proc.stdout.readline()
            if line:
                try:
                    info = json.loads(line)
                    port = int(info["port"])
                    break
                except (json.JSONDecodeError, KeyError):
                    continue
            if time.monotonic() > deadline:
                proc.kill()
                raise RuntimeError(f"{name} did not report a port")

        inst = Instance(
            name=name, port=port, generation=generation, proc=proc,
            gate=GatedReadiness(
                soak_seconds=self.cfg.soak_seconds,
                min_successes=self.cfg.min_probe_successes,
                cooling_soak_seconds=self.cfg.cooling_soak_seconds,
                cooling_min_successes=self.cfg.cooling_min_probe_successes,
                clock=self.clock,
            ),
            spawned_at=self.clock.now(),
        )
        self.instances[name] = inst
        self.router.add_route(name, "127.0.0.1", port, mc, ready=False)
        self.log("spawned", name=name, port=port, generation=generation)
        return inst

    def _terminate(self, inst: Instance) -> None:
        proc = inst.proc
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)
        inst.proc = None

    # ---- warm-up and probes --------------------------------------------
    def warm_up(self, inst: Instance, max_requests: int = 200) -> None:
        """Drive the instance's warm-up through direct HTTP requests.

        Stops when the instance reports warm-up complete (its cache then
        enters cooling) or after ``max_requests`` tries.
        """
        import http.client

        for _ in range(max_requests):
            try:
                conn = http.client.HTTPConnection("127.0.0.1", inst.port, timeout=5)
                conn.request("GET", "/warmup")
                payload = json.loads(conn.getresponse().read() or b"{}")
                conn.close()
            except (OSError, json.JSONDecodeError):
                payload = {}
            inst.warmup_requests += 1
            if payload.get("warmup_complete"):
                self.log("warmup_complete", name=inst.name, requests=inst.warmup_requests,
                         cooling=payload.get("cache_cooling", False))
                return
            time.sleep(0.01)
        raise RuntimeError(f"{inst.name} warm-up did not complete")

    def _probe_loop(self) -> None:
        while not self._stop.is_set():
            for inst in list(self.instances.values()):
                if inst.draining or inst.retired or not inst.alive:
                    continue
                # Already trusted and routable: nothing more to prove.
                if inst.ready_at is not None and not inst.gate.cooling:
                    continue
                try:
                    self._probe(inst)
                except Exception as exc:  # keep the loop alive
                    self.log("probe_error", name=inst.name, error=str(exc))
            self._stop.wait(self.cfg.probe_interval_seconds)

    def _probe(self, inst: Instance) -> None:
        status, payload = self.router.forward_probe(inst.name)
        ok = status == 200
        cooling = bool(payload.get("cache_cooling", False))
        gate = inst.gate
        was_trusted = gate.trusted
        gate.record_probe(ok, cooling=cooling)
        if gate.trusted and inst.ready_at is None:
            inst.ready_at = self.clock.now()
            self.router.set_ready(inst.name, True)
            self.log("instance_trusted", name=inst.name, generation=inst.generation,
                     cooling=gate.cooling, consecutive_ok=gate.consecutive_ok,
                     probes=gate.status()["probes"])
        elif was_trusted and not gate.trusted and inst.ready_at is not None:
            # Lost the gate (e.g. failures while cooling).  Withdraw from
            # traffic, but do not retire on a short blip -- the drain logic
            # owns retirement.
            inst.ready_at = None
            self.router.set_ready(inst.name, False)
            self.log("instance_untrusted", name=inst.name, status=gate.status())

    # ---- generation control -------------------------------------------
    def bring_up(self, generation: int, count: int,
                 specs: list[InstanceSpec] | None = None) -> list[Instance]:
        specs = specs or []
        batch = []
        for i in range(count):
            inst = self.spawn(generation, specs[i] if i < len(specs) else None)
            self.router.set_ready(inst.name, False)
            self.warm_up(inst)
            batch.append(inst)
        return batch

    def wait_gate(self, batch: list[Instance], timeout: float | None = None) -> bool:
        """Wait until every instance in ``batch`` has trusted readiness."""
        deadline = time.monotonic() + (timeout or self.cfg.wave_timeout_seconds)
        while time.monotonic() < deadline:
            if self._stop.is_set():
                return False
            if all(i.gate.trusted and i.ready_at is not None for i in batch):
                return True
            time.sleep(0.05)
        return False

    def drain(self, batch: list[Instance]) -> None:
        """Move instances to draining; router stops counting their slots."""
        import http.client

        for inst in batch:
            if inst.draining or inst.retired:
                continue
            inst.draining = True
            inst.drain_at = self.clock.now()
            self.router.mark_draining(inst.name)
            try:
                conn = http.client.HTTPConnection("127.0.0.1", inst.port, timeout=2)
                conn.request("GET", "/drain")
                conn.getresponse().read()
                conn.close()
            except OSError:
                pass
            self.log("instance_draining", name=inst.name, generation=inst.generation)

    def undrain(self, batch: list[Instance]) -> None:
        """Return draining instances to service (aborted drain)."""
        import http.client

        for inst in batch:
            if inst.retired or not inst.draining:
                continue
            inst.draining = False
            inst.drain_at = None
            self.router.unmark_draining(inst.name)
            try:
                conn = http.client.HTTPConnection("127.0.0.1", inst.port, timeout=2)
                conn.request("GET", "/undrain")
                conn.getresponse().read()
                conn.close()
            except OSError:
                pass
            self.log("instance_undrained", name=inst.name, generation=inst.generation)

    def _watch_health(self, watch: list[Instance]) -> tuple[float, float]:
        """Demonstrated capacity of the watching generation, and its
        observed success ratio (for diagnostics)."""
        names = [i.name for i in watch]
        demonstrated = self.router.demonstrated_capacity_of(names)
        with self.router.lock:
            routes = [self.router.routes[n] for n in names
                      if n in self.router.routes and not self.router.routes[n].draining]
        total = sum(r.window.count() for r in routes)
        ok = sum(r.window.successes() for r in routes)
        return demonstrated, (ok / total if total else 0.0)

    def finish_drain(self, batch: list[Instance],
                     watch: list[Instance] | None = None) -> dict:
        """Wait for in-flight work on draining instances to end, then retire.

        The old generation is held for at least ``stability_seconds`` so a
        short failure in the watching (new) generation has time to show up.
        If the watching generation is failing in a sustained way, the drain
        is *aborted* and the old instances are returned to service: a short
        failure must not cause old capacity to be released.

        Retirement on failure nevertheless requires a *sustained* failure
        window; a brief burst of errors does not release an old instance.
        """
        import http.client

        deadline = time.monotonic() + self.cfg.drain_timeout_seconds
        healthy_since: float | None = None
        bad_since: float | None = None
        aborted = False
        while time.monotonic() < deadline:
            pending = [i for i in batch if not i.retired and i.draining]
            if not pending:
                break

            commit_ok = True
            if watch:
                demonstrated, ratio = self._watch_health(watch)
                if demonstrated < self.cfg.release_min_capacity:
                    # The generation that is supposed to take over has not
                    # yet demonstrated it can carry the load: do not commit
                    # the old generation's release.  This is also what stops
                    # a short failure from releasing old capacity -- the new
                    # generation's demonstrated capacity collapses while it
                    # is failing.
                    bad_since = bad_since if bad_since is not None else time.monotonic()
                    healthy_since = None
                    if time.monotonic() - bad_since >= self.cfg.failure_grace_seconds:
                        self.log("drain_aborted",
                                 reason="new_generation_below_capacity",
                                 demonstrated=round(demonstrated, 3),
                                 required=self.cfg.release_min_capacity,
                                 ratio=round(ratio, 3),
                                 watched=[i.name for i in watch])
                        self.undrain(pending)
                        aborted = True
                        break
                    commit_ok = False
                else:
                    bad_since = None
                    healthy_since = (
                        healthy_since if healthy_since is not None else time.monotonic()
                    )
                    if time.monotonic() - healthy_since < self.cfg.stability_seconds:
                        commit_ok = False

            if not commit_ok:
                time.sleep(0.05)
                continue

            for inst in pending:
                stats = self._instance_stats(inst)
                if stats is None:
                    self._retire(inst)
                    continue
                if not stats.get("draining"):
                    inst.draining = False
                    self.drain([inst])
                    continue
                if stats.get("in_flight", 0) == 0:
                    self._retire(inst)
            time.sleep(0.05)

        retired = [i.name for i in batch if i.retired]
        if not aborted:
            for inst in batch:
                if not inst.retired:
                    self.log("drain_timeout_retire", name=inst.name)
                    self._retire(inst)
            retired = [i.name for i in batch if i.retired]
        return {"retired": retired, "aborted": aborted}

    def _instance_stats(self, inst: Instance) -> dict | None:
        import http.client

        try:
            conn = http.client.HTTPConnection("127.0.0.1", inst.port, timeout=2)
            conn.request("GET", "/stats")
            body = conn.getresponse().read()
            conn.close()
            return json.loads(body) if body else {}
        except (OSError, json.JSONDecodeError):
            return None

    def _retire(self, inst: Instance) -> None:
        if inst.retired:
            return
        inst.retired = True
        self._terminate(inst)
        self.router.remove_route(inst.name)
        self.log("instance_retired", name=inst.name, generation=inst.generation)

    # ---- traffic ------------------------------------------------------
    def send_work(self, count: int, concurrency: int = 4,
                  interval: float = 0.0) -> dict:
        """Push real traffic through the router from a thread pool."""
        from concurrent.futures import ThreadPoolExecutor

        results = []

        def do_one(_: int) -> tuple[int, dict]:
            if interval:
                time.sleep(interval)
            return self.router.forward_work(timeout=5.0, reserve_wait=0.5)

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for r in pool.map(do_one, range(count)):
                results.append(r)
        ok = sum(1 for code, p in results if code == 200 and p.get("ok"))
        by_instance = {}
        for code, p in results:
            by_instance.setdefault(p.get("instance", "none"), [0, 0])
            by_instance[p.get("instance", "none")][0 if code == 200 and p.get("ok") else 1] += 1
        return {
            "sent": count, "ok": ok, "failed": count - ok,
            "by_instance": {k: {"ok": v[0], "fail": v[1]} for k, v in by_instance.items()},
        }

    def hammer(self, seconds: float, concurrency: int = 4, stop_event: threading.Event | None = None) -> threading.Thread:
        """Background traffic generator through the router."""
        stop_event = stop_event or threading.Event()

        def run() -> None:
            from concurrent.futures import ThreadPoolExecutor

            def worker() -> None:
                while not stop_event.is_set():
                    self.router.forward_work(timeout=5.0)

            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                while not stop_event.is_set() and seconds > 0:
                    for _ in range(concurrency):
                        pool.submit(worker)
                    time.sleep(min(0.25, seconds))
                    seconds -= 0.25

        t = threading.Thread(target=run, daemon=True)
        t.start()
        return t

    # ---- observation --------------------------------------------------
    def capacity(self) -> dict:
        return {
            "formal": self.router.formal_capacity(),
            "usable": round(self.router.usable_capacity(), 3),
        }
