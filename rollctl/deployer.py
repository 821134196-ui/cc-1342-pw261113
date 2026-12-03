"""Rolling deploy orchestration: count vs demonstrated-traffic progression.

A deployment moves from generation ``G`` (``old_count`` instances) to
generation ``G+1`` (``new_count`` instances).  The old generation is put
into draining only after a wave is *accepted*; while draining it is
excluded from formal capacity.

Strategy ``count``:
    Accept as soon as every new instance has trusted readiness.

Strategy ``traffic``:
    Accept only once the new generation's *demonstrated* capacity -- from
    successful requests in a sliding window -- reaches
    ``target_fraction`` of the deployment target.  Old-generation traffic
    is deliberately not counted.

The interesting comparison is what happens at acceptance: whether the
old instances are released while the new generation has never carried
real load (and, with a short injected failure, while it is visibly
failing).  ``WaveObservation`` records this honestly rather than
assuming either strategy is correct.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from .controller import Controller, ControllerConfig, Instance, InstanceSpec


@dataclass
class WaveObservation:
    generation: int
    strategy: str
    accepted: bool
    ready_count: int
    new_demonstrated: float
    required: float
    formal_before_drain: int
    formal_after_drain: int
    new_window_ratio: float
    old_draining: list[str] = field(default_factory=list)
    old_retired: list[str] = field(default_factory=list)
    drain_aborted: bool = False
    early_release: bool = False
    reason: str = ""

    def as_dict(self) -> dict:
        return {
            "generation": self.generation,
            "strategy": self.strategy,
            "accepted": self.accepted,
            "ready_count": self.ready_count,
            "new_demonstrated_capacity": round(self.new_demonstrated, 3),
            "required_capacity": round(self.required, 3),
            "new_generation_success_ratio": round(self.new_window_ratio, 3),
            "formal_capacity_before_drain": self.formal_before_drain,
            "formal_capacity_after_drain": self.formal_after_drain,
            "old_draining": self.old_draining,
            "old_retired": self.old_retired,
            "drain_aborted": self.drain_aborted,
            "early_release_of_old": self.early_release,
            "reason": self.reason,
        }


@dataclass
class DeployResult:
    strategy: str
    accepted: bool
    observations: list[WaveObservation]
    events: list[dict]
    timings: dict

    def as_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "accepted": self.accepted,
            "timings": self.timings,
            "observations": [o.as_dict() for o in self.observations],
        }


class Deployer:
    def __init__(self, controller: Controller, strategy: str,
                 target_fraction: float | None = None) -> None:
        if strategy not in {"count", "traffic"}:
            raise ValueError(f"unknown strategy: {strategy}")
        self.ctl = controller
        self.strategy = strategy
        self.cfg: ControllerConfig = controller.cfg
        self.target_fraction = (
            self.cfg.traffic_target_fraction if target_fraction is None else target_fraction
        )
        self.generation = 0
        self.observations: list[WaveObservation] = []
        self.timings: dict[str, float] = {}
        self._traffic_stop: threading.Event | None = None
        self._traffic_thread: threading.Thread | None = None

    # ---- measuring -------------------------------------------------
    def required(self) -> float:
        return self.cfg.total_capacity * self.target_fraction

    def demonstrated(self, batch: list[Instance]) -> float:
        return self.ctl.router.demonstrated_capacity_of([i.name for i in batch])

    def new_ratio(self, batch: list[Instance]) -> float:
        with self.ctl.router.lock:
            routes = [self.ctl.router.routes[i.name] for i in batch
                      if i.name in self.ctl.router.routes]
        if not routes:
            return 0.0
        live = sum(r.window.count() for r in routes)
        ok = sum(r.window.successes() for r in routes)
        return ok / live if live else 0.0

    # ---- traffic generator -------------------------------------------
    def start_background_traffic(self, concurrency: int = 6) -> None:
        """Sustained traffic through the router for the whole deployment."""
        self._traffic_stop = threading.Event()
        stop = self._traffic_stop

        def run() -> None:
            from concurrent.futures import ThreadPoolExecutor

            def worker() -> None:
                while not stop.is_set():
                    self.ctl.router.forward_work(timeout=5.0, reserve_wait=0.05)
                    time.sleep(0.005)

            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                for _ in range(concurrency):
                    pool.submit(worker)

        self._traffic_thread = threading.Thread(target=run, daemon=True)
        self._traffic_thread.start()

    def stop_background_traffic(self) -> None:
        if self._traffic_stop is not None:
            self._traffic_stop.set()
        if self._traffic_thread is not None:
            self._traffic_thread.join(timeout=5)

    # ---- wave acceptance ---------------------------------------------
    def _accept(self, batch: list[Instance]) -> tuple[bool, str]:
        ready = [i for i in batch if i.ready_at is not None and i.gate.trusted]
        if len(ready) != len(batch):
            return False, f"only {len(ready)}/{len(batch)} instances trusted"
        if self.strategy == "count":
            return True, "count: replica count trusted"
        usable = self.demonstrated(batch)
        need = self.required()
        if usable < need:
            return False, (f"traffic: new-generation demonstrated capacity "
                           f"{usable:.2f} < {need:.2f}")
        return True, (f"traffic: new-generation demonstrated capacity "
                      f"{usable:.2f} >= {need:.2f}")

    # ---- one wave ---------------------------------------------------
    def run_wave(self, old: list[Instance], new_count: int,
                 wave_specs: list[InstanceSpec] | None = None) -> tuple[list[Instance], WaveObservation]:
        self.generation += 1
        gen = self.generation
        generated = self.ctl.bring_up(gen, new_count, wave_specs)
        # The old instances may retire only if the new generation can carry
        # at least the capacity the deployment must preserve.
        self.ctl.cfg.release_min_capacity = self.required()

        deadline = time.monotonic() + self.cfg.wave_timeout_seconds
        accepted = False
        reason = "timeout waiting for readiness gate"
        while time.monotonic() < deadline and not self.ctl._stop.is_set():
            accepted, reason = self._accept(generated)
            if accepted:
                break
            time.sleep(0.05)

        demonstrated = self.demonstrated(generated)
        obs = WaveObservation(
            generation=gen,
            strategy=self.strategy,
            accepted=accepted,
            ready_count=sum(1 for i in generated if i.ready_at is not None),
            new_demonstrated=demonstrated,
            required=self.required(),
            formal_before_drain=self.ctl.router.formal_capacity(),
            formal_after_drain=0,
            new_window_ratio=self.new_ratio(generated),
            old_draining=[],
            old_retired=[],
            reason=reason,
        )

        if not accepted:
            self.ctl.log("wave_rejected", generation=gen, strategy=self.strategy,
                         reason=reason, new_demonstrated=round(demonstrated, 3))
            self.observations.append(obs)
            return [], obs

        # Acceptance: old generation leaves formal capacity.
        self.ctl.drain(old)
        obs.old_draining = [i.name for i in old if i.draining]
        obs.formal_after_drain = self.ctl.router.formal_capacity()
        self.ctl.log("wave_accepted", generation=gen, strategy=self.strategy,
                     reason=reason,
                     formal_before=obs.formal_before_drain,
                     formal_after=obs.formal_after_drain,
                     new_demonstrated=round(demonstrated, 3),
                     draining=obs.old_draining)

        retired = self.ctl.finish_drain(old, watch=generated)
        obs.old_retired = retired["retired"]
        obs.drain_aborted = retired["aborted"]
        # The old generation is released without the new generation ever
        # demonstrating the required capacity -> a premature release,
        # only possible when progression is driven by replica count.
        obs.early_release = (
            bool(obs.old_retired)
            and not obs.drain_aborted
            and observed_ok_capacity(demonstrated) < self.required()
        )
        if obs.early_release:
            self.ctl.log("premature_release", generation=gen,
                         strategy=self.strategy,
                         new_demonstrated=round(demonstrated, 3),
                         required=round(self.required(), 3))
        if obs.drain_aborted:
            self.ctl.log("old_generation_retained", generation=gen,
                         strategy=self.strategy, retained=obs.old_draining)
        self.observations.append(obs)
        return generated, obs

    # ---- full deployment ---------------------------------------------
    def deploy(self, old_count: int, new_count: int,
               old_specs: list[InstanceSpec] | None = None,
               new_specs: list[InstanceSpec] | None = None,
               sustained_traffic: bool = True,
               seed_traffic: int = 30) -> DeployResult:
        t0 = time.monotonic()
        old = self.ctl.bring_up(generation=0, count=old_count, specs=old_specs)
        if not self.ctl.wait_gate(old):
            raise RuntimeError("seed generation failed readiness gate")
        self.timings["seed_ready_s"] = round(time.monotonic() - t0, 3)

        # The existing generation is already in steady state and is known
        # to carry load; give it real traffic before the deployment starts.
        self.ctl.send_work(count=seed_traffic, concurrency=4)
        self.timings["seed_traffic_s"] = round(time.monotonic() - t0, 3)

        if sustained_traffic:
            self.start_background_traffic()
        try:
            _, obs = self.run_wave(old, new_count, new_specs)
        finally:
            self.stop_background_traffic()

        self.timings["total_s"] = round(time.monotonic() - t0, 3)
        self.ctl.log("deploy_finished", strategy=self.strategy,
                     accepted=obs.accepted, total_s=self.timings["total_s"])
        return DeployResult(
            strategy=self.strategy,
            accepted=obs.accepted,
            observations=self.observations,
            events=list(self.ctl.events),
            timings=self.timings,
        )


def observed_ok_capacity(demonstrated: float) -> float:
    """Guard against float noise in the comparison."""
    return round(demonstrated, 6)
