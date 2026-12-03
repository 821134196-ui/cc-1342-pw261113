"""Time-windowed accounting and readiness gating primitives.

All classes here are pure and driven by an injectable clock so the
behaviour can be tested without sleeping or spawning processes.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field


class Clock:
    def now(self) -> float:
        raise NotImplementedError


class WallClock(Clock):
    def now(self) -> float:
        import time

        return time.monotonic()


class FakeClock(Clock):
    def __init__(self, start: float = 0.0) -> None:
        self._t = start
        self._lock = threading.Lock()

    def now(self) -> float:
        with self._lock:
            return self._t

    def advance(self, seconds: float) -> None:
        with self._lock:
            self._t += seconds


@dataclass(frozen=True)
class Sample:
    at: float
    ok: bool
    latency: float | None = None


class SlidingWindow:
    """Bounded-age window of (timestamp, ok, latency) samples."""

    def __init__(self, span: float, clock: Clock, max_samples: int = 8192) -> None:
        if span <= 0:
            raise ValueError("span must be > 0")
        self.span = span
        self.clock = clock
        self.max_samples = max_samples
        self._samples: list[Sample] = []
        self._lock = threading.Lock()

    def record(self, ok: bool, latency: float | None = None, at: float | None = None) -> None:
        at = self.clock.now() if at is None else at
        with self._lock:
            self._samples.append(Sample(at, ok, latency))
            horizon = at - self.span
            start = 0
            for i, s in enumerate(self._samples):
                if s.at >= horizon:
                    start = i
                    break
            else:
                start = len(self._samples)
            self._samples = self._samples[start:]
            if len(self._samples) > self.max_samples:
                self._samples = self._samples[-self.max_samples:]

    def live(self, now: float | None = None) -> list[Sample]:
        now = self.clock.now() if now is None else now
        horizon = now - self.span
        with self._lock:
            return [s for s in self._samples if s.at >= horizon]

    def count(self) -> int:
        return len(self.live())

    def successes(self) -> int:
        return sum(1 for s in self.live() if s.ok)

    def failures(self) -> int:
        return sum(1 for s in self.live() if not s.ok)

    def success_ratio(self, min_samples: int = 1) -> float:
        live = self.live()
        if len(live) < min_samples:
            return 0.0
        return sum(1 for s in live if s.ok) / len(live)

    def success_rate(self) -> float:
        """Successful requests per second inside the observed window."""
        live = self.live()
        if not live:
            return 0.0
        now = self.clock.now()
        observed = max(now - live[0].at, min(self.span, 1e-6))
        observed = max(observed, 0.25)  # short windows under-discount
        return sum(1 for s in live if s.ok) / observed

    def success_latencies(self) -> list[float]:
        return [s.latency for s in self.live() if s.ok and s.latency is not None]

    def percentile_latency(self, pct: float = 95.0) -> float | None:
        lat = sorted(self.success_latencies())
        if not lat:
            return None
        idx = min(len(lat) - 1, int(round((pct / 100.0) * (len(lat) - 1))))
        return lat[idx]

    def last(self) -> Sample | None:
        with self._lock:
            return self._samples[-1] if self._samples else None

    def clear(self) -> None:
        with self._lock:
            self._samples.clear()


@dataclass
class GatedReadiness:
    """Readiness gate that refuses to treat one probe success as readiness.

    The gate is trusted only when the probe stream shows:

    * at least ``min_successes`` consecutive successes,
    * a success ratio >= ``min_ratio`` over the window,
    * a soak spanning at least ``soak_seconds``.

    If the instance reports that its cache is *cooling* (a restart or a
    version switch invalidated it), the bar rises: at least
    ``cooling_min_successes`` consecutive successes spanning at least
    ``cooling_soak_seconds``.  A single 200 from ``/probe`` therefore can
    never flag a cooling instance as fully usable.
    """

    soak_seconds: float = 1.0
    min_successes: int = 3
    min_ratio: float = 0.8
    cooling_soak_seconds: float = 2.5
    cooling_min_successes: int = 5
    clock: Clock = field(default_factory=WallClock)

    def __post_init__(self) -> None:
        self._window = SlidingWindow(max(self.soak_seconds, self.cooling_soak_seconds) * 3, self.clock)
        self._consecutive_ok = 0
        self._first_ok_at: float | None = None
        self._cooling = False
        self._trusted = False
        self._trusted_at: float | None = None
        self._probe_count = 0

    # ---- state -------------------------------------------------------
    @property
    def trusted(self) -> bool:
        return self._trusted

    @property
    def cooling(self) -> bool:
        return self._cooling

    @property
    def trusted_at(self) -> float | None:
        return self._trusted_at

    @property
    def consecutive_ok(self) -> int:
        return self._consecutive_ok

    def record_probe(self, ok: bool, cooling: bool = False) -> None:
        now = self.clock.now()
        self._probe_count += 1
        self._cooling = cooling
        self._window.record(ok, at=now)
        if ok:
            self._consecutive_ok += 1
            if self._first_ok_at is None:
                self._first_ok_at = now
        else:
            self._consecutive_ok = 0
            self._first_ok_at = None
        self._recompute(now)

    def _recompute(self, now: float) -> None:
        live = self._window.live(now)
        ok = [s for s in live if s.ok]
        ratio = len(ok) / len(live) if live else 0.0
        span = (ok[-1].at - ok[0].at) if len(ok) >= 2 else 0.0
        required_span = self.cooling_soak_seconds if self._cooling else self.soak_seconds
        required_ok = self.cooling_min_successes if self._cooling else self.min_successes
        was = self._trusted
        self._trusted = (
            self._consecutive_ok >= required_ok
            and len(ok) >= required_ok
            and ratio >= self.min_ratio
            and span >= required_span
        )
        if self._trusted and not was:
            self._trusted_at = now

    def status(self) -> dict:
        return {
            "trusted": self._trusted,
            "cooling": self._cooling,
            "consecutive_ok": self._consecutive_ok,
            "probes": self._probe_count,
            "samples": self._window.count(),
            "successes": self._window.successes(),
            "ratio": round(self._window.success_ratio(), 3),
        }


@dataclass
class CapacityModel:
    """Turns observed successful traffic into a demonstrated capacity.

    One capacity slot is assumed to sustain ``1 / target_latency``
    successful requests per second.  A route's demonstrated capacity is
    therefore ``success_rate * target_latency``, capped at its concurrency
    ceiling.  No recent traffic means no demonstrated capacity.
    """

    target_latency: float = 0.1
    min_samples: int = 3
    clock: Clock = field(default_factory=WallClock)

    def demonstrated(self, window: SlidingWindow, ceiling: int) -> float:
        live = window.live()
        if len(live) < self.min_samples:
            return 0.0
        ok = sum(1 for s in live if s.ok)
        if ok < self.min_samples:
            return 0.0
        observed = max(window.clock.now() - live[0].at, 0.25)
        rate = ok / observed
        if window.success_ratio(min_samples=self.min_samples) < 0.5:
            # a route that fails half its traffic carries no dependable load
            duty = window.success_ratio()
        else:
            duty = 1.0
        return min(float(ceiling), rate * self.target_latency * duty)
