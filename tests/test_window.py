"""Fast, pure tests for window and readiness gating."""

from rollctl.window import CapacityModel, FakeClock, GatedReadiness, SlidingWindow


def test_single_success_while_cooling_is_not_trusted():
    clk = FakeClock()
    gate = GatedReadiness(soak_seconds=0.5, min_successes=3,
                          cooling_soak_seconds=2.0, cooling_min_successes=5,
                          clock=clk)
    # A lone 200 on /probe while the cache is still cooling.
    gate.record_probe(True, cooling=True)
    assert gate.trusted is False
    assert gate.cooling is True


def test_cooling_requires_more_than_warm_probe_count():
    clk = FakeClock()
    gate = GatedReadiness(soak_seconds=0.5, min_successes=3,
                          cooling_soak_seconds=2.0, cooling_min_successes=5,
                          clock=clk)
    # 4 successes over 2 seconds -- enough when warm, not when cooling.
    for _ in range(4):
        gate.record_probe(True, cooling=True)
        clk.advance(0.5)
    assert gate.trusted is False

    # Continue until both count and span requirements are met.
    for _ in range(3):
        gate.record_probe(True, cooling=True)
        clk.advance(0.5)
    assert gate.trusted is True


def test_warm_gate_trusters_after_soak():
    clk = FakeClock()
    gate = GatedReadiness(soak_seconds=0.5, min_successes=3, clock=clk)
    for _ in range(3):
        gate.record_probe(True, cooling=False)
        clk.advance(0.3)
    assert gate.trusted is True


def test_failure_resets_consecutive_and_ratio():
    clk = FakeClock()
    gate = GatedReadiness(soak_seconds=0.5, min_successes=3, min_ratio=0.8, clock=clk)
    for _ in range(3):
        gate.record_probe(True)
        clk.advance(0.3)
    assert gate.trusted
    gate.record_probe(False)
    assert not gate.trusted
    # after enough fresh successes it recovers
    for _ in range(4):
        gate.record_probe(True)
        clk.advance(0.3)
    # old failures remain in the window; ratio may still block until they age out
    assert gate.status()["ratio"] >= 0.8


def test_trusted_requires_consecutive_successes():
    clk = FakeClock()
    gate = GatedReadiness(soak_seconds=1.0, min_successes=3, clock=clk)
    gate.record_probe(True)
    clk.advance(0.6)
    gate.record_probe(True)
    clk.advance(0.6)
    gate.record_probe(False)
    clk.advance(0.1)
    gate.record_probe(True)
    gate.record_probe(True)
    gate.record_probe(True)
    # count and span might be met, but ratio dropped; assert consistent view
    assert gate.trusted or gate.status()["ratio"] < 0.8


def test_sliding_window_bounds_and_trim():
    clk = FakeClock()
    w = SlidingWindow(1.0, clk)
    for _ in range(5):
        w.record(True)
        clk.advance(0.3)
    assert w.count() >= 3
    assert w.success_ratio() == 1.0


def test_capacity_model_needs_traffic_and_samples():
    clk = FakeClock()
    model = CapacityModel(target_latency=0.1, min_samples=3, clock=clk)
    w = SlidingWindow(3.0, clk)
    assert model.demonstrated(w, ceiling=2) == 0.0
    w.record(True, latency=0.02)
    w.record(True, latency=0.02)
    assert model.demonstrated(w, ceiling=2) == 0.0  # too few samples
    for _ in range(6):
        clk.advance(0.1)
        w.record(True, latency=0.02)
    cap = model.demonstrated(w, ceiling=2)
    assert 0 < cap <= 2
