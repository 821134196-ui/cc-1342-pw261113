"""End-to-end tests with real local service processes and a real router."""

import json
import threading
import time

import pytest

from rollctl.controller import Controller, ControllerConfig, InstanceSpec
from rollctl.deployer import Deployer


def make_cfg(**over) -> ControllerConfig:
    base = dict(
        total_capacity=4,
        max_concurrent_per_instance=2,
        warmup_steps=2,
        warmup_step_seconds=0.05,
        cache_cooldown_seconds=1.0,
        soak_seconds=0.4,
        min_probe_successes=3,
        cooling_soak_seconds=1.2,
        cooling_min_probe_successes=5,
        probe_interval_seconds=0.1,
        target_latency=0.15,
        traffic_target_fraction=0.6,
        wave_timeout_seconds=10.0,
        drain_timeout_seconds=6.0,
        stability_seconds=0.6,
        failure_grace_seconds=1.5,
        release_min_capacity=2.4,
    )
    base.update(over)
    return ControllerConfig(**base)


@pytest.fixture
def ctl():
    c = Controller(make_cfg())
    c.start()
    try:
        yield c
    finally:
        c.stop()


def direct(inst, path, timeout=2.0):
    import http.client

    conn = http.client.HTTPConnection("127.0.0.1", inst.port, timeout=timeout)
    conn.request("GET", path)
    resp = conn.getresponse()
    body = resp.read()
    conn.close()
    return resp.status, json.loads(body) if body else {}


def test_warmup_requests_go_direct_and_never_through_router(ctl):
    inst = ctl.spawn(1)
    ctl.warm_up(inst)
    stats = ctl.router.stats()
    route = stats["routes"][inst.name]
    # No formal traffic before the readiness gate passes.
    assert route["accepted"] == 0
    assert route["ready"] is False


def test_new_instance_is_not_ready_until_warmup_completes(ctl):
    inst = ctl.spawn(1)
    status, payload = direct(inst, "/probe")
    assert status == 503
    assert payload["warmup_complete"] is False
    ctl.warm_up(inst)
    status, payload = direct(inst, "/probe")
    assert status == 200
    assert payload["warmup_complete"] is True


def test_probe_200_while_cache_cooling_is_not_trusted(ctl):
    inst = ctl.spawn(1)
    ctl.warm_up(inst)
    status, payload = direct(inst, "/probe")
    assert status == 200
    assert payload["cache_cooling"] is True
    # Drive exactly one probe through the router; the gate must reject it.
    ctl._probe(inst)
    assert inst.gate.trusted is False
    assert inst.ready_at is None
    assert ctl.router.stats()["routes"][inst.name]["ready"] is False
    # Let the cache finish cooling: the gate should then clear.
    assert ctl.wait_gate([inst], timeout=8)
    assert ctl.router.stats()["routes"][inst.name]["ready"] is True


def test_client_traffic_never_lands_on_untrained_instance(ctl):
    inst = ctl.spawn(1)
    ctl.warm_up(inst)
    # Route exists but is not ready: router has no eligible route.
    result = ctl.send_work(5, concurrency=2)
    assert result["ok"] == 0
    assert result["failed"] == 5


@pytest.fixture
def seeded(ctl):
    old = ctl.bring_up(generation=0, count=2)
    assert ctl.wait_gate(old)
    ctl.send_work(20, concurrency=4)
    return old


def test_draining_instances_are_excluded_from_formal_capacity(ctl, seeded):
    before = ctl.router.formal_capacity()
    assert before == 4  # 2 ready instances x 2 slots
    ctl.drain(seeded)
    assert ctl.router.formal_capacity() == 0
    # Usable capacity also excludes draining routes.
    assert ctl.router.usable_capacity() == 0.0


def test_count_vs_traffic_progression_release_timing(ctl):
    """The comparison: does the strategy release old instances before the
    new generation has demonstrated it can carry the required load?"""
    results = {}
    # count strategy: accepts purely on replica readiness
    old = ctl.bring_up(generation=0, count=2)
    assert ctl.wait_gate(old)
    d_count = Deployer(ctl, "count")
    d_count.start_background_traffic(concurrency=4)
    try:
        _, obs_count = d_count.run_wave(old, 2)
    finally:
        d_count.stop_background_traffic()
    results["count"] = obs_count

    # reset for traffic strategy: remove all routes
    for inst in list(ctl.instances.values()):
        if not inst.retired:
            ctl._retire(inst)
    time.sleep(0.2)

    old2 = ctl.bring_up(generation=2, count=2)
    assert ctl.wait_gate(old2)
    d_traffic = Deployer(ctl, "traffic")
    d_traffic.start_background_traffic(concurrency=4)
    try:
        _, obs_traffic = d_traffic.run_wave(old2, 2)
    finally:
        d_traffic.stop_background_traffic()
    results["traffic"] = obs_traffic

    count, traffic = results["count"], results["traffic"]
    assert count.accepted and traffic.accepted
    # count advances at bare readiness, often below the required capacity
    assert count.new_demonstrated < traffic.new_demonstrated or count.early_release
    # traffic only advances once the demonstrated capacity is sufficient
    assert traffic.new_demonstrated >= traffic.required
    # after draining, formal capacity is only the new generation
    assert traffic.formal_after_drain == 4


def test_short_failure_does_not_release_old_instances(ctl):
    old = ctl.bring_up(generation=0, count=2)
    assert ctl.wait_gate(old)
    ctl.send_work(20, concurrency=4)

    # New generation injects a short failure right after it starts taking
    # real traffic, then recovers.
    d = Deployer(ctl, "count")
    d.start_background_traffic(concurrency=4)
    try:
        new, obs = d.run_wave(old, 2, wave_specs=[
            InstanceSpec(fault_after=8, fault_duration_seconds=2.0),
            InstanceSpec(fault_after=-1),
        ])
    finally:
        d.stop_background_traffic()

    assert obs.accepted
    # Because the new generation was failing when the old generation would
    # have been released, the drain must have been aborted.
    assert obs.drain_aborted is True, obs.as_dict()
    assert obs.old_retired == []
    retained = [i for i in old if i.draining and not i.retired]
    # Old instances are either undrained or still alive and serving.
    for inst in old:
        assert not inst.retired
    # They are back in formal capacity.
    assert ctl.router.formal_capacity() >= 4
    # And they actually receive traffic again after the abort.
    result = ctl.send_work(20, concurrency=4)
    hit_old = sum(result["by_instance"].get(i.name, {}).get("ok", 0) for i in old)
    assert hit_old > 0, result["by_instance"]


def test_retirement_after_drain_is_settled(ctl, seeded):
    ctl.drain(seeded)
    ctl.send_work(4, concurrency=2)  # nothing should be routed to draining
    result = ctl.finish_drain(seeded, watch=[])
    assert result["aborted"] is False
    assert sorted(result["retired"]) == sorted(i.name for i in seeded)
    assert ctl.router.formal_capacity() == 0
