"""Run the same rolling deployment under both progression strategies.

Usage:
    python -m rollctl.compare            # full comparison + JSON report
    python -m rollctl.compare --fault    # include a short failure in the
                                         # new generation

This starts real local service processes, a real router, and real traffic.
It prints, per strategy:

* whether the wave was accepted;
* the new generation's demonstrated capacity at acceptance;
* the required capacity;
* whether the old generation was released while the new generation could
  not yet carry the load (a premature release);
* whether the old generation was retained after a short failure.
"""

from __future__ import annotations

import argparse
import json

from .controller import Controller, ControllerConfig, InstanceSpec
from .deployer import Deployer


def run(strategy: str, cfg: ControllerConfig, fault: bool) -> dict:
    ctl = Controller(cfg)
    ctl.start()
    try:
        new_specs = None
        if fault:
            new_specs = [
                InstanceSpec(fault_after=8, fault_duration_seconds=2.0),
                InstanceSpec(fault_after=-1),
            ]
        d = Deployer(ctl, strategy)
        result = d.deploy(old_count=2, new_count=2, new_specs=new_specs)
        obs = result.as_dict()["observations"][0]
        return {
            "strategy": strategy,
            "accepted": obs["accepted"],
            "reason": obs["reason"],
            "timings": result.timings,
            "new_demonstrated_capacity": obs["new_demonstrated_capacity"],
            "required_capacity": obs["required_capacity"],
            "formal_capacity_before_drain": obs["formal_capacity_before_drain"],
            "formal_capacity_after_drain": obs["formal_capacity_after_drain"],
            "old_released": obs["old_retired"],
            "drain_aborted": obs["drain_aborted"],
            "premature_release": obs["early_release_of_old"],
            "events": [e for e in result.events
                       if e["kind"] in {
                           "warmup_complete", "instance_trusted", "instance_draining",
                           "wave_accepted", "premature_release", "drain_aborted",
                           "old_generation_retained", "instance_retired",
                       }],
        }
    finally:
        ctl.stop()


def build_cfg() -> ControllerConfig:
    return ControllerConfig(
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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--fault", action="store_true",
                   help="inject a short failure into the first new instance")
    p.add_argument("--json", action="store_true", help="print JSON report only")
    args = p.parse_args(argv)

    cfg = build_cfg()
    report = {s: run(s, cfg, args.fault) for s in ("count", "traffic")}

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for name, r in report.items():
            print(f"\n=== strategy: {name} ===")
            print(f"accepted:                  {r['accepted']}  ({r['reason']})")
            print(f"new demonstrated capacity: {r['new_demonstrated_capacity']:.2f} "
                  f"(required {r['required_capacity']:.2f})")
            print(f"formal capacity:           {r['formal_capacity_before_drain']} -> "
                  f"{r['formal_capacity_after_drain']}")
            print(f"old released:              {r['old_released']}")
            print(f"drain aborted:             {r['drain_aborted']}")
            print(f"premature release:         {r['premature_release']}")
            print(f"timings:                   {r['timings']}")
            interesting = {"wave_accepted", "premature_release", "drain_aborted",
                           "old_generation_retained", "instance_draining",
                           "instance_retired"}
            for e in r["events"]:
                if e["kind"] in interesting:
                    print(f"  t={e['t']:>7} {e['kind']:<24} {json.dumps({k: v for k, v in e.items() if k not in ('t', 'kind')})}")

    print("\n=== comparison ===")
    c, t = report["count"], report["traffic"]
    print(f"count accepted at {c['new_demonstrated_capacity']:.2f} demonstrated capacity; "
          f"traffic accepted at {t['new_demonstrated_capacity']:.2f} "
          f"(required {c['required_capacity']:.2f})")
    print(f"count premature release: {c['premature_release']}; "
          f"traffic premature release: {t['premature_release']}")
    if args.fault:
        print(f"fault run -> count drain aborted: {c['drain_aborted']}; "
              f"traffic drain aborted: {t['drain_aborted']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
