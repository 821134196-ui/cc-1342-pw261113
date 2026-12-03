# rollctl — rolling deployment controller

A rolling deployment controller with three safety properties, exercised
against real local service processes, a real router, and real traffic:

1. **Warm-up before formal traffic.** New instances receive warm-up
   requests *directly* (never through the router). A route is registered
   with the router as not-ready and only becomes routable after the
   instance reports warm-up complete *and* its readiness gate is trusted.

2. **Readiness gate refuses one-success readiness.** `/probe` returns 200
   as soon as warm-up completes — even while the cache is still *cooling*.
   The gate requires several consecutive successes spanning a soak
   interval, and raises the bar while the instance reports a cooling
   cache, so a lone 200 can never mark a whole instance usable.

3. **Draining instances are excluded from formal capacity.** When a wave
   is accepted, the old generation is put into draining: it finishes
   in-flight work, but the router removes its slots from *both* selection
   and capacity accounting. Formal capacity therefore never counts
   instances that are on their way out.

## Progression strategies

* `count` — accept a wave once every new instance passes the readiness
  gate. Capacity is treated as replica count.
* `traffic` — accept only once the **new generation's demonstrated
  capacity** (from successful requests in a sliding window; old-gen
  traffic is not counted) reaches `target_fraction * total_capacity`.

The deployer records whether the old generation was released while the
new generation had not demonstrated the required capacity
(`premature_release`).

## Sustained failures only

`finish_drain` watches the generation that is taking over. It holds old
instances for at least `stability_seconds` and, more importantly, refuses
to commit the release while the new generation's demonstrated capacity is
below `release_min_capacity`. If that persists for `failure_grace_seconds`,
the drain is **aborted** and the old instances are returned to service. A
short failure therefore cannot silently release old capacity; after the
failure clears, retirement proceeds normally.

## Layout

| module | purpose |
| --- | --- |
| `rollctl/service.py` | real HTTP instance process (`/warmup`, `/probe`, `/work`, `/drain`, `/undrain`, `/stats`, `/health`) |
| `rollctl/router.py` | real local routing tier + concurrency/capacity control + traffic windows |
| `rollctl/window.py` | sliding window, readiness gate, capacity model (pure, clock-injected) |
| `rollctl/controller.py` | spawn/warm-up/probe/drain/retire lifecycle |
| `rollctl/deployer.py` | wave acceptance strategies and premature-release accounting |
| `rollctl/compare.py` | A/B runner for count vs traffic |

## Running

```bash
pytest tests/                               # ~20s, spawns real processes
python -m rollctl.compare                   # A/B comparison report
python -m rollctl.compare --fault           # include a short failure
```

Tests spawn real processes and take ~20s total.
