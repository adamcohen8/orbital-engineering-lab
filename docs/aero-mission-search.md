# Bounded atmospheric-mission search

`sim.analysis.aero_search` provides deterministic search orchestration for
atmospheric steering studies. The caller supplies an OEL mission runner
that handles propagation, attitude, thermal modeling, and fuel accounting.

The search definition uses the `oel.aero_mission_search.v1` schema. A problem
contains a JSON-compatible `candidate_base`, bounded variables with dotted
paths, an objective, constraints, an evaluation budget, and optional holdout
cases. Explicit `values` are recommended for published studies. A `grid`
count creates an evenly spaced deterministic grid.

Pass your OEL mission runner to `run_screen` below. It must accept one
candidate configuration and return a mapping with a `summary` containing
`plane_change_deg`, `peak_load_g` and the mission feasibility flag.

```python
from sim.analysis import run_aero_mission_search, write_aero_search_evidence

problem = {
    "schema_version": "oel.aero_mission_search.v1",
    "name": "partial-plane-screen",
    "candidate_base": {"mode": "aero", "fidelity": "screen", "target_deg": 10.0},
    "variables": [
        {"name": "bank", "path": "bank_deg", "initial": 90.0,
         "lower": 70.0, "upper": 90.0, "values": [70.0, 90.0]},
    ],
    "objective": {"quantity": "plane_change_deg", "sense": "maximize"},
    "constraints": [{"quantity": "peak_load_g", "upper": 5.0}],
    "evaluation_budget": 8,
    "require_runner_feasible": False,
}


def run_screen(run_case):
    result = run_aero_mission_search(problem, run_case)
    return write_aero_search_evidence(result, "outputs/partial-plane-screen")
```

The search retains every evaluated candidate, including runner failures.
By default, a runner result with `feasible=False` fails selection even when
all numerical constraints pass. A runner that omits the flag leaves feasibility
to the declared search constraints. If present, the flag must be Boolean.

Set `require_runner_feasible=False` only to compare partial outcomes. The
example permits selection of an incomplete pass. If selected, it receives
the disposition `partial_recovery_candidate_found`. A partial pass does
not demonstrate successful orbital recovery.

## Holdouts and evidence

Pass `holdout_runner(candidate, overrides)` as the `holdout_runner` keyword
argument to evaluate the top `holdout_top_k` candidates under each declared
condition. Holdouts follow the same feasibility policy as nominal cases.
Check `runner_feasible`, `partial_recovery` and `violations` on each record.
Holdout outcomes do not change the nominal ranking.

`write_aero_search_evidence` saves a digest-bound `aero_mission_search.json`.
`read_aero_search_evidence` verifies the digest without running the mission.
`replay_aero_search_evidence(path, run_case)` reruns the selected candidate
and compares its numeric summary metrics and feasibility flag. Missing or
invalid metrics produce a mismatch. Check for `status="replayed"` as well
as `matched=True`. With no selected candidate the runner is never called.

The selected candidate is the best found within the declared grid and budget.
The packet sets `global_optimum_claim` to false. A matching replay does not
establish model validity or hardware qualification.
