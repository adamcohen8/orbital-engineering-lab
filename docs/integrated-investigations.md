# v1.7 integrated investigations (J1–J5)

The OEL ORBINT development set includes five small, deterministic, public
teaching fixtures. They are integration studies, not a fixed example catalog:
each one combines a plain-language question, a source receipt, an as-of
history, a frozen plan, a negative control, an independent check, and a
portable replay route. The maintained OEL owners still perform the physics and
statistical calculations.

## The analyst/evaluator boundary

`prepare` issues a sealed packet containing the discovery history and the plan.
Rows after the cutoff, the generator's reference result, and confirmation
measurements are not in that packet. A packet has a `sha256` receipt and can be
copied to another directory or machine. `replay` reconstructs the trusted
fixture from its public study ID, mode and seed, then checks the packet digest.
Replay is an integrity and deterministic-reproduction check; it is not a
physical-accuracy qualification.

`run` is a convenience for local evaluator-side development. Its result keeps
the issued packet and the assessment as separate sealed products. The
assessment reports coverage, estimates and limits, alternatives, rejected
explanations, frozen predictions, independent outcomes, unresolved questions
and a reproduction receipt. It never sets `intent_established` to true.

The J5 result is especially important: it is a public teaching replica, not a
live blind score. A real blind exam needs an independently held evaluator
workspace and a separately protected answer key. The public fixture only tests
the receipt and workflow boundary.

## Studies

| ID | Question | Public fixture and owner | Deliberate limit |
| --- | --- | --- | --- |
| J1 | Which effective force combinations are supported by an unknown spacecraft's tracking arc? | `force_properties.py` → `sim.orbint.force_properties.infer_forces`, with an independent U3 sensitivity check | Area, mass, density and coefficient components remain conditional without an independent scale. |
| J2 | Which stationkeeping rule survives a withheld mapping-mission cycle? | `stationkeeping.py` + `policy_study.py` → `issue_models`, `rank_models`, `confirm_models` | The telemetry-removed protocol is specified, but this public fixture is not an operational telemetry product. |
| J3 | Does increased atmospheric forcing explain an anomaly better than nuisance alternatives? | `change_environment.py` → `issue_changes` and `assess_changes` | Density and projected area are an effective product; attitude information is reserved for a later revision. |
| J4 | Can a historical phase timeline be reconstructed from a contiguous as-of history? | `portable_pass.py` and the public TDM → investigation history and portable replay | The checked-in source is synthetic, so the archival gate is explicitly unavailable and no real mission claim is made. |
| J5 | Can an agent issue a falsifiable, uncertainty-aware explanation from an unfamiliar evidence folder? | J2 teaching replica → blind submission receipt and evaluator unlock | The four public case types exercise workflow behavior only; no live-agent score is reported. |

Both `targeted` and `brute_force` are accepted as declared search methods. The
public fixtures keep the brute-force budgets bounded and report their actual
coverage; they do not claim the thousands-of-hypotheses scale proposed for a
later qualification campaign.

## Python API

```python
from sim.orbint.integrated_investigations import (
    list_studies, prepare, replay, run,
)

catalog = list_studies()
packet = prepare("J2_stationkeeping", mode="targeted", seed=170)
print(packet["sha256"])
print(replay(packet))

# Evaluator-side development convenience. This opens the confirmation interval
# only in the evaluator result, not in `packet`.
bundle = run("J2_stationkeeping", seed=170)
print(bundle["assessment"]["data"]["outcome"])
print(replay(bundle))
```

The equivalent shell entry point is:

```bash
.venv/bin/python examples/tracking_od/investigations.py list
.venv/bin/python examples/tracking_od/investigations.py prepare J2_stationkeeping \
  > /tmp/j2-packet.json
.venv/bin/python examples/tracking_od/investigations.py replay /tmp/j2-packet.json
.venv/bin/python examples/tracking_od/investigations.py run J3_atmospheric_anomaly
```

`prepare` and `replay` execute deterministic fixture preparation/reconstruction
and therefore are compute operations, even though they do not open a live
confirmation interval. The interface route must not advertise them as
read-only metadata calls.

## J5 blind submission protocol

The blind route keeps the evaluator action explicit:

```python
from sim.orbint.integrated_investigations import prepare, submit_blind, unlock_blind

packet = prepare("J5_blind_ai")
submission = submit_blind(
    packet,
    {
        "baseline": {"hypothesis": "passive_drift"},
        "competing_hypothesis": {"hypothesis": "altitude"},
        "falsification": {"test": "withheld correction cycle"},
        "prediction": {"hypothesis": "altitude", "horizon": "one cycle"},
        "uncertainty": {"statement": "conditional on the tested policy set"},
    },
)
assessment = unlock_blind(packet, submission)
```

An incomplete submission returns `insufficient_inputs` and a minimal request;
it cannot unlock future evidence. A complete submission is bound to both the
packet and submission digests. The returned teaching assessment records the
owner receipt and a teaching classification keyed to the named preference.
The example does not grade the quality of free-text reasoning. Independent
review is marked `not_executed`. Use `verify` for integrity and `replay` to
reconstruct the packet and recompute the assessment from the public inputs.

## Verification matrix

`sim/tests/test_integrated_investigations.py` checks:

* all five packets are JSON-ready, cutoff-bounded, and replayable;
* J1 preserves effective-parameter ambiguity and the independent sensitivity
  receipt;
* J2 completes discovery, selection and confirmation, and its optional
  equivalent control stays ambiguous. The separately implemented
  crossing-longitude evaluator is recorded as `not_executed` until that owner
  exists;
* J3 selects the environmental-change control while the matched impulse case
  selects the impulse control, with the effective-product limit retained. Both
  matched alternatives are actually executed;
* J4 successfully replays the portable history while keeping the archival gate
  unavailable; and
* J5 rejects incomplete submissions, enforces receipt binding, unlocks only a
  complete submission, labels the public teaching classification explicitly,
  does not invent a second-reviewer result, and reproduces the saved
  assessment.

Run the focused verification with:

```bash
MPLBACKEND=Agg .venv/bin/python -m pytest -q \
  sim/tests/test_integrated_investigations.py
```

The J2 owner fit is intentionally larger than the other teaching fixtures.
The test uses one deterministic cached evaluator result; the optional matched
controls are available through `run(..., controls=True)` when a qualification
receipt is wanted. Nothing in these fixtures promotes synthetic evidence to an
operational or historical conclusion.

## Installed fixture data

The core loader reads only OEL-owned files from
`share/oel/examples/tracking_od` (or the trusted source checkout during
development). A wheel containing these studies must retain the following
companion files alongside `investigations.py`:

* `force_properties.py`, `physical_constraints.py`;
* `policy_study.py`, `stationkeeping.py`, `behavior.json`, `long_history.py`;
* `change_environment.py`; and
* `portable_pass.py`, `public_reduced_geometric_azel_range.tdm`, and
  `public_tdm_fit_holdout_problem.json`.

`change_environment.py` also resolves the public
`share/oel/configs/automation_smoke.yaml` data file. The loader does not import
an unrelated `examples` package from `sys.path`.
