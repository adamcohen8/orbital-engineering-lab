# Which decisions survive changes in inputs and resolution?

These examples use the same requirements as the [computing and imaging studies](README.md). The two questions have different evidence. Discovery looks for changes in outcome across a bounded domain. A numerical audit checks whether a decision at one physical input survives a change in resolution. Only a separately declared confirmation campaign contributes independent trials.

## Run and verify

Use the activated source environment with campaign access. Run from the repository root with fresh destinations. Allow about 1 GiB of working space for these examples in addition to the workspace reserve. Each computing search allows 54 evaluations including two holdouts, then at most nine audit runs. The imaging study allows 16 evaluations including two holdouts and nine audit levels using the same source history. The confirmation example reserves four fresh trials and nine audit runs. Run the ordinary validation checks for the two trusted base scenarios first.

```bash
python run_simulation.py --config examples/engineering_confidence/computing.yaml --validate-only
python run_simulation.py --config configs/spacecraft_resources_demo.yaml --validate-only

for name in monitor suspend imaging; do
  python -m examples.engineering_confidence.boundaries run "$name" "outputs/edge-$name"
  python -m examples.engineering_confidence.boundaries verify "$name" "outputs/edge-$name"
done

python -m examples.engineering_confidence.confirmation run monitor outputs/edge-monitor outputs/edge-fixed
python -m examples.engineering_confidence.confirmation verify monitor outputs/edge-monitor outputs/edge-fixed
```

Each discovery directory contains the frozen `plan.json`, a `boundary.json` with individual cases and terminal cells, and an `audit.json` with selection reasons, unexamined cases and full convergence evidence. The confirmation directory contains a separate campaign, plan, `assessment.json` and audit. Use `verify` on the checkout used for execution. It checks retained evidence without running a solver. The worked examples bind their implementation and fixture identities. Changing those sources requires a new study.

## Read a boundary

[Boundary plans](../../sim/analysis/confidence_boundary.py) take one or two axes with physical units, ordered levels and a requested width per axis. [The sensitivity bridge](../../sim/execution/confidence_refinement.py) accepts a verified one-axis sweep or two-parameter grid. For each point the trusted runner returns an explicit status. Completed observations include metric evidence and a regime identifier. Return `uncertain` for noisy classifications, `out_of_domain` for unsupported inputs, or `error` for a failed solve, with a reason. A noisy observation requires its own confirmation design. The boundary algorithm assigns no probability to any of these points.

- The initial grid establishes candidate intervals or rectangles. One-dimensional transitions are bisected. Two-dimensional cells include a center probe when budget permits. A subdivision reuses previously evaluated corners and centers. The exploration fraction reserves part of the remaining call budget for apparently uniform interiors.
- Follow a cell's `witnesses` into `cases` for the actual inputs, findings, margins and case identities. A `mixed` cell contains a pass and failure in one regime. A `discontinuous` cell spans different regimes and can contain a change of decision. Invalid evidence terminates subdivision of that cell. No root is inferred across a gap.
- Inspect `widths` and `stop` together. A call, storage, precision, depth or exploration limit can leave a cell wider than requested. Holdout coordinates are reserved before exploration and evaluated separately. Worst margins and ranking exclude those points. Worst cases are reported separately per requirement because their units differ.
- `max_storage_bytes` reserves space for compact case records, with a strict maximum per record. Budget detailed solver histories and artifact directories separately. The plan records the full declared domain. No sampling strategy here excludes a disconnected island between observations.

## Read an audit

Declare an [audit policy](../../sim/analysis/confidence_audit.py) in the plan source before execution. The policy includes a convergence template, maximum cases and calls, absolute proximity by requirement, an independent random seed and count, an event-time tolerance and optional ranking. A fixed campaign can rank an observed quantity. A boundary study can also rank a design axis. Use `select_audit` to inspect the selected identities and reserved work without running a solver.

A deterministic hash order selects the random subset independently of margin magnitude. The remaining slots prioritize the winning design, boundary witnesses, near-limit results, close alternatives, failures and extrema. Reasons can overlap. Inspect `unexamined` and `ineligible` for coverage gaps. Exact ties use stable case identities. Neither rule establishes global optimality.

`run_audit` builds all selected runners before requesting any level. The existing solver adapters enforce their resource estimates and validate the numerical controls. The audit requires a decreasing numerical axis, at least three levels, two successive comparisons, explicit decisions, matched event sequences and a required metric. The initial policy conservatively blocks an audit for any failed comparison, including a changed decision within a loose metric tolerance. Decision fields named after a source requirement must also reproduce its original status. Check the reported effective steps, event times, source configuration, fixed realization and common physical identity. Each owner must supply those identities truthfully. Unsupported stochastic time processes need a separate coupling model.

Use `verify_audit` with the original plan digest. A blocked audit leaves the original ledger intact. Resolve the discrepancy and repeat the affected population with a new frozen policy before relying on that conclusion. Stability applies only to the audited subset. It provides no independent physical validation.

## Worked observations

The synthetic computing study varies **area per radiator face** on two equal faces and the requested burst load. Both policies use the same nominal charge and range. The search ranks passing points by the largest observed workload. Two reserved points check the response away from the initial grid. They do not confirm the selected design.

In the development run each policy used 50 discovery calls and two holdouts. Two mixed cells reached widths of 40 m² and 10 kW. Three mixed cells stopped at 80 m² and 20 kW because the next subdivision would exceed the budget. The 237.5 kW holdout passed and the 267.5 kW holdout violated the battery floor. The selected monitor design used 420 m² per face at 255 kW. At 95% initial charge its minimum charge was about 20.66%. With a fresh uniform initial charge from 85% to 95%, all four trials missed the 20% floor. Their minimum charges ranged from 13.92% to 16.62%. These four trials exercise population isolation. Even four successes would be insufficient for a 99% reliability demonstration at 95% confidence.

Thermal audits keep both the 2 s output clock and the 1 s controller clock fixed while refining the thermal step through 1, 0.5 and 0.25 s. They check accepted intervals, changes in service, and the thermal, battery and service margins. The nine confirmation audit runs left the denominator at four.

The imaging example keeps the SAT-A windows fixed and varies the delivery deadline. The failed and passed endpoints were 94.921875 s and 95 s. The separate 94.99 s and 95.01 s checks failed and passed respectively. The earlier deadline left the image in storage. The history audit uses the existing retention owner at 120, 60 and 30 s, preserving the producer's states and events. It tests sensitivity to recorded history spacing only.

See the [analytic search tests](../../sim/tests/test_confidence_boundary.py), [numerical counterexamples](../../sim/tests/test_confidence_audit.py) and [coupled regression tests](../../sim/tests/test_confidence_boundaries_example.py). The single-root fixture reaches a width of 1/128 with nine evaluations, saving 120 calls versus the 129-point dense reference. The deliberately missed island test illustrates the limit of that comparison.
