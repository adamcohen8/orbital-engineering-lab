# Commissioning and first contact

This example consumes a completed deployment and recovery assessment plus
sampled ground-access rows. It keeps four decisions separate.

| Decision | Evidence owner | Meaning |
| --- | --- | --- |
| Deployment | launch and delivery review | The payload was released and has a valid handoff state |
| Recovery | downstream translation review | The payload reached the declared waypoint within its limits |
| Geometry | ground-access review | The spacecraft was above the declared station mask at sampled epochs |
| Usable link | declared-rate opportunity model | A bounded link estimate was made for each geometry interval |
| Data delivery | public mission scheduler | Produced data fit storage and were delivered by a selected opportunity |

Run the complete public deployment, recovery and contact propagation with the
integrated command.

```bash
python -m examples.engineering_confidence.commissioning integrated \
  outputs/engineering-confidence/commissioning-run
```

The command sends the physical recovered chaser terminal state into the public
ground-access scenario. It retains deployment, recovery and contact receipts
alongside the commissioning assessment. It can be re-run from those receipts
without changing the source configurations.

For a separately retained recovery assessment and contact sample product, use
the evidence-only adapter.

```bash
python -m examples.engineering_confidence.commissioning \
  outputs/engineering-confidence/recovery-case.json \
  outputs/engineering-confidence/contact-samples.json \
  outputs/engineering-confidence/commissioning.json
```

The contact input may be a JSON array of rows or an object with a `samples`
array. Each row contains `time_s`, binary `access`, and an optional
`station_id`. Contiguous sampled access rows become bounded geometry windows.
The adapter then creates one commissioning observation and downlink
opportunities and sends them to `sim.analysis.mission_scheduling`. Storage
capacity, data volume and the declared fixed data rate are explicit inputs.

The report retains five useful dispositions.

- `pass` has deployment, recovery, sampled geometry and delivered data.
- `delayed` omits the first geometry window and tests the next opportunity.
- `missed` has no geometry and therefore no usable-link or delivery claim.
- `recovered_next_opportunity` retries delivery using the next window.
- `resource_depletion` keeps geometry while reducing storage below the
  produced data volume.

If deployment or recovery fails, all downstream contact and delivery fields
remain `not_evaluated`. A geometry window establishes visibility at the
sampled cadence. It does not establish RF margin, packet integrity, routing,
acknowledgement or delivered data. The scheduler result is a bounded exact
storage-and-opportunity calculation under the declared rate assumptions.

The example is intended to consume the public launch and ground-access
fixtures. Older private launch or rendezvous inputs must not be substituted
when creating a public release.

The integrated example checks the first consumer sample against the
recovered state product, including remaining mass and UTC epoch. Over
24 hours with 60 s samples the Colorado Springs site yielded no windows.
An illustrative second site at 24° N, 0° E yielded five. Skipping its first
window still allowed scheduled delivery. Halving storage prevented it.
Only intervals with a following sample count toward contact time. These
results use an assumed data rate. They cannot establish actual reception
or acknowledgement. Inspect both entries in `commissioning.json` under
`stations`. The top-level outcome table retains the Colorado Springs case.
