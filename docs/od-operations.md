# Continuous OD operations

`sim.od_operations` is the operational boundary around OEL's continuous
tracking estimator. It retains every attempted update, keeps estimator
revisions immutable, and publishes an orbit product only after the declared
quality policy returns `accepted`.

The estimator's numerical evidence remains in the existing continuous OD
revision tree. The operations ledger records the request, quality policy,
disposition, source identity and the exact revision used for the product.
Rejected, stale, unobservable, degraded and review-required attempts remain
available for inspection. They never silently replace the last issued product.

## Policy

Every issue request supplies a JSON policy with these required fields.

```json
{
  "max_age_s": 3600,
  "max_position_sigma_m": 250,
  "max_rejected_fraction": 0.10,
  "min_accepted_epochs": 3,
  "warning_fraction": 0.90
}
```

The policy may also set `min_nis_per_dof` and `max_nis_per_dof`. The quality
owner validates all values. A product can be issued only when the returned
status is `accepted` and `can_issue` is true. A `degraded` result is retained
as evidence and requires analyst disposition.

## CLI

Run an initial update with an explicit forecast and policy.

```bash
python -m sim.od_operations issue problem.json \
  --ledger outputs/operations \
  --policy policy.json \
  --forecast-times-s 3600 21600 86400 \
  --issued-at-s 1800
```

Append newly delivered observations with the same fixed problem and estimator
contract.

```bash
python -m sim.od_operations issue problem-with-new-data.json \
  --ledger outputs/operations --policy policy.json --append
```

Late observations use a revision tied to the exact parent manifest digest.

```bash
python -m sim.od_operations revise corrected-problem.json \
  --ledger outputs/operations --policy policy.json \
  --parent-sha256 PARENT_MANIFEST_DIGEST \
  --reason "late station pass delivery"
```

An interrupted update leaves `operations/operation-NNNNNN.building`. Verify it
first, then resume the unchanged request.

```bash
python -m sim.od_operations verify --ledger outputs/operations
python -m sim.od_operations resume --ledger outputs/operations
```

Use `inspect` to see the latest attempt and `issued.json` to find the latest
accepted product. Use `replay` with a fresh output directory to rerun the
numerical current vintage without mutating the operations ledger.

## Operational invariants

- Measurement IDs are deduplicated by the continuous OD owner. Conflicting
  duplicates are rejected.
- A closed epoch cannot be changed by an append.
- Late data must name the exact published parent and a human-readable reason.
- Initial conditions, force model, parameter basis, estimator limits and gate
  policy are immutable across an append.
- Forecast times are explicitly propagated from the terminal filtered state.
  They do not use holdout observations or a smoother.
- A cross-platform OS advisory writer lock prevents concurrent ledger updates.
  The lock inode is retained and the OS releases ownership when its process
  dies. An unfinished operation still requires inspection or explicit resume.
- Request, result, disposition, source and parent digests are verified before
  a product is consumed.
- Each completed operation writes a non-rendered `engineer-review.json` beside
  its result, and the manifest records both the packet digest and file digest.
  This receipt is produced for accepted and non-issuable dispositions alike;
  optional plots and Markdown rendering are analyst-side review actions.
- Failed operations are preserved for recovery and forensic review.
