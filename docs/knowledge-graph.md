# Offline knowledge graph

Experimental discovery for the installed local edition. It reads the catalog packaged with this build. No service, Git checkout or model is needed.

```sh
oel knowledge search "Can I fit a TLE from a saved trajectory?"
oel knowledge explain cap:fit_review
oel knowledge why cap:fit_review
oel knowledge consumers product:mission_schedule
oel knowledge path product:review_arc product:tle
oel knowledge impact sim.data_io.fit
oel knowledge coverage
oel knowledge explore oel-map.html
```

Open the new HTML file locally. It contains an interactive copy of the index. The writer refuses to overwrite an existing file. Use a different filename for each export. Pass a previous public catalog JSON to `--compare` for revision differences. Treat an index as a guide to source and contracts. A search miss is inconclusive. Verify dependencies, preflight, validation evidence and the active MCP catalog before offering an operation.

## Combine capabilities

Choose operations for the question. Examples illustrate individual uses.
The agent decides how to combine tools.

```sh
oel knowledge search "when is a station visible"
oel knowledge compose cap:ground_access cap:onp cap:link_budget
oel knowledge explain cap:ground_access
```

The order of the IDs has no significance. Both analyses can consume the
same ECI history. The station still needs a location and masks. RF analysis
needs terminal definitions and thresholds. Visibility alone cannot
establish delivery.

- `connections` compares outputs and inputs with the same product ID.
  A candidate shares the declared unit, frame and time convention. A mismatch
  lists differing descriptions. Unknown fields require inspection.
  No unit conversion, epoch alignment or frame transform is inferred.
- `open_inputs` includes external and conditional inputs. Check each
  condition. Other producers are discovery leads.
- `conflicts` identifies known restrictions between chosen operations.
  For example, paired docking integration excludes simultaneous thermal
  resource coupling. Check the stated scope before ruling out a separate
  analysis. An empty list does not prove compatibility.
- `registry_products` lists broader lifecycle product kinds separately.
  They can group the same inputs under a different name. Check the contract
  before requesting additional data or assuming interchangeability.
- `prerequisites` preserves upstream digest bindings and requirements.
  `related_capabilities` explains combinations that may need an adapter
  or supplied artifact.
- Read the limits and cited contracts. Validate assembled inputs with
  the actual interface. The graph never executes or authorizes a study.

Use OGP for catalog-style mean elements such as TLEs. Use ONP for
configurable numerical propagation. TEME and ECI histories have different
frame contracts.

## Before editing an implementation

```sh
oel knowledge preflight "extend the docking contact model" --limit 2
oel knowledge preflight cap:sequential_od
oel knowledge why cap:docking --property primary_numerical_language
oel knowledge explain stage:docking.pair
```

Review owners, consumers, regression tests and sources. Use an exact capability
ID for a single brief. Follow `impact` for additional dependencies.
Rust is the primary implementation for shared engineering calculations.
Python handles orchestration, bindings, independent references and editable
flight software templates. Inspect legacy host calculations and callbacks
separately. The observed backend remains unknown until verified in matching
stage receipts. Check input, source and binary identity. Linked tests carry
no current qualification claim.

## Reading the graph

Search by engineering question or exact identifier. Follow the ID with
`explain` and use `--offset 24` for another page. `impact` follows direct and
indirect dependencies up to three steps by default. Use `--depth 1` through
`--depth 6` to change that bound. Static imports may be optional or used
only for typing. A linked test points to a check to run.

On the Overview tab, choose a subsystem or one of the starting questions.
Use Capabilities for products and contracts, Software for implementation owners,
Evidence for tests and review tables, and Decisions for policy. Trace path
follows declared inputs and outputs. The details panel lists the same
connections as the diagram and includes conditions. Changes compares IDs,
metadata and links with the earlier snapshot and flags evidence to recheck.
An old HTML file stays on its original revision. Regenerate after an update.

For MCP, read `oel://agent/workflows/v1` and `oel.describe_capabilities.v1`.
To restrict discovery to the tools a session actually lists, append
`--active-tools` with a comma-separated list of tool IDs to a query or export.
An empty string hides all MCP tool nodes. Without that option the offline
graph describes possible interfaces. No filter grants access.
