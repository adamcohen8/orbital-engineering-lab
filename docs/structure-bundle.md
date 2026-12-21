# Portable structure bundles

`sim.orbint.structure_bundle` packages the three O1 structure products into a
single sealed JSON document. It is the portable boundary between structure
inference and the C investigation lifecycle.

The package contains these products.

- `structure_library` identifies the tested family, reference system, frame,
  units, and known limits.
- `structure_fit` is the sealed discovery fit from
  `sim.orbint.structures.fit_structure`.
- `structure_comparison` is the sealed independent comparison from
  `sim.orbint.structures.compare_structures`.

Each product keeps its own schema and digest. The outer document uses
`oel.orbint.structure_bundle.v1` and records a product digest inventory. The
fit and comparison cross-link through the sealed fit digest. The comparison
must therefore be independently produced before it can enter a bundle.

## External links

An investigation is linked with an opaque pin containing `branch`, `revision`,
and the C receipt SHA-256. Optional `investigation_product_pins` identify the
specific C products used by the structure study. `source_pins` identify raw or
derived source records. These are references only. Packaging and replay never
open a C directory or follow a source path. A bundle remains valid when it is
copied to another machine, while a missing or changed external record remains
visible to the caller.

```python
from sim.orbint.structure_bundle import package_structure_bundle, replay_structure_bundle

bundle = package_structure_bundle(
    library,
    sealed_fit,
    sealed_comparison,
    investigation_pin={"branch": "main", "revision": 2, "sha256": receipt_sha256},
    investigation_product_pins={"history": history_sha256},
    source_pins={"tracking-arc": source_sha256},
)
receipt = replay_structure_bundle(bundle, expected_sha256=bundle["sha256"])
```

`write_structure_bundle`, `read_structure_bundle`, and
`relocate_structure_bundle` provide a safe regular-file workflow. Publication
is atomic and refuses an existing target or symbolic link. Relocation preserves
the semantic bundle digest. `replay_structure_bundle` verifies the outer and
inner digests, schema cross-links, and external pin shape. It reports
`physical_accuracy_established: false`, because integrity of a portable record
does not qualify the dynamics, the observations, or the independence of the
linked investigation.

For numerical replay, pass the complete independent confirmation object as
`observations` together with its canonical digest. The bundle then records
`replay.method: "same_engine_if_complete_observations"`. Replay calls the
registered structure fit and comparison owners from the stored request and
observations, and requires both regenerated sealed digests to match. If the
confirmation rows are omitted, the method is `content_and_schema` and replay
is limited to integrity and schema checks.

The bundle does not copy C products, source files, evaluator material, or
secret truth labels. It also does not run a solver. Use the investigation
replay workflow and the structure comparison owner for scientific replay and
forecast assessment.
