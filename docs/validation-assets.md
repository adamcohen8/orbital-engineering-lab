# Validation asset store

Validation evidence identifies the exact bytes used by a reference check. A
source URL is useful provenance, but it is not an immutable identity. OEL's
content-addressed validation asset store keeps a verified copy under its
SHA-256 digest and records how that copy was obtained.

The store is local and works without network access after assets have been
imported. It is suitable for public fixtures, private restricted inputs and
external references with different redistribution terms. A restricted asset
is still useful for a local validation run, but it cannot be included in a
portable public bundle without an explicit policy decision.

## Create and inspect a store

```python
from sim.validation_assets import AssetStore

store = AssetStore("outputs/validation-assets").initialize()
store.import_file(
    "fixtures/reference.dat",
    asset_id="reference-dat-v1",
    source_url="https://example.invalid/reference.dat",
    provider="Example Provider",
    version="2026-01",
    license="CC-BY-4.0",
    redistribution="allowed",
    consumers=["reference-check-v1"],
)

print(store.inventory())
print(store.verify("reference-dat-v1"))
print(store.estimate_space())
```

`import_file` hashes the source before it is committed. It writes the object
to a digest-derived path and commits the record atomically. Re-importing the
same asset is idempotent. Reusing an asset ID with different bytes or
provenance raises an error. The store never replaces an existing object.

For a network source, `fetch` downloads to a temporary file and verifies the
expected digest before importing it.

```python
store.fetch(
    "https://example.invalid/reference.dat",
    expected_sha256="<64 lowercase hexadecimal characters>",
    asset_id="reference-dat-v1",
    provider="Example Provider",
    version="2026-01",
)
```

`verify` reports a missing or corrupt object without changing it. A source
that changes at its original URL therefore produces a checksum failure. It
does not alter the recorded identity.

## Portable bundles and restore

Allowed assets can be exported to a directory containing a manifest and
digest-addressed objects.

```python
store.export_bundle("outputs/validation-assets-bundle")
restored = AssetStore.restore_bundle(
    "outputs/validation-assets-bundle",
    "outputs/restored-validation-assets",
)
```

The exporter refuses restricted and prohibited assets by default. This keeps
redistribution policy attached to the data rather than to an operator's copy
command. Prohibited assets remain refused even when restricted export is
explicitly enabled. A consumer can use `resolve` by asset ID or
`resolve_digest` by content hash after restoration.

The bundle format is intentionally simple. `manifest.json` stores the full
provenance records, while each object lives at
`objects/sha256/<first-two-hex>/<remaining-hex>`. Restore validates every
object before committing it. Interrupted copies leave only temporary files,
which are ignored by subsequent reads.

Records may name parent asset digests. Parents must already be available when
an asset is imported, and a portable bundle must contain the complete parent
chain. Missing parents, unknown metadata fields and symlinked store or bundle
components are rejected before any restore is committed. A modified object
also fails its recorded size and digest checks.

## Existing validation workflows

The Phase 4 asset checker accepts an optional store. It first uses the
configured workspace path and then resolves a matching asset ID from the
store when the workspace copy is absent.

```bash
python -m validation.phase4_assets \
  --asset-store outputs/validation-assets \
  --json
```

External-reference manifests accept the same store through
`load_external_reference_manifest(..., asset_store=...)`. A stored object is
accepted only when its digest matches the manifest-bound file identity. The
store does not change a reference manifest's provider, thresholds, model
limitations or scientific disposition.

If a source has changed, import the new bytes under their new digest and
review them as a new reference. Do not edit an old record or replace a
manifest's checksum to make a check pass. If the original bytes cannot be
recovered, report the dependent validation as unavailable and retain the
recorded checksum and acquisition information.

Use `propose_replacement` to prepare a replacement report without changing
the store.

```python
proposal = store.propose_replacement(
    "reference-dat-v1",
    "fixtures/reference-dat-2027.dat",
    source_url="https://example.invalid/reference-dat-2027.dat",
    version="2027",
)
```

The report keeps the original asset ID and digest, gives the candidate a new
digest-derived identity, lists the original record's affected consumers and
marks each consumer for requalification when the bytes differ. Import the
candidate only after review, using the original digest as its parent. The
prior record and any evidence that consumed it remain untouched.

## Space and handling

`estimate_space` counts unique content-addressed objects, so duplicate
records do not inflate the projected byte count. The store creates parent
directories inside its selected root and rejects unsafe asset IDs. It does
not delete old objects. Review the inventory and any applicable licensing
terms before moving or archiving a store.

The store records source paths for local provenance. Portable reports should
use source URLs, provider and version fields for human-facing provenance and
the digest for identity. Paths can be machine-specific and should not be
treated as portable references.
