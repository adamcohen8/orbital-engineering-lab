"""Append-only operational wrapper for continuous tracking OD.

The estimator is deliberately kept in ``sim.pro_tracking_od.continuous``.
This layer provides a small operations contract suitable for a daily ground
processing job.  An operation is immutable after completion.  A failed or
interrupted operation remains in its ``.building`` directory for inspection
and may be resumed only when its request digest is unchanged.
"""

from __future__ import annotations

import copy
import json
import os
import stat
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from sim.estimation.augmented_dynamics import canonical_digest
from sim.od_operations.quality import validate_policy
from sim.pro_tracking_od.continuous import (
    _covariances_by_epoch,
    _published_revision,
    file_sha,
    normalize_rows,
    replay_continuous_tracking_od,
    revise_continuous_tracking_od,
    run_continuous_tracking_od,
    source_identity,
    validate_problem,
)

OPERATION_SCHEMA = "oel.od_operations.v1"


class OperationError(ValueError):
    """Raised when an operational request cannot be safely accepted."""


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise OperationError(f"cannot read operation receipt {path}") from exc


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _digest_file(path: Path) -> str:
    return file_sha(path)


def _operation_number(name: str) -> int:
    if not name.startswith("operation-"):
        raise OperationError("invalid operation directory")
    try:
        return int(name.rsplit("-", 1)[1])
    except (ValueError, IndexError) as exc:
        raise OperationError("invalid operation directory") from exc


def _ephemeris_samples(source):
    if source is None:
        source = []
    if not isinstance(source, Sequence) or isinstance(source, (str, bytes, Mapping)):
        raise ValueError("operational ephemeris must be a sequence of samples")
    quality_ephemeris = []
    for row in source:
        if (
            not isinstance(row, Mapping)
            or not all(key in row for key in ("time_s", "state", "covariance"))
        ):
            raise ValueError("operational ephemeris samples require time_s, state and covariance")
        quality_ephemeris.append(
            {"time_s": row["time_s"], "state": row["state"], "covariance": row["covariance"]}
        )
    return quality_ephemeris


def _quality_disposition(
    result: Mapping[str, Any],
    policy: Mapping[str, Any],
    *,
    issued_at_s: float,
    ephemeris: Sequence[Mapping[str, Any]] | None = None,
):
    """Return a normalized disposition without hiding a quality failure.

    The shared quality owner is the only authority allowed to issue a product.
    A missing or invalid quality owner therefore fails the operation rather
    than silently producing an operational disposition.
    """
    # ``None`` means use the estimator's retained holdout.  An explicitly
    # empty sequence is a deliberate request for no operational forecast and
    # must not silently fall back to that holdout.  Every supplied sample must
    # be complete; dropping a malformed sample could turn missing evidence
    # into an accepted issue.
    source = result.get("holdout", []) if ephemeris is None else ephemeris
    quality_ephemeris = _ephemeris_samples(source)
    from sim.od_operations.quality import assess_solution

    raw = dict(assess_solution(result, policy, issued_at_s=issued_at_s, ephemeris=quality_ephemeris))
    status = str(raw.get("disposition", raw.get("status", "review_required"))).lower()
    aliases = {
        "accept": "accepted",
        "pass": "accepted",
        "ready": "accepted",
        "review": "review_required",
        "degraded": "degraded",
        "reject": "rejected",
        "fail": "rejected",
    }
    status = aliases.get(status, status)
    if status not in {"accepted", "degraded", "review_required", "rejected", "unobservable", "stale"}:
        status = "review_required"
    return {"disposition": status, "can_issue": bool(raw.get("can_issue", status == "accepted")), "evidence": raw}


def _make_ephemeris(problem: Mapping[str, Any], result: Mapping[str, Any], times_s: Sequence[float] | None):
    if times_s is None:
        return _ephemeris_samples(result.get("holdout", []))
    requested = [float(value) for value in times_s]
    from sim.od_operations.forecast import forecast_samples

    return list(forecast_samples(problem, result, requested))


def _previous_issued(root: Path) -> tuple[str | None, Mapping[str, Any] | None, Mapping[str, Any] | None]:
    """Load the last issuable vintage for engineer-review comparison."""

    pointer_path = root / "issued.json"
    if not pointer_path.is_file():
        return None, None, None
    pointer = _read(pointer_path)
    operation = pointer.get("operation") if isinstance(pointer, Mapping) else None
    if not operation:
        return None, None, None
    directory = root / "operations" / str(operation)
    result_path = directory / "result.json"
    disposition_path = directory / "disposition.json"
    if not result_path.is_file():
        return str(operation), None, None
    result = _read(result_path)
    disposition = _read(disposition_path) if disposition_path.is_file() else None
    return str(operation), result, disposition


def _write_engineer_review(
    stage: Path,
    product: Mapping[str, Any],
    disposition: Mapping[str, Any],
    *,
    operation: str,
    index: int,
    label: str,
    previous_issued_operation: str | None,
    parent_operation: str | None,
    parent_operation_sha256: str | None,
    previous_result: Mapping[str, Any] | None,
    previous_quality: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Write the non-rendering engineer review receipt for every disposition."""

    from sim.review.od_engineer import build_engineer_review, verify_engineer_review

    result_path = stage / "result.json"
    packet = build_engineer_review(
        product,
        source_sha256=file_sha(result_path),
        operation_quality=disposition,
        operation_metadata={
            "operation": operation,
            "index": index,
            "label": label,
            "result_sha256": canonical_digest(product),
            "parent_operation": parent_operation,
            "parent_operation_sha256": parent_operation_sha256,
            "previous_issued_operation": previous_issued_operation,
        },
        previous_result=previous_result,
        previous_operation=previous_issued_operation,
        previous_quality=previous_quality,
    )
    verify_engineer_review(packet)
    _write(stage / "engineer-review.json", packet)
    return packet


def _estimator_parent(root: Path) -> dict[str, Any] | None:
    pointer = root / "current.json"
    if not pointer.exists():
        return None
    manifest, problem = _published_revision(root)
    return {"manifest": manifest, "problem": problem, "manifest_sha256": canonical_digest(manifest)}


def _expected_estimator_problem(request: Mapping[str, Any], stage: Path) -> dict[str, Any]:
    """Recreate the estimator's normalized problem for crash recovery."""
    parent_path = stage / "estimator_parent.json"
    parent = _read(parent_path) if parent_path.exists() else None
    candidate, _ = _validated_estimator_problem(request, parent)
    return candidate


def _validated_estimator_problem(request: Mapping[str, Any], parent: Mapping[str, Any] | None):
    """Resolve an append delta and apply the estimator's editing rules before identifying fit epochs."""
    candidate = copy.deepcopy(request["problem"])
    if request.get("action") == "issue" and request.get("append") and parent is not None:
        old = parent["problem"]
        old_rows, _ = normalize_rows(old["measurements"])
        new_rows, _ = normalize_rows(candidate["measurements"])
        candidate["measurements"] = old_rows + new_rows
        sources = list(old.get("sources", [])) + list(candidate.get("sources", []))
        candidate["sources"] = list({canonical_digest(row): row for row in sources}.values())
        merged = _covariances_by_epoch(old.get("epoch_covariances", {}))
        for key, value in _covariances_by_epoch(candidate.get("epoch_covariances", {})).items():
            merged[key] = value
        candidate["epoch_covariances"] = merged
    rows, groups, _dynamics, _measurement, _duplicates = validate_problem(candidate)
    candidate["measurements"] = rows
    return candidate, groups


def _committed_estimator(request: Mapping[str, Any], stage: Path, estimation_root: Path):
    """Return a committed report after a crash, without assimilating twice."""
    marker = stage / "estimator.json"
    parent = _read(stage / "estimator_parent.json") if (stage / "estimator_parent.json").exists() else None
    if marker.exists():
        value = _read(marker)
        if value.get("source_identity") != source_identity():
            raise OperationError("estimator commit source/runtime drift")
        manifest, problem = _published_revision(estimation_root)
        if canonical_digest(manifest) != value.get("manifest_sha256"):
            raise OperationError("estimator commit pointer changed during recovery")
        result_path = estimation_root / manifest["revision"] / "result.json"
        if file_sha(result_path) != value.get("result_file_sha256"):
            raise OperationError("estimator commit result receipt changed during recovery")
        return _read(result_path)
    try:
        manifest, _problem = _published_revision(estimation_root)
    except (OSError, ValueError):
        return None
    current_digest = canonical_digest(manifest)
    if parent is not None and current_digest == parent.get("manifest_sha256"):
        return None
    expected_parent = None if parent is None else parent.get("manifest_sha256")
    if manifest.get("parent") != expected_parent:
        raise OperationError("estimator commit parent changed during recovery")
    expected = _expected_estimator_problem(request, stage)
    if manifest.get("problem_sha256") != canonical_digest(expected):
        return None
    if manifest.get("sources") != source_identity():
        raise OperationError("estimator commit source/runtime drift")
    result_path = estimation_root / manifest["revision"] / "result.json"
    result = _read(result_path)
    _write(
        marker,
        {
            "manifest_sha256": current_digest,
            "revision": manifest["revision"],
            "problem_sha256": manifest["problem_sha256"],
            "result_file_sha256": file_sha(result_path),
            "source_identity": source_identity(),
        },
    )
    return result


def _record_estimator_commit(result: Mapping[str, Any], stage: Path, estimation_root: Path):
    manifest, _problem = _published_revision(estimation_root)
    result_path = estimation_root / manifest["revision"] / "result.json"
    _write(
        stage / "estimator.json",
        {
            "manifest_sha256": canonical_digest(manifest),
            "revision": manifest["revision"],
            "problem_sha256": manifest["problem_sha256"],
            "result_file_sha256": file_sha(result_path),
            "source_identity": source_identity(),
        },
    )


class OperationLedger:
    """Durable OD issue ledger backed by an existing continuous OD root.

    ``root`` contains immutable operation receipts and ``estimation`` contains
    the estimator's own verified revision chain.  ``issued.json`` points only
    to the latest accepted product.  A rejected or
    review-required attempt never replaces that pointer.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.estimation_root = self.root / "estimation"
        self.operations_root = self.root / "operations"
        self.current_path = self.root / "current-operation.json"
        self.issued_path = self.root / "issued.json"
        self.lock_path = self.root / ".operations.lock"

    def _lock(self):
        self.root.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(self.lock_path, flags, 0o600)
            metadata = os.fstat(fd)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                raise OperationError("OD operations lock must be a single-link regular file")
            if os.name == "nt":
                if metadata.st_size == 0:
                    os.write(fd, b"\0")
                os.lseek(fd, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise OperationError("another OD operations writer is active") from exc
            else:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    os.close(fd)
                    raise OperationError("another OD operations writer is active") from exc
        except Exception:
            if "fd" in locals() and fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise
        return fd

    def _unlock(self, fd):
        try:
            if os.name == "nt":
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _next_number(self) -> int:
        values = []
        for path in self.operations_root.glob("operation-*"):
            if path.is_dir() and not path.name.endswith(".building"):
                values.append(_operation_number(path.name))
        for path in self.operations_root.glob("operation-*.building"):
            try:
                values.append(_operation_number(path.name.removesuffix(".building")))
            except OperationError:
                continue
        return max(values, default=-1) + 1

    def _parent(self) -> dict[str, Any] | None:
        return _read(self.current_path) if self.current_path.exists() else None

    def _completed_manifests(self) -> list[dict[str, Any]]:
        manifests = []
        current_sources = source_identity()
        for directory in sorted(self.operations_root.glob("operation-[0-9]*")):
            if not directory.is_dir() or directory.name.endswith(".building"):
                continue
            manifest = self._complete_operation(directory)
            if manifest.get("source_identity") != current_sources:
                raise OperationError("operation source/runtime drift")
            manifests.append(manifest)
        for expected_index, manifest in enumerate(manifests):
            if manifest.get("index") != expected_index:
                raise OperationError("operation history has a missing or reordered index")
            if expected_index == 0:
                if manifest.get("parent_operation") is not None or manifest.get("parent_operation_sha256") is not None:
                    raise OperationError("first operation cannot have a parent")
                continue
            previous = manifests[expected_index - 1]
            if manifest.get("parent_operation") != previous.get("operation"):
                raise OperationError("operation ancestry is broken")
            if manifest.get("parent_operation_sha256") != canonical_digest(previous):
                raise OperationError("operation parent digest is broken")
        return manifests

    def _reconcile_journal(self) -> None:
        """Recover pointer writes after an estimator or journal commit crash."""
        manifests = self._completed_manifests()
        if not manifests:
            if self.current_path.exists() or self.issued_path.exists():
                raise OperationError("operation pointer exists without operation history")
            return
        by_operation = {m["operation"]: m for m in manifests}
        pending = bool(list(self.operations_root.glob("operation-*.building")))
        current = _read(self.current_path) if self.current_path.exists() else None
        if current is not None:
            target = by_operation.get(current.get("operation"))
            if target is None or current != target:
                raise OperationError("current operation pointer digest mismatch")
        if current is None:
            _write(self.current_path, manifests[-1])
            current = manifests[-1]
        elif current["operation"] != manifests[-1]["operation"]:
            if pending:
                pass
            elif manifests[-1].get("parent_operation") == current["operation"] and manifests[-1].get(
                "parent_operation_sha256"
            ) == canonical_digest(current):
                _write(self.current_path, manifests[-1])
                current = manifests[-1]
            else:
                raise OperationError("current operation pointer is behind an unrelated operation")
        accepted = []
        for manifest in manifests:
            disposition = _read(self.operations_root / manifest["operation"] / "disposition.json")
            if disposition.get("disposition") == "accepted" and disposition.get("can_issue") is True:
                accepted.append(manifest)
        issued = _read(self.issued_path) if self.issued_path.exists() else None
        if issued is not None:
            target = by_operation.get(issued.get("operation"))
            if target is None or issued.get("manifest_sha256") != canonical_digest(target):
                raise OperationError("issued operation pointer digest mismatch")
            if target not in accepted:
                raise OperationError("issued operation is not accepted")
        if accepted and (issued is None or issued.get("operation") != accepted[-1]["operation"]):
            _write(
                self.issued_path,
                {"operation": accepted[-1]["operation"], "manifest_sha256": canonical_digest(accepted[-1])},
            )

    def _complete_operation(self, directory: Path) -> dict[str, Any]:
        manifest = _read(directory / "manifest.json")
        if manifest.get("schema") != OPERATION_SCHEMA or manifest.get("operation") != directory.name:
            raise OperationError("operation manifest identity mismatch")
        if manifest.get("index") != _operation_number(directory.name):
            raise OperationError("operation manifest index mismatch")
        request = _read(directory / "request.json")
        disposition = _read(directory / "disposition.json")
        if canonical_digest(request) != manifest.get("request_sha256"):
            raise OperationError("operation request digest mismatch")
        if canonical_digest(disposition) != manifest.get("disposition_sha256"):
            raise OperationError("operation disposition digest mismatch")
        if file_sha(directory / "request.json") != manifest.get("request_file_sha256"):
            raise OperationError("operation request receipt mismatch")
        if file_sha(directory / "disposition.json") != manifest.get("disposition_file_sha256"):
            raise OperationError("operation disposition receipt mismatch")
        result = _read(directory / "result.json")
        if canonical_digest(result) != manifest.get("result_sha256"):
            raise OperationError("operation result digest mismatch")
        if file_sha(directory / "result.json") != manifest.get("result_file_sha256"):
            raise OperationError("operation result receipt mismatch")
        engineer_path = directory / str(manifest.get("engineer_review_path", "engineer-review.json"))
        if manifest.get("engineer_review_sha256") or manifest.get("engineer_review_file_sha256"):
            if not engineer_path.is_file():
                raise OperationError("operation engineer review receipt is missing")
            engineer_review = _read(engineer_path)
            if not isinstance(engineer_review, Mapping) or engineer_review.get("sha256") != canonical_digest(
                engineer_review.get("data")
            ):
                raise OperationError("operation engineer review digest mismatch")
            if engineer_review.get("sha256") != manifest.get("engineer_review_sha256"):
                raise OperationError("operation engineer review binding mismatch")
            if file_sha(engineer_path) != manifest.get("engineer_review_file_sha256"):
                raise OperationError("operation engineer review receipt mismatch")
        if disposition.get("disposition") not in {
            "accepted",
            "degraded",
            "review_required",
            "rejected",
            "unobservable",
            "stale",
        }:
            raise OperationError("unknown operation disposition")
        return manifest

    def _begin(self, request: Mapping[str, Any]) -> tuple[int, Path, dict[str, Any]]:
        pending = sorted(self.operations_root.glob("operation-*.building"))
        if pending:
            raise OperationError("an incomplete operation requires resume before a new issue")
        number = self._next_number()
        operation = f"operation-{number:06d}"
        stage = self.operations_root / f"{operation}.building"
        parent = _estimator_parent(self.estimation_root)
        # An issue before the fit boundary can be valid in a sampling gap or
        # after editing. Check the actual filter epochs before journaling.
        issued = request["issued_at_s"]
        if issued < request["problem"]["fit_through_s"]:
            problem, groups = _validated_estimator_problem(request, parent)
            if any(issued < group["time_s"] <= problem["fit_through_s"] for group in groups):
                raise OperationError("Filter epochs must increase and cannot exceed issue time")
        stage.mkdir(parents=True, exist_ok=False)
        payload = dict(request)
        if parent is not None:
            _write(stage / "estimator_parent.json", parent)
        _write(stage / "request.json", payload)
        _write(
            stage / "build_identity.json",
            {
                "schema": OPERATION_SCHEMA,
                "operation": operation,
                "request_sha256": canonical_digest(payload),
                "source_identity": source_identity(),
            },
        )
        return number, stage, payload

    def _recover_stage(self, stage: Path, request: Mapping[str, Any]) -> tuple[int, Path, dict[str, Any]]:
        operation = stage.name.removesuffix(".building")
        identity = _read(stage / "build_identity.json")
        number = _operation_number(operation)
        if identity.get("request_sha256") != canonical_digest(request):
            raise OperationError("incomplete operation request/source drift")
        if identity.get("source_identity") != source_identity():
            raise OperationError("incomplete operation source/runtime drift")
        parent_receipt = stage / "estimator_parent.json"
        if parent_receipt.exists():
            value = _read(parent_receipt)
            if value.get("manifest_sha256") != canonical_digest(value.get("manifest", {})):
                raise OperationError("incomplete estimator parent receipt is corrupt")
        if _read(stage / "request.json") != dict(request):
            raise OperationError("incomplete operation request receipt drift")
        return number, stage, dict(request)

    def _stage_for_request(self, request: Mapping[str, Any]) -> tuple[int, Path, dict[str, Any]] | None:
        digest = canonical_digest(request)
        for stage in sorted(self.operations_root.glob("operation-*.building")):
            identity = stage / "build_identity.json"
            if identity.exists() and _read(identity).get("request_sha256") == digest:
                return self._recover_stage(stage, request)
        return None

    def issue(
        self,
        problem: Mapping[str, Any],
        *,
        append: bool = False,
        policy: Mapping[str, Any],
        forecast_times_s: Sequence[float] | None = None,
        issued_at_s: float | None = None,
        label: str = "scheduled_update",
    ) -> dict[str, Any]:
        """Run or resume one chronological OD update and disposition it."""
        if not isinstance(problem, Mapping):
            raise OperationError("operation problem must be a mapping")
        if not isinstance(policy, Mapping):
            raise OperationError("an explicit quality policy is required")
        validate_policy(policy)
        selected_policy = dict(policy)
        issue_epoch = float(problem["fit_through_s"] if issued_at_s is None else issued_at_s)
        request = {
            "action": "issue",
            "append": bool(append),
            "label": str(label),
            "policy": selected_policy,
            "forecast_times_s": None if forecast_times_s is None else [float(t) for t in forecast_times_s],
            "issued_at_s": issue_epoch,
            "problem": dict(problem),
        }
        fd = self._lock()
        try:
            self._reconcile_journal()
            found = self._stage_for_request(request)
            if found is None:
                _number, stage, request = self._begin(request)
            else:
                _number, stage, request = found
            payload = request["problem"]
            result = _committed_estimator(request, stage, self.estimation_root)
            if result is None:
                result = run_continuous_tracking_od(payload, self.estimation_root, append=append)
                _record_estimator_commit(result, stage, self.estimation_root)
            # An append may contain just the new epochs. Forecast against
            # the complete problem bound to this estimator commit, including
            # when resuming after the estimator has already published.
            forecast_problem = payload
            if append and request["forecast_times_s"] is not None:
                marker = _read(stage / "estimator.json")
                published = _read(self.estimation_root / "current.json")
                if canonical_digest(published) != marker["manifest_sha256"]:
                    raise OperationError("estimator pointer changed before forecast")
                forecast_problem = _read(self.estimation_root / published["revision"] / "problem.json")
                if canonical_digest(forecast_problem) != published["problem_sha256"]:
                    raise OperationError("forecast problem differs from estimator commit")
            ephemeris = _make_ephemeris(forecast_problem, result, request.get("forecast_times_s"))
            disposition = _quality_disposition(result, selected_policy, issued_at_s=issue_epoch, ephemeris=ephemeris)
            product = dict(result, operational_ephemeris=ephemeris, operational_issue_epoch_s=issue_epoch)
            _write(stage / "result.json", product)
            _write(stage / "disposition.json", disposition)
            previous_issued_operation, previous_result, previous_quality = _previous_issued(self.root)
            operation = stage.name.removesuffix(".building")
            parent = self._parent()
            engineer_review = _write_engineer_review(
                stage,
                product,
                disposition,
                operation=operation,
                index=_operation_number(operation),
                label=str(label),
                previous_issued_operation=previous_issued_operation,
                parent_operation=None if parent is None else parent.get("operation"),
                parent_operation_sha256=None if parent is None else canonical_digest(parent),
                previous_result=previous_result,
                previous_quality=previous_quality,
            )
            revision = _read(self.estimation_root / "current.json")
            manifest = {
                "schema": OPERATION_SCHEMA,
                "operation": operation,
                "index": _operation_number(operation),
                "label": str(label),
                "created_unix_s": time.time(),
                "request_sha256": canonical_digest(request),
                "request_file_sha256": _digest_file(stage / "request.json"),
                "disposition_sha256": canonical_digest(disposition),
                "disposition_file_sha256": _digest_file(stage / "disposition.json"),
                "result_sha256": canonical_digest(product),
                "result_file_sha256": _digest_file(stage / "result.json"),
                "engineer_review_sha256": engineer_review["sha256"],
                "engineer_review_file_sha256": _digest_file(stage / "engineer-review.json"),
                "engineer_review_path": "engineer-review.json",
                "revision": revision,
                "parent_operation": None if parent is None else parent.get("operation"),
                "parent_operation_sha256": None if parent is None else canonical_digest(parent),
                "previous_issued_operation": previous_issued_operation,
                "source_identity": source_identity(),
            }
            _write(stage / "manifest.json", manifest)
            final = self.operations_root / operation
            stage.rename(final)
            _write(self.current_path, manifest)
            if disposition["can_issue"] and disposition["disposition"] == "accepted":
                _write(self.issued_path, {"operation": operation, "manifest_sha256": canonical_digest(manifest)})
            return {"operation": operation, "manifest": manifest, "disposition": disposition, "result": product}
        except Exception:
            # Keep the .building directory and all receipts for an explicit
            # resume or forensic inspection.  The lock itself is disposable.
            raise
        finally:
            self._unlock(fd)

    def revise(
        self,
        problem: Mapping[str, Any],
        *,
        parent_sha256: str,
        reason: str,
        policy: Mapping[str, Any],
        forecast_times_s: Sequence[float] | None = None,
        issued_at_s: float | None = None,
    ) -> dict[str, Any]:
        """Publish a late-data revision tied to one exact prior operation."""
        if not isinstance(reason, str) or not reason.strip():
            raise OperationError("revision reason is required")
        if not isinstance(policy, Mapping):
            raise OperationError("an explicit quality policy is required")
        validate_policy(policy)
        selected_policy = dict(policy)
        issue_epoch = float(problem["fit_through_s"] if issued_at_s is None else issued_at_s)
        request = {
            "action": "revise",
            "parent_sha256": str(parent_sha256),
            "reason": reason,
            "policy": selected_policy,
            "forecast_times_s": None if forecast_times_s is None else [float(t) for t in forecast_times_s],
            "issued_at_s": issue_epoch,
            "problem": dict(problem),
        }
        fd = self._lock()
        try:
            self._reconcile_journal()
            found = self._stage_for_request(request)
            if found is None:
                _number, stage, request = self._begin(request)
            else:
                _number, stage, request = found
            result = _committed_estimator(request, stage, self.estimation_root)
            if result is None:
                result = revise_continuous_tracking_od(
                    request["problem"],
                    self.estimation_root,
                    parent_sha256=parent_sha256,
                    reason=reason,
                )
                _record_estimator_commit(result, stage, self.estimation_root)
            ephemeris = _make_ephemeris(request["problem"], result, request.get("forecast_times_s"))
            disposition = _quality_disposition(result, selected_policy, issued_at_s=issue_epoch, ephemeris=ephemeris)
            product = dict(result, operational_ephemeris=ephemeris, operational_issue_epoch_s=issue_epoch)
            _write(stage / "result.json", product)
            _write(stage / "disposition.json", disposition)
            previous_issued_operation, previous_result, previous_quality = _previous_issued(self.root)
            operation = stage.name.removesuffix(".building")
            parent = self._parent()
            engineer_review = _write_engineer_review(
                stage,
                product,
                disposition,
                operation=operation,
                index=_operation_number(operation),
                label="late_revision",
                previous_issued_operation=previous_issued_operation,
                parent_operation=None if parent is None else parent.get("operation"),
                parent_operation_sha256=None if parent is None else canonical_digest(parent),
                previous_result=previous_result,
                previous_quality=previous_quality,
            )
            revision = _read(self.estimation_root / "current.json")
            manifest = {
                "schema": OPERATION_SCHEMA,
                "operation": operation,
                "index": _operation_number(operation),
                "label": "late_revision",
                "created_unix_s": time.time(),
                "request_sha256": canonical_digest(request),
                "request_file_sha256": _digest_file(stage / "request.json"),
                "disposition_sha256": canonical_digest(disposition),
                "disposition_file_sha256": _digest_file(stage / "disposition.json"),
                "result_sha256": canonical_digest(product),
                "result_file_sha256": _digest_file(stage / "result.json"),
                "engineer_review_sha256": engineer_review["sha256"],
                "engineer_review_file_sha256": _digest_file(stage / "engineer-review.json"),
                "engineer_review_path": "engineer-review.json",
                "revision": revision,
                "parent_operation": None if parent is None else parent.get("operation"),
                "parent_operation_sha256": None if parent is None else canonical_digest(parent),
                "previous_issued_operation": previous_issued_operation,
                "source_identity": source_identity(),
                "revision_reason": reason,
            }
            _write(stage / "manifest.json", manifest)
            final = self.operations_root / operation
            stage.rename(final)
            _write(self.current_path, manifest)
            if disposition["can_issue"] and disposition["disposition"] == "accepted":
                _write(self.issued_path, {"operation": operation, "manifest_sha256": canonical_digest(manifest)})
            return {"operation": operation, "manifest": manifest, "disposition": disposition, "result": product}
        finally:
            self._unlock(fd)

    def resume(self) -> dict[str, Any]:
        """Resume the single incomplete operation, preserving its request."""
        stages = sorted(self.operations_root.glob("operation-*.building"))
        if not stages:
            raise OperationError("no incomplete operation to resume")
        if len(stages) > 1:
            raise OperationError("multiple incomplete operations require explicit inspection")
        request = _read(stages[0] / "request.json")
        if request.get("action") == "revise":
            return self.revise(
                request["problem"],
                parent_sha256=request["parent_sha256"],
                reason=request["reason"],
                policy=request["policy"],
                forecast_times_s=request.get("forecast_times_s"),
                issued_at_s=request.get("issued_at_s"),
            )
        return self.issue(
            request["problem"],
            append=bool(request.get("append")),
            policy=request["policy"],
            forecast_times_s=request.get("forecast_times_s"),
            issued_at_s=request.get("issued_at_s"),
            label=request.get("label", "resume"),
        )

    def inspect(self) -> dict[str, Any]:
        return inspect_operation(self.root)

    def verify(self) -> dict[str, Any]:
        return verify_operation_ledger(self.root)

    def replay(self, replay_dir: str | Path) -> dict[str, Any]:
        """Replay the numerical current vintage without changing the issue ledger."""
        # The numerical replay is only meaningful when the operation ledger
        # that names the current vintage is intact.  Otherwise a replay could
        # report success while the issued/rejected product receipts are
        # already corrupted.
        operation = self.verify()["current"]
        if operation is None:
            raise OperationError("no completed operation to replay")
        # The estimator publishes before the operation journal. A crash or
        # concurrent update can leave two valid but different current vintages.
        revision = operation["revision"]
        expected = canonical_digest(revision)
        pointer = self.estimation_root / "current.json"
        if canonical_digest(_read(pointer)) != expected:
            raise OperationError("estimator revision differs from the completed operation")
        result = replay_continuous_tracking_od(self.estimation_root, replay_dir)
        if canonical_digest(_read(pointer)) != expected or result.get("result_sha256") != revision["result_sha256"]:
            raise OperationError("estimator revision changed during operation replay")
        return {"status": "verified", "operation": operation, "replay": result}


def verify_operation_ledger(root: str | Path) -> dict[str, Any]:
    root = Path(root).expanduser().resolve()
    operations = root / "operations"
    ledger = OperationLedger(root)
    manifests = ledger._completed_manifests()
    current_sources = source_identity()
    for manifest in manifests:
        if manifest.get("source_identity") != current_sources:
            raise OperationError("operation source/runtime drift")
    pending = []
    for stage in sorted(operations.glob("operation-*.building")):
        if not stage.is_dir():
            continue
        identity = stage / "build_identity.json"
        request = stage / "request.json"
        if not identity.is_file() or not request.is_file():
            raise OperationError("incomplete operation is missing its recovery identity")
        value = _read(identity)
        payload = _read(request)
        if (
            value.get("schema") != OPERATION_SCHEMA
            or value.get("request_sha256") != canonical_digest(payload)
            or value.get("source_identity") != current_sources
        ):
            raise OperationError("incomplete operation identity is corrupt")
        pending.append(stage.name.removesuffix(".building"))
    pointer = _read(root / "current-operation.json") if (root / "current-operation.json").exists() else None
    by_operation = {m["operation"]: m for m in manifests}
    if manifests:
        if pointer is None:
            raise OperationError("current operation pointer is missing")
        target = by_operation.get(pointer.get("operation"))
        if target is None or pointer != target:
            raise OperationError("current operation pointer digest mismatch")
        if not pending and pointer["operation"] != manifests[-1]["operation"]:
            raise OperationError("current operation pointer is stale")
    elif pointer is not None:
        raise OperationError("current operation pointer exists without operation history")
    if pending and pointer is not None and pointer.get("operation") not in by_operation:
        raise OperationError("current operation pointer references incomplete work")
    issued = None
    accepted = []
    for manifest in manifests:
        disposition = _read(operations / manifest["operation"] / "disposition.json")
        if disposition.get("disposition") == "accepted" and disposition.get("can_issue") is True:
            accepted.append(manifest)
    if (root / "issued.json").exists():
        issued = _read(root / "issued.json")
        target = by_operation.get(issued.get("operation"))
        if target is None or target not in accepted or issued.get("manifest_sha256") != canonical_digest(target):
            raise OperationError("issued operation pointer digest mismatch")
        if accepted and issued.get("operation") != accepted[-1].get("operation"):
            raise OperationError("issued pointer is behind the latest accepted operation")
    elif accepted:
        raise OperationError("issued operation pointer is missing after an accepted operation")
    return {
        "status": "verified",
        "operations": len(manifests),
        "pending": pending,
        "current": pointer,
        "issued": issued,
    }


def inspect_operation(root: str | Path) -> dict[str, Any]:
    root = Path(root).expanduser().resolve()
    result = verify_operation_ledger(root)
    if result["current"]:
        manifest = _read(root / "operations" / result["current"]["operation"] / "manifest.json")
        disposition = _read(root / "operations" / result["current"]["operation"] / "disposition.json")
        result["disposition"] = disposition
        result["manifest"] = manifest
    return result
