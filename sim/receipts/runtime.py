"""One receipt transaction per top-level execution, outside solver and reporting loops."""

from __future__ import annotations

import copy
import json
import os
import re
import tempfile
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

import yaml

from sim.security.output_writes import current_output_writer, write_output_bytes

from . import core

_ACTIVE = ContextVar("oel_receipt_execution", default=None)
FILENAME = "resolved_study.yaml"
VERIFICATION = "receipt_verification.json"


def _publish(path, data):
    if current_output_writer() is not None:
        write_output_bytes(path, data)
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.is_symlink():
        raise ValueError("refusing symlink receipt output")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
    try:
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


class _ReceiptDumper(yaml.SafeDumper):
    """Reuse context-free PyYAML work during one single-document dump."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._analyses = {}
        self._string_tag = None

    def analyze_scalar(self, scalar):
        # Analysis uses the text and this emitter's fixed Unicode policy.
        # PyYAML still resolves tags and chooses a style at each occurrence.
        if type(scalar) is not str or len(scalar) > 256:
            return super().analyze_scalar(scalar)
        result = self._analyses.get(scalar)
        if result is None:
            result = super().analyze_scalar(scalar)
            if len(self._analyses) < 1024:
                self._analyses[scalar] = result
        return result

    def prepare_tag(self, tag):
        # The prefix table is fixed for this document. Every mapping key
        # needs the prepared tag length for PyYAML's simple-key decision.
        if type(tag) is not str or tag != self.DEFAULT_SCALAR_TAG:
            return super().prepare_tag(tag)
        if self._string_tag is None:
            self._string_tag = super().prepare_tag(tag)
        return self._string_tag

    def write_plain(self, text, split=True):
        # A single plain ASCII word cannot wrap. PyYAML's indicator writer
        # handles the same separator, column and indentation in one write.
        # Leave root/end markers, empty values and all breaks to write_plain.
        if (
            type(text) is str and text and text.isascii() and " " not in text and text.isprintable()
            and not self.root_context and not self.open_ended and not self.encoding
        ):
            self.write_indicator(text, need_whitespace=True)
        else:
            super().write_plain(text, split)


def serialized(document):
    from sim.config.scenario.primitives import _load_unique_yaml

    payload = yaml.dump(core.plain(document), Dumper=_ReceiptDumper, sort_keys=False, allow_unicode=True)
    result = payload.encode()
    if len(result) > 2_000_000:
        raise ValueError("receipt exceeds the scenario input limit, externalize large input arrays")
    if core.digest(_load_unique_yaml(payload)) != core.digest(document):
        raise ValueError("lossy YAML receipt serialization")
    return result


def _target(study):
    label = re.sub("[^a-zA-Z0-9_.-]+", "_", str(study.get("scenario_name", "study")))[:70]
    return "outputs/" + label + "_rerun"


def _base(source):
    return Path(source).expanduser().resolve().parent if source else Path.cwd()


def _capture(study, base, policy=None):
    from . import inputs

    data = copy.deepcopy(core.body(study))
    # Standalone OD settings use logical names, e.g. observations: receiver.
    # Bind actual files only at the data-source boundary.
    standalone = data.get("analysis", {}).get("study_type") == "orbit_determination"
    if standalone:
        resources, raw, reasons = inputs.capture({"data_sources": data.get("data_sources", {})}, base, policy=policy)
        portable = dict(data, data_sources=resources["data_sources"])
    else:
        if isinstance(data.get("metadata"), dict):
            data["metadata"].pop("source_config_path", None)
        portable, raw, reasons = inputs.capture(data, base, policy=policy)
    # Portable paths change when a study is moved. Bind every role to
    # content, independently of the locator and of output-only overrides.
    manifest = {}
    for row in raw["entries"].values():
        for role in row["roles"]:
            key = str(role)
            entry = {k: row[k] for k in ("bytes", "sha256", "format", "kind")}
            if key in manifest and manifest[key] != entry:
                raise ValueError(f"ambiguous input role {key}")
            manifest[key] = entry
    return portable, manifest, reasons


def receipt_policy(policy):
    """A moved receipt resolves inputs next to itself even within a checkout.

    Preserve every authorized root. The ordinary output policy stays separate.
    """
    from dataclasses import replace

    return replace(policy, workspace_root=policy.config_dir) if policy is not None else None


def preflight(study, base, policy=None):
    """Only for already sealed documents. No solver imports."""
    from . import environment

    core.inspect(study)
    _, manifest, _ = _capture(study, base, receipt_policy(policy))
    return core.check(study, manifest, environment.capture())


def _portable_reference(ref):
    # Explicitly exclude paths. Only callers comparing two trusted, local
    # stores through evidence.compare may open either SQLite file.
    fields = (
        "schema",
        "version",
        "status",
        "review_sha256",
        "semantic_sha256",
        "checkpoints",
        "checkpoint_policy",
        "reason",
        "campaign",
    )
    return {key: ref[key] for key in fields if key in ref}


def _scrub(value, limitations):
    """Exclude credential material from both the study and override audit."""
    if isinstance(value, dict):
        clean = {}
        for k, item in value.items():
            name = re.sub(r"[^a-z0-9]", "", str(k).lower())
            if name.endswith(
                ("password", "apikey", "accesstoken", "authtoken", "clientsecret", "privatekey", "bearertoken")
            ) or name in {"authorization", "credentials", "token", "secret"}:
                clean[k] = "[redacted]"
                limitations.append("Credential-bearing setting omitted")
            else:
                clean[k] = _scrub(item, limitations)
        return clean
    if isinstance(value, list):
        return [_scrub(item, limitations) for item in value]
    if isinstance(value, str) and re.match(r"^[a-zA-Z]+://[^/]*(?:@|.*[?])", value):
        limitations.append("Authenticated or signed URL omitted")
        return "[redacted]"
    return value


class Transaction:
    def __init__(self, study, source, *, policy=None, cfg=None):
        from . import environment

        self.original = copy.deepcopy(study)
        self.base = _base(source)
        self.policy = policy
        self.environment = environment.capture()
        self.limitations = []
        self.effective = {}
        self.study = core.body(self.original)
        self.source = source
        self.batch = False
        self.expected = core.inspect(study)
        if cfg is not None:
            from . import scenario

            self.study, self.effective, limitations = scenario.resolve(self.study, cfg, self.base)
            self.limitations.extend(limitations)
            self.effective = dict(self.effective, normalized_sha256=core.digest(scenario.effective_identity(cfg)))
            self.batch = cfg.analysis.enabled and cfg.analysis.study_type in {"monte_carlo", "sensitivity"}
            if self.batch:
                from . import campaign

                self.effective["campaign"] = campaign.prepare(self.study)["metadata"]["campaign_preparation"]
            self.review_enabled = cfg.outputs.review.enabled
        else:
            self.review_enabled = self.study.get("outputs", {}).get("review", {}).get("enabled", True)
        self.study = core.plain(self.study)
        self.portable, self.manifest, limitations = _capture(self.study, self.base, self.policy)
        self.limitations.extend(limitations)
        self.limitations = [
            reason
            for reason in self.limitations
            if not (
                reason.endswith(" is an absolute input path")
                and "study." + reason.split(" is an absolute")[0] in self.manifest
            )
        ]
        # Defaults are already explicit in the executable sections.
        if "defaults" in self.effective:
            self.effective["defaults"] = [item["path"] for item in self.effective["defaults"]]
        self.check = core.check(self.original, self.manifest, self.environment)
        if (
            self.source
            and Path(self.source).resolve()
            == (Path(self.study.get("outputs", {}).get("output_dir", "outputs")) / FILENAME).resolve()
        ):
            raise ValueError("receipt output would replace its source")
        if self.check["status"] == "replay" and self.expected["effective"].get(
            "normalized_sha256"
        ) != self.effective.get("normalized_sha256"):
            raise ValueError("receipt effective configuration differs from the execution model")

    def document(self, reference, status="completed", destination=None):
        from . import inputs

        body = copy.deepcopy(self.portable)
        if destination is not None:
            if "data_sources" in body:
                moved = inputs.relocate(
                    {"data_sources": body["data_sources"]},
                    self.base,
                    Path(destination),
                    study={"data_sources": self.study["data_sources"]},
                    policy=self.policy,
                )
                body["data_sources"] = moved["data_sources"]
            else:
                body = inputs.relocate(body, self.base, Path(destination), study=self.study, policy=self.policy)
        if status == "completed":
            body.setdefault("outputs", {})["output_dir"] = _target(body)
        parent = self.check.get("parent")
        if self.check["status"] == "replay":
            # Carry the original comparison target, not the last observed values.
            reference = _portable_reference(self.expected["reference"])
            parent = self.expected["parent"]
        body = _scrub(body, self.limitations)
        effective = _scrub(self.effective, self.limitations)
        return core.issue(
            body,
            manifest=self.manifest,
            reference=reference,
            environment=self.environment,
            status=status,
            reasons=self.limitations,
            effective=effective,
            parent=parent,
        )

    def failed(self, output_dir, exc):
        """Record interruption without fabricating a completed reference."""
        try:
            out = Path(output_dir)
            if current_output_writer() is None and out.is_dir() and not (out / FILENAME).exists():
                status = "partial" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
                _publish(
                    out / VERIFICATION,
                    json.dumps(
                        dict(
                            status=status,
                            error=type(exc).__name__,
                            study_sha256=core.identity(self.study, self.manifest),
                        )
                    ).encode(),
                )
        except Exception:
            # A secondary writer failure must never suppress the original error.
            return

    def finish(self, output_dir, payload):
        out = Path(output_dir)
        physical = out
        writer = current_output_writer()
        if writer is not None:
            # Nested producers may already be writing under the staging
            # root. Read evidence there but publish through logical paths.
            target = out.absolute()
            if ".." in target.parts:
                raise ValueError("receipt output contains path traversal")
            if target.is_relative_to(writer.root):
                relative = target.relative_to(writer.root)
            else:
                relative = target.relative_to(writer.logical_root)
            physical = writer.root / relative
            out = writer.logical_root / relative
        if self.source is not None and Path(self.source).resolve() in {
            (out / FILENAME).resolve(), (physical / FILENAME).resolve()
        }:
            raise ValueError("receipt output would replace its source")
        _, again, _ = _capture(self.study, self.base, self.policy)
        if core.digest(again) != core.digest(self.manifest):
            raise ValueError("study dependencies changed during execution")
        reference = {"review_sha256": None}
        if self.review_enabled or self.batch:
            from . import evidence

            reference = _portable_reference(evidence.reference(physical))
        if self.batch:
            from . import campaign

            retained = campaign.retained_cases(
                physical, self.effective["campaign"], lambda path, raw: _publish(out / path, raw)
            )
            facts = campaign.evidence(physical)
            facts.update(retained)
            if retained["unverified_count"]:
                self.limitations.append("incomplete retained campaign evidence")
            reference["campaign"] = {k: v for k, v in facts.items() if k not in {"artifacts", "retry_resume", "sha256"}}
        profile = (payload.get("summary") or {}).get("runtime_profile") or {}
        executor = profile.get("executor") or {}
        planner = executor.get("planner") or {}
        observed = {
            k: v
            for k, v in {**executor, **planner}.items()
            if k in {"object_step_backend", "selected_backend", "requested_backend", "fallback_reason", "worker_count"}
            and isinstance(v, (str, int, bool))
        }
        if observed:
            self.effective["observed_executor"] = observed
        result = dict(self.check)
        if self.check["status"] == "replay":
            from . import evidence

            expected = _portable_reference(self.expected["reference"])
            result.update(evidence.compare(expected, reference))
            if self.batch and core.digest(expected.get("campaign")) != core.digest(reference["campaign"]):
                result.update(status="mismatch", reason="campaign cases or statistics changed")
            if self.limitations:
                result.update(status="unverified", reason="nonportable execution")
            result["expected_sha256"] = expected.get("review_sha256")
        result["review_status"] = reference.get("status", "disabled")
        if result["review_status"] == "unverified" and result["status"] != "mismatch":
            result.update(status="unverified", reason=reference.get("reason", "review store unavailable"))
        result["observed_sha256"] = reference.get("review_sha256")
        document = self.document(reference, destination=out.resolve())
        result["observed_semantic_sha256"] = reference.get("semantic_sha256")
        result["limitations"] = list(dict.fromkeys(self.limitations))
        if self.limitations and result["status"] == "new":
            result["status"] = "nonportable"
        raw = serialized(document)
        result["receipt_sha256"] = document["receipt"]["sha256"]
        _publish(out / VERIFICATION, json.dumps(result, indent=2, allow_nan=False).encode())
        _publish(out / FILENAME, raw)
        payload["receipt_verification"] = result
        payload["resolved_study"] = document
        if isinstance(payload.get("artifacts"), dict):
            payload["artifacts"].update(
                resolved_study_yaml=str(out / FILENAME), receipt_verification_json=str(out / VERIFICATION)
            )
        return payload


def begin(cfg):
    raw = getattr(cfg, "_receipt_study", None)
    if raw is None:
        raw = cfg.to_dict()
    return Transaction(raw, getattr(cfg, "source_path", None), cfg=cfg, policy=getattr(cfg, "_receipt_policy", None))


def recorded(method):
    """Execution-service wrapper. Nested service calls share the outer run."""

    @wraps(method)
    def run(self, cfg, *args, **kwargs):
        from sim.config import SimulationScenarioConfig

        if _ACTIVE.get() is cfg or not isinstance(cfg, SimulationScenarioConfig):
            return method(self, cfg, *args, **kwargs)
        self._validate_execution_boundary(cfg)
        tx = begin(cfg)
        token = _ACTIVE.set(cfg)
        try:
            result = method(self, cfg, *args, **kwargs)
            if isinstance(result, dict) and any(
                k in result for k in ("summary", "run", "artifacts", "output_index_md")
            ):
                tx.finish(cfg.outputs.output_dir, result)
            return result
        except BaseException as exc:
            tx.failed(cfg.outputs.output_dir, exc)
            raise
        finally:
            _ACTIVE.reset(token)

    return run
