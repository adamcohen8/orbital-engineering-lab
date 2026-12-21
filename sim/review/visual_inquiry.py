"""Local versioned visual inquiries. Keep drafts private until explicit review and verified export."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from sim.review.od import _digest, _label, _unique
from sim.review.visual_inspection import mark, obligations, preview, resources
from sim.review.visual_transforms import shape

CAPABILITIES = dict(
    schema="oel.visual.inquiry.v1",
    actions="begin preview inspect review propose challenge history replay export".split(),
    max_revisions=3,
    guide="Use inquiry DIRECTORY REQUEST.json with --head from the preceding step. See docs/agent-custom-plots.md.",
)


def _text(value):
    _label(value)
    if len(value) > 1200:
        raise ValueError("Use at most 1200 printable characters per explanation")
    return value


def _read(path):
    if path.is_symlink():
        raise ValueError("Unexpected link in local inquiry")
    return json.loads(path.read_text(encoding="utf8"), object_pairs_hook=_unique)


def _log(root, head):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Choose an existing inquiry")
    from sim.review.visual_rendering import verify_files

    entries = []
    prior = None
    for i, path in enumerate(sorted(root.iterdir())):
        if path.name != f"{i:03}" or path.is_symlink() or not path.is_dir():
            raise ValueError("Missing, extra or redirected inquiry step")
        entry = _read(path / "entry.json")
        if (
            not isinstance(entry, dict)
            or set(entry) != {"step", "schema", "previous", "request", "result"}
            or not isinstance(entry["result"], dict)
            or entry["previous"] != prior
            or entry["step"] != i
            or entry["schema"] != CAPABILITIES["schema"]
        ):
            raise ValueError("Changed inquiry history")
        prior = _digest(entry)
        if "preview" in entry["result"]:
            image = path / "preview.png"
            if (
                image.is_symlink()
                or hashlib.sha256(image.read_bytes()).hexdigest() != entry["result"]["preview"]["sha256"]
            ):
                raise ValueError("Changed inspection image")
        entries.append(entry)
    if not entries or head != prior:
        raise ValueError("Stale or missing head. Use the independently retained digest of the latest step")
    for entry in entries:
        if "preview" in entry["result"]:
            verify_files(
                root / f"{entry['step']:03}" / "bundle", expected_receipt_sha256=entry["result"]["receipt_sha256"]
            )
    return entries


def _draft(root, entries, packets):
    from sim.review.visual_rendering import verify_bundle

    entry = next((e for e in reversed(entries) if e["request"]["action"] == "preview"), None)
    if entry is None:
        raise ValueError("Create a draft before inspecting marks")
    if "receipt_sha256" not in entry["result"]:
        raise ValueError("This attempt was rejected. Revise it or withhold")
    bundle = root / f"{entry['step']:03}" / "bundle"
    verify_bundle(bundle, packets, expected_receipt_sha256=entry["result"]["receipt_sha256"])
    return entry, bundle, _read(bundle / "plan.json")


def _attempt(stage, request, packets, begin, attempt, previous):
    from sim.review.visual_rendering import render
    from sim.review.visualization import plan

    shape(request, "action spec reason")
    _text(request["reason"])
    result = dict(attempt=attempt, remaining=begin["revisions"] + 1 - attempt)
    phase = "plan"
    try:
        if "check_sha256" in begin and "check" in packets:
            raise ValueError("Reserve the check alias for the held-out packet")
        saved = plan(request["spec"], packets)
        data = saved["data"]
        pins = {k: v["sha256"] for k, v in data["bindings"].items()}
        if begin.get("check_sha256") in pins.values():
            raise ValueError("Keep the pinned check out of discovery")
        result.update(resources=resources(saved), sources=pins)
        if previous and previous["result"].get("problem") == "science":
            before = previous["result"]["binding"]
            if before == _binding(data["spec"]) and not previous["result"].get("unit_conflict"):
                raise ValueError("Correct the evidence binding, quantity, units, clock or selection before retrying")
        if result["resources"]["frames"] > begin.get("max_frames", 600):
            raise ValueError("Frame budget exceeded. Shorten the playback before preview")
        phase = "render"
        receipt = render(saved, packets, expected_sha256=saved["sha256"], output=stage / "bundle")
        phase = "inspect"
        image = preview(saved, stage, packets)
    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        if (stage / "bundle").exists():
            shutil.rmtree(stage / "bundle")
        return dict(
            result,
            state="rejected" if result["remaining"] else "withheld",
            diagnostic=dict(stage=phase, message=str(exc)[:1024]),
        )
    return dict(
        result,
        state="draft",
        receipt_sha256=receipt["receipt_sha256"],
        preview=image,
        required=obligations(receipt["files"]),
        artifacts={k: v for k, v in receipt["files"].items() if k in obligations(receipt["files"])},
        inspection_path=f"{stage.name}/preview.png",
    )


def _binding(spec):
    # Presentation changes alone cannot resolve an evidence defect.
    return _digest(
        {k: v for k, v in spec.items() if k not in ("layout", "style", "title", "outputs", "panels")}
        | dict(
            panels=[
                {k: v for k, v in panel.items() if k in ("sync", "frame", "plane", "aspect", "type")}
                | dict(
                    layers=[
                        {k: v for k, v in layer.items() if k not in ("style", "label")} for layer in panel["layers"]
                    ]
                )
                for panel in spec["panels"]
            ]
        )
    )


def _marks(saved, packets, refs):
    if not isinstance(refs, list) or not 1 <= len(refs) <= 16:
        raise ValueError("Choose one to sixteen visible mark references")
    return [mark(saved, packets, r) for r in refs]


def _review(req, entry, saved, packets):
    shape(req, "action decision observation", "problem inspections marks scope")
    _text(req["observation"])
    draft = entry["result"]
    if req["decision"] == "revise":
        if req.get("problem") not in ("science", "display"):
            raise ValueError("Classify the problem as science or display")
        if not draft["remaining"]:
            return dict(state="withheld", reason="Revision budget exhausted")
        # A contradictory unit label can be repaired while retaining the original measurement.
        # The next preview rechecks all labels and blocks acceptance if the conflict remains.
        return dict(
            state="revision",
            problem=req["problem"],
            binding=_binding(saved["data"]["spec"]),
            unit_conflict=any(i["code"] == "unit" for i in draft["preview"]["issues"]),
        )
    if req["decision"] != "accept" or "problem" in req:
        raise ValueError("Accept only a resolved review, request a revision or withhold")
    if any(i["severity"] == "block" for i in draft["preview"]["issues"]):
        raise ValueError("Blocked by visual findings. Revise or withhold")
    reduced = any(i["code"] == "subset" for i in draft["preview"]["issues"])
    if reduced and req.get("scope") != "subset":
        raise ValueError("A reduced display needs scope subset. Use full evidence for population claims")
    inspections = req.get("inspections", {})
    if not isinstance(inspections, dict) or set(inspections) != set(draft["required"]):
        raise ValueError("Record inspection for each required artifact")
    for name, checks in draft["required"].items():
        shape(inspections[name], " ".join(checks))
        for check in checks:
            _text(inspections[name][check])
    marks = _marks(saved, packets, req.get("marks"))
    return dict(
        state="reviewed",
        marks=marks,
        scope="subset" if reduced else "displayed evidence",
        disposition="exploratory",
        receipt_sha256=draft["receipt_sha256"],
        inspection="Reviewer attestation. File integrity and mark mapping checked by OEL.",
    )


def _history(entries):
    return [
        dict(
            step=e["step"],
            action=e["request"]["action"],
            state=e["result"]["state"],
            head=_digest(e),
            note=e["request"].get("reason", e["request"].get("observation")),
            diagnostic=e["result"].get("diagnostic"),
        )
        for e in entries
    ]


def _advance(stage, root, entries, request, packets):
    action = request["action"]
    if not entries:
        shape(request, "action question discriminate revisions", "check_sha256 max_frames")
        _text(request["question"])
        _text(request["discriminate"])
        if type(request["revisions"]) is not int or not 0 <= request["revisions"] <= 3:
            raise ValueError("Declare zero to three revisions")
        cap = request.get("max_frames", 600)
        if type(cap) is not int or not 1 <= cap <= 600:
            raise ValueError("Use a frame budget from 1 to 600")
        if "check_sha256" in request:
            pin = request["check_sha256"]
            if not isinstance(pin, str) or len(pin) != 64 or any(c not in "0123456789abcdef" for c in pin):
                raise ValueError("Provide a SHA-256 digest for the held-out packet")
        return dict(state="opened")
    last = entries[-1]
    state = last["result"]["state"]
    begin = entries[0]["request"]
    if state in ("withheld", "checked"):
        raise ValueError("This inquiry is closed")
    if action == "review" and request.get("decision") == "withhold":
        shape(request, "action decision observation")
        return dict(state="withheld", reason=_text(request["observation"]))
    if action == "preview" and state in ("opened", "revision", "rejected"):
        attempts = sum(e["request"]["action"] == "preview" for e in entries)
        prior = next((e for e in reversed(entries) if e["result"]["state"] == "revision"), None)
        return _attempt(stage, request, packets, begin, attempts + 1, prior)
    if action == "review" and state == "draft":
        entry, _, saved = _draft(root, entries, packets)
        return _review(request, entry, saved, packets)
    if action == "propose" and state == "reviewed":
        from sim.review.visual_challenge import propose

        shape(request, "action hypothesis alternative experiment limitations", "test")
        for field in ("hypothesis", "alternative", "experiment", "limitations"):
            _text(request[field])
        _draft(root, entries, packets)
        result = dict(state="proposed", disposition="exploratory", marks=last["result"]["marks"])
        if "test" in request:
            if "check_sha256" not in begin:
                raise ValueError("Pin a separate check packet at the start for a matched test")
            result.update(propose(request["test"], packets, result["marks"]))
        return result
    if action == "challenge" and state == "proposed" and "test" in last["request"]:
        from sim.review.visual_challenge import challenge

        shape(request, "action independence")
        _text(request["independence"])
        return dict(state="checked", **challenge(last, packets, begin["check_sha256"]))
    raise ValueError(f"Cannot {action} from {state}. Review each draft before revision. Withhold unresolved evidence")


def _replay(root, entries, packets):
    """Recompute the accepted evidence links and contrast with the original sources."""
    state = entries[-1]["result"]["state"]
    if state not in ("reviewed", "proposed", "checked"):
        raise ValueError("Replay requires a reviewed view")
    sources = dict(packets)
    check = sources.pop("check", None) if state == "checked" else None
    entry, _, saved = _draft(root, entries, sources)
    review = next(e for e in reversed(entries) if e["result"]["state"] == "reviewed")
    evidence = _review(review["request"], entry, saved, sources)
    if _digest(evidence) != _digest(review["result"]):
        raise ValueError("Reviewed references no longer reproduce")
    result = dict(
        state=state, receipt_sha256=evidence["receipt_sha256"], marks=evidence["marks"], disposition="exploratory"
    )
    if state in ("proposed", "checked"):
        from sim.review.visual_challenge import challenge, propose

        proposal = next(e for e in entries if e["result"]["state"] == "proposed")
        if "test" in proposal["request"]:
            actual = propose(proposal["request"]["test"], sources, evidence["marks"])
            if any(_digest(v) != _digest(proposal["result"][k]) for k, v in actual.items()):
                raise ValueError("Discovery contrasts changed")
            result["discovery"] = actual["discovery"]
        if state == "checked":
            tested = challenge(proposal, dict(check=check), entries[0]["request"]["check_sha256"])
            if _digest(dict(state="checked", **tested)) != _digest(entries[-1]["result"]):
                raise ValueError("Matched check changed")
            result["check"] = tested["check"]
    return result


def _export(bundle, output, digest):
    from sim.review.visual_rendering import verify_files

    if output is None:
        raise ValueError("Choose a fresh output directory")
    target = Path(output)
    if target.exists() or target.is_symlink() or bundle.parents[1].resolve() in target.resolve().parents:
        raise ValueError("Choose a fresh destination outside the inquiry")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        dest = Path(tmp) / "bundle"
        shutil.copytree(bundle, dest, symlinks=True)
        verify_files(dest, expected_receipt_sha256=digest)
        dest.rename(target)


def investigate(root, request, packets=None, *, expected_head=None, output=None):
    """Append one pinned step or inspect a draft. Callers retain the returned head outside the directory."""
    root = Path(root)
    packets = {} if packets is None else packets
    action = request.get("action") if isinstance(request, dict) else None
    if action not in CAPABILITIES["actions"]:
        raise ValueError(f"Use an inquiry action from {CAPABILITIES['actions']}")
    if action != "export" and output is not None:
        raise ValueError("Only export takes an output directory")
    if action == "begin":
        if root.exists() or root.is_symlink() or expected_head is not None:
            raise ValueError("Begin in a new directory without a head")
        root.parent.mkdir(parents=True, exist_ok=True)
        entries = []
    else:
        entries = _log(root, expected_head)
    if action == "replay":
        shape(request, "action")
        return dict(head=expected_head, **_replay(root, entries, packets))
    if action == "history":
        shape(request, "action")
        return dict(head=expected_head, history=_history(entries))
    if action in ("inspect", "export"):
        shape(request, "action", "marks" if action == "inspect" else "")
        if action == "export" and entries[-1]["result"]["state"] not in ("reviewed", "proposed", "checked"):
            raise ValueError("Withhold drafts until accepted")
        entry, bundle, saved = _draft(root, entries, packets)
        if action == "export":
            _export(bundle, output, entry["result"]["receipt_sha256"])
            return dict(head=expected_head, receipt_sha256=entry["result"]["receipt_sha256"], disposition="exploratory")
        marks = _marks(saved, packets, request["marks"]) if "marks" in request else []
        return dict(head=expected_head, draft=entry["result"], marks=marks, state=entries[-1]["result"]["state"])
    step = len(entries)
    if len(json.dumps(request, allow_nan=False)) > 16 * 1024**2:
        raise ValueError("Narrow inquiry input to 16 MiB")
    with TemporaryDirectory(dir=root.parent, prefix=".inquiry-") as tmp:
        stage = Path(tmp) / "inquiry" / f"{step:03}"
        stage.mkdir(parents=True)
        result = _advance(stage, root, entries, request, packets)
        entry = dict(schema=CAPABILITIES["schema"], previous=expected_head, step=step, request=request, result=result)
        head = _digest(entry)
        (stage / "entry.json").write_text(json.dumps(entry, indent=2, allow_nan=False), encoding="utf8")
        if entries:
            _log(root, expected_head)
            stage.rename(root / stage.name)
        else:
            stage.parent.rename(root)
    return dict(head=head, step=step, **{k: v for k, v in result.items() if k != "pair_hashes"})
