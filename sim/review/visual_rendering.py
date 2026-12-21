"""Render only recompiled plans into new, independently verifiable static bundles."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.dom import minidom

from sim.review.od import _digest, _unique
from sim.review.visualization import verify_plan


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def _table(data):
    result = []
    for panel in data["spec"]["panels"]:
        for index, (mapping, series) in enumerate(zip(panel["layers"], data["panels"][panel["id"]], strict=True)):
            source = mapping["source"]
            binding = data["bindings"][source]
            table = data["spec"]["sources"][source]
            name = table.get("table", table.get("product"))
            result.append(
                dict(
                    panel=panel["id"],
                    layer=index,
                    source=source,
                    table=name,
                    sha256=binding["sha256"],
                    total=binding["tables"][name]["row_count"],
                    statuses=series.get(
                        "population_status", dict(Counter(s or "missing" for s in series.get("status", [])))
                    ),
                    assessment_counts=binding.get("counts"),
                    mapping=mapping,
                    values=series,
                )
            )
    return result


def _comparisons(records):
    """Report absolute endpoint differences in display units, even on log axes.

    Only pair raw measurements sharing the same packet, field of abscissas
    and original rows. Never join across sources or match by proximity.
    """
    comparable = []
    for entry in records:
        layer, values = entry["mapping"], entry["values"]
        if (
            "xyz" not in layer
            and layer["mark"] in ("point", "line")
            and "membership" not in values
            and "wrap" not in layer
            and all(values["units"])
            and values["units"][1] not in ("1", "count", "relative_support")
            and not any(k in layer for k in ("group", "color", "highlight"))
        ):
            comparable.append(entry)
    for left, right in combinations(comparable, 2):
        a, b = left["mapping"], right["mapping"]
        units = left["values"]["units"]
        if (
            left["source"] != right["source"]
            or a["x"] != b["x"]
            or a["y"] == b["y"]
            or units != right["values"]["units"]
        ):
            continue
        lookup = {i: (x, y) for i, x, y in right["values"]["rows"] if y is not None}
        pairs = [
            (x, i, y, lookup[i][1])
            for i, x, y in left["values"]["rows"]
            if y is not None and i in lookup and lookup[i][0] == x
        ]
        if len(pairs) < 2 or len({p[0] for p in pairs}) != len(pairs):
            continue
        endpoints = [
            dict(index=i, x=x, left=y, right=z, absolute_difference=abs(y - z))
            for x, i, y, z in (min(pairs), max(pairs))
        ]
        if all(math.isfinite(e["absolute_difference"]) for e in endpoints):
            first, last = (e["absolute_difference"] for e in endpoints)
            yield dict(
                absolute_difference_at_last_x="smaller" if last < first else "larger" if last > first else "equal",
                scope="Compared with first matched x only. Differences do not establish accuracy, truth or an intermediate trend.",
                source=left["source"],
                x=a["x"],
                left=a["y"],
                right=b["y"],
                units=units,
                paired_rows=len(pairs),
                endpoints=endpoints,
            )


def _portable_svg(path):
    """Keep outlined text at its intended scale in native macOS SVG viewers.

    Some viewers discard the scale on a referenced glyph definition. Compose
    it after each use's translation instead. Leave positioned markers alone.
    This runs only on our own Matplotlib output, before hashing.
    """
    with minidom.parse(str(path)) as doc:
        if (
            doc.documentElement.tagName != "svg"
            or doc.getElementsByTagName("image")
            or doc.getElementsByTagName("script")
        ):
            raise ValueError("Expected a fully vector SVG with no executable content")
        uses = {}
        for node in doc.getElementsByTagName("use"):
            uses.setdefault(node.getAttribute("xlink:href"), []).append(node)
        for glyph in doc.getElementsByTagName("path"):
            scale = glyph.getAttribute("transform")
            refs = uses.get("#" + glyph.getAttribute("id"))
            if glyph.parentNode.tagName != "defs" or not scale.startswith("scale(") or not refs:
                continue
            if any(node.hasAttribute("x") or node.hasAttribute("y") for node in refs):
                continue
            for node in refs:
                node.setAttribute("transform", (node.getAttribute("transform") + " " + scale).strip())
            glyph.removeAttribute("transform")
        path.write_bytes(doc.toxml(encoding="utf-8"))


def _save(root, saved):
    from sim.plotting.scientific_view import scientific_figure
    from sim.plotting.style import save_oel_figure
    from sim.review.plotting import ReviewPlotSpec, automated_plot_qa
    from sim.review.workspace import ReviewQueryResult

    data = saved["data"]
    records = _table(data)
    result = ReviewQueryResult([], [], sum(r["values"]["visible"] for r in records))
    qa = {}
    with scientific_figure(saved) as (fig, metadata, report):
        if report.automated_status != "passed":
            raise ValueError(
                f"Presentation checks failed. Revise the layout or annotations: {report.to_dict()['issues'][:4]}"
            )
        for fmt in data["spec"]["outputs"]:
            path = root / f"figure.{fmt}"
            save_oel_figure(fig, path, dpi=160, metadata=metadata)
            if fmt == "svg":
                _portable_svg(path)
            check = automated_plot_qa(
                path,
                result=result,
                spec=ReviewPlotSpec("", "", [], renderer_id="scientific_view"),
                presentation_qa=report,
            )
            if check["automated_status"] != "passed":
                raise ValueError(f"Artifact checks failed: {check['failed_checks']}")
            qa[fmt] = check
    _write(root / "table.json", records)
    _write(root / "plan.json", saved)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
    receipt = dict(
        schema="oel.visualization.render.v1",
        renderer="scientific_view",
        version=metadata.version,
        plan_sha256=saved["sha256"],
        files=files,
        quality=qa,
        visual_review_required=True,
        comparisons=list(_comparisons(records)),
        replay=dict(
            module="sim.review.visualization",
            action="render",
            plan="plan.json",
            sha256=saved["sha256"],
            sources={k: v["sha256"] for k, v in data["bindings"].items()},
        ),
    )
    _write(root / "receipt.json", receipt)
    return receipt


def render(saved, packets, *, expected_sha256, output):
    """Revalidate every binding, stage the complete view and publish only after QA."""
    checked = verify_plan(saved, packets, expected_sha256=expected_sha256)
    linked = "explore" in checked["data"]["spec"]
    movie = "playback" in checked["data"]["spec"]
    if (
        not linked
        and not movie
        and (
            "compiler" not in checked["data"]
            or any(p["type"] != "cartesian" for p in checked["data"]["spec"]["panels"])
            and "cameras" not in checked["data"]
        )
    ):
        raise ValueError("Replan this legacy view before rendering")
    destination = Path(output)
    if destination.exists() or destination.is_symlink():
        raise ValueError("Use a new output directory to preserve earlier evidence")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".view-") as folder:
        root = Path(folder) / "bundle"
        root.mkdir()
        if linked:
            from sim.review.linked_rendering import save_linked

            receipt = save_linked(root, checked)
        elif movie:
            from sim.review.playback_rendering import save_movie

            receipt = save_movie(root, checked, packets)
        else:
            receipt = _save(root, checked)
        verify_plan(checked, packets, expected_sha256=expected_sha256)
        if destination.exists() or destination.is_symlink():
            raise ValueError("Output changed during rendering")
        root.rename(destination)
    return dict(receipt_sha256=_digest(receipt), **receipt)


def verify_files(root, *, expected_receipt_sha256):
    """Verify byte integrity only, including retained drafts with superseded bindings."""
    root = Path(root)
    if root.is_symlink() or (root / "receipt.json").is_symlink():
        raise ValueError("Unexpected bundle link")
    receipt = json.loads((root / "receipt.json").read_text(encoding="utf8"), object_pairs_hook=_unique)
    if _digest(receipt) != expected_receipt_sha256:
        raise ValueError("Changed receipt")
    for name, digest in receipt["files"].items():
        if (
            name
            not in (
                "plan.json",
                "table.json",
                "figure.svg",
                "figure.png",
                "movie.mp4",
                "frames.json",
                "contact-sheet.png",
                "viewer.html",
                "embed.html",
                "selection.json",
                "view.json",
            )
            or (root / name).is_symlink()
        ):
            raise ValueError("Unexpected bundle member")
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed artifact {name}")
    if {p.name for p in root.iterdir()} != set(receipt["files"]) | {"receipt.json"}:
        raise ValueError("Incomplete bundle")
    return receipt


def verify_bundle(root, packets, *, expected_receipt_sha256):
    """Check files against a separately retained receipt and rebind the plan."""
    root = Path(root)
    receipt = verify_files(root, expected_receipt_sha256=expected_receipt_sha256)
    saved = json.loads((root / "plan.json").read_text(encoding="utf8"), object_pairs_hook=_unique)
    checked = verify_plan(saved, packets, expected_sha256=receipt["plan_sha256"])
    expected = {"plan.json", "table.json", *("figure." + fmt for fmt in checked["data"]["spec"]["outputs"])}
    if "playback" in checked["data"]["spec"]:
        expected = {"plan.json", "movie.mp4", "frames.json", "contact-sheet.png"}
    if "explore" in checked["data"]["spec"]:
        from sim.review.linked_rendering import members

        expected = members(checked["data"]["spec"]["outputs"])
    if set(receipt["files"]) != expected:
        raise ValueError("Incomplete bundle")
    return receipt
