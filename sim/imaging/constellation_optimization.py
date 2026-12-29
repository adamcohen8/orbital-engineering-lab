"""Native finite constellation search over completed EO/SAR observations."""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import sqlite3
import tempfile
import time
from collections import Counter
from contextlib import closing, contextmanager
from copy import deepcopy
from pathlib import Path

from sim.imaging.optimization_design import _coupled, expand_designs
from sim.imaging.optimization_evidence import atomic_json, checked_json, get_score, read_cells, read_window, receipt
from sim.imaging.optimization_members import _scientific_value, load_member, validate_member_compatibility
from sim.imaging.optimization_ranking import rank_candidates
from sim.imaging.optimization_score import score_fleet, status_for_area_ratio
from sim.platform_compat import canonicalize_platform_compatibility_root
from sim.pro_constellation_optimization.core import _read_json_file, _semantic_sha256
from sim.pro_features import FEATURE_CONSTELLATION_OPTIMIZATION, require_pro_feature

SCHEMA = "oel.imaging_constellation_optimization.v1"
MANIFEST_SCHEMA = "oel.imaging_constellation_manifest.v1"
MANIFEST = "imaging_constellation_manifest.json"
SUMMARY = "imaging_constellation_summary.json"
NORMALIZED = "normalized_problem.json"
PERFORMANCE = "execution.json"


def _path(value):
    path = canonicalize_platform_compatibility_root(Path(os.path.abspath(Path(value).expanduser())))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError(f"Path contains a symbolic link: {path}")
    return path


def _normalize(raw):
    allowed = {
        "schema_version",
        "analysis_id",
        "service",
        "members",
        "design_space",
        "cost_model",
        "search",
        "propagation",
        "refinement",
        "scenario_template",
        "imaging_request",
        "quality_request",
        "execution",
    }
    if raw.get("schema_version") != SCHEMA or set(raw) - allowed:
        raise ValueError(f"Invalid imaging optimization schema or unknown fields {sorted(set(raw) - allowed)}")
    if not isinstance(raw.get("analysis_id"), str) or not raw["analysis_id"].strip():
        raise ValueError("analysis_id must be a nonempty string")
    if not isinstance(raw.get("design_space"), dict):
        raise ValueError("design_space must be a mapping")
    service = raw.get("service")
    if not isinstance(service, dict) or set(service) - {"window_s", "required_fraction", "selector", "semantics"}:
        raise ValueError("Invalid imaging service definition")
    normalized = dict(service)
    for name in ("window_s", "required_fraction"):
        value = service.get(name)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError(f"service.{name} must be finite")
        normalized[name] = float(value)
    if normalized["window_s"] <= 0 or not 0 <= normalized["required_fraction"] <= 1:
        raise ValueError("Service needs a positive window and a fraction between zero and one")
    normalized.setdefault("selector", "same_cells")
    if normalized["selector"] not in ("same_cells", "every_window"):
        raise ValueError("Invalid service selector")
    if "semantics" in service and service["semantics"] not in ("recorded", "independent_opportunity"):
        raise ValueError("Invalid service semantics")
    members = raw.get("members", {})
    if not isinstance(members, dict) or any(
        not isinstance(k, str) or not k.strip() or not (isinstance(v, dict) or isinstance(v, str) and v.strip())
        for k, v in members.items()
    ):
        raise ValueError("members must map member IDs to product paths or native orbit descriptors")
    return {**raw, **({"members": dict(sorted(members.items()))} if "members" in raw else {}), "service": normalized}


def validate(problem_path):
    problem = _normalize(_read_json_file(_path(problem_path), "imaging constellation problem"))
    from sim.imaging.optimization_preflight import validate_controls

    controls = validate_controls(problem, _path(problem_path).parent)
    # Bind the template epoch before expanding orbit identities and OGP
    # elements. Otherwise the fallback J2000 epoch becomes an explicit override.
    template = controls["scenario"]
    if template is not None and template.get("initial_jd_utc") is not None:
        problem.setdefault("propagation", {}).setdefault("initial_jd_utc", template["initial_jd_utc"])
    expand_designs(problem)
    if problem.get("refinement") is not None:
        from sim.imaging.optimization_stages import validate_refinement

        validate_refinement(problem)
    return problem


@contextmanager
def _lock(path):
    # SQLite releases its operating-system write lock even if a worker dies.
    with closing(sqlite3.connect(path, timeout=120)) as db:
        db.execute("BEGIN IMMEDIATE")
        yield


def _model_key():
    owners = [
        "optimization_design",
        "optimization_members",
        "optimization_score",
        "optimization_ranking",
        "optimization_evidence",
        "optimization_refinement",
        "optimization_stages",
        "constellation_optimization",
    ]
    return _semantic_sha256(
        {n: hashlib.sha256(Path(__file__).with_name(n + ".py").read_bytes()).hexdigest() for n in owners}
    )


def _prepare(problem, specs, base, cache):
    wanted = {m for spec in specs for m in spec["member_ids"]}
    paths = {m["member_id"]: _path(base / m["product"]) for s in specs for m in s["members"] if m.get("product")}
    receipts = {}
    if wanted - set(paths):
        from sim.imaging.optimization_design import preparation_config
        from sim.imaging.optimization_propagation import prepare_members

        config = preparation_config(problem, specs)
        with _lock(cache / "prepare.lock.sqlite"):
            receipts = prepare_members(config, base_dir=base, cache_dir=cache / "native")
        for m, item in receipts.items():
            product = (
                (item.get("quality_product_dir") or item.get("imaging_product_dir")) if isinstance(item, dict) else item
            )
            if not product:
                raise ValueError(f"No prepared quality product for {m}")
            paths[m] = _path(product)
    if missing := wanted - set(paths):
        raise ValueError(f"Missing member products for {sorted(missing)}")
    records = {m: load_member(paths[m], member_id=m) for m in sorted(wanted)}
    # Every alternative must face exactly the same service requirement and area denominator.
    common = validate_member_compatibility(list(records.values()))
    if problem["service"].get("semantics", common["semantics"]) != common["semantics"]:
        raise ValueError("Member evidence disagrees with requested service semantics")
    if common["end_s"] - common["start_s"] < problem["service"]["window_s"]:
        raise ValueError("Study horizon is shorter than the rolling service window")
    cells = None
    for member in records.values():
        geometry = sorted((c["id"], c["latitude_deg"], c["longitude_deg"], c["weight"]) for c in member["cells"])
        if cells is not None and geometry != cells:
            raise ValueError("Candidate member evidence has incompatible cell denominators")
        cells = geometry
    return records, receipts, common


def _source_key(problem, design_id, member_id):
    return _semantic_sha256([design_id, member_id]) if _coupled(problem) else member_id


def _candidate_sources(problem, specs, base, cache):
    if not _coupled(problem):
        return _prepare(problem, specs, base, cache)
    # The same named spacecraft may have a different trajectory or pointing
    # history in each coupled design. Keep native object IDs on its witnesses.
    records, receipts = {}, {}
    for spec in specs:
        design_id = spec["design_id"]
        isolated = cache / "coupled" / _semantic_sha256(design_id)
        isolated.mkdir(parents=True, exist_ok=True)
        subset, native, _ = _prepare(problem, [spec], base, isolated)
        for m, record in subset.items():
            key = _source_key(problem, design_id, m)
            records[key] = record
            if m in native:
                receipts[key] = native[m]
    return records, receipts, validate_member_compatibility(list(records.values()))


def _specs(problem):
    space = expand_designs(problem)
    specs = sorted(space["candidates"], key=lambda s: (len(s["member_ids"]), s["design_id"]))
    counts = space["search"].get("generated_by_count") or space.get("generated_by_count")
    if counts is None and space["search"]["generated_candidate_count"] == len(specs):
        counts = dict(Counter(len(spec["member_ids"]) for spec in specs))
    if not counts:
        raise ValueError("Design expansion did not return a finite family inventory")
    return specs, counts


def _evaluate(problem, stage_dir, cache, specs, base, *, resume=False, limit=None):
    start = time.perf_counter()
    records, receipts, common = _candidate_sources(problem, specs, base, cache)
    prepared = time.perf_counter()
    for member in records.values():
        member["cells"].sort(key=lambda cell: str(cell["id"]))
        for cell in member["cells"]:
            for field in ("qualified", "unknown", "completion_events"):
                if field in cell:
                    cell[field].sort(
                        key=lambda event: (event.get("end_s", 0), event.get("start_s", 0), _semantic_sha256(event))
                    )
    fingerprints = {m: _semantic_sha256(r) for m, r in records.items()}
    physical = {
        m: (r.get("scientific_records_sha256", fingerprints[m]) if m in receipts else fingerprints[m])
        for m, r in records.items()
    }
    service = problem["service"]
    grid = common["grid"]
    threshold = service["required_fraction"]
    model = _model_key()
    identity = _semantic_sha256(
        {"problem": problem, "members": fingerprints, "engine": model, "designs": [s["design_id"] for s in specs]}
    )
    cp = stage_dir / "checkpoint.json"
    maps = stage_dir / "maps"
    maps.mkdir(exist_ok=True)
    rows = []
    details = {}
    if cp.exists():
        if not resume:
            raise ValueError("Existing checkpoint requires resume")
        checkpoint = _read_json_file(cp, "checkpoint")
        state = checkpoint.get("state")
        if (
            not isinstance(state, dict)
            or checkpoint.get("checksum") != _semantic_sha256(state)
            or state.get("identity") != identity
        ):
            raise ValueError("Checkpoint or its bound member evidence changed")
        rows, details = state["rows"], state["details"]
        if [r["id"] for r in rows] != [s["design_id"] for s in specs[: len(rows)]] or set(details) != {
            r["id"] for r in rows
        }:
            raise ValueError("Checkpoint candidate inventory mismatch")
        for row in rows:
            d = details[row["id"]]
            if receipt(maps / d["filename"]) != d["database"]:
                raise ValueError("Checkpoint map receipt mismatch")

    def save():
        state = {"identity": identity, "rows": rows, "details": details}
        atomic_json(cp, {"state": state, "checksum": _semantic_sha256(state)})

    save()
    cached = 0
    stop = len(specs) if limit is None else min(len(specs), len(rows) + limit)
    for spec in specs[len(rows) : stop]:
        ids = sorted(spec["member_ids"])
        design_id = spec["design_id"]
        sources = [_source_key(problem, design_id, m) for m in ids]
        # Cache geometry/time witnesses independently of the final service fraction and cost.
        key = _semantic_sha256(
            {
                "model": model,
                "members": [(m, fingerprints[m]) for m in sources],
                "window_s": service["window_s"],
                "selector": service["selector"],
            }
        )

        def calculate(sources=sources):
            return score_fleet(
                [records[m] for m in sources],
                window_s=service["window_s"],
                required_fraction=1.0,
                selector=service["selector"],
            )

        with _lock(cache / ("score-" + key + ".lock.sqlite")):
            record, db, hit = get_score(cache / "fleets", key, calculate)
        cached += int(hit)
        score = dict(record["score"])
        status = status_for_area_ratio(score["area_ratio"], threshold)
        score.update(required_fraction=threshold, status=status)
        same_lo = score["same_cells_lower_fraction"]
        same_hi = score["same_cells_upper_fraction"]
        score["same_cell_area_fractions"] = {
            "verified_pass": same_lo,
            "verified_fail": 1 - same_hi,
            "unresolved": same_hi - same_lo,
        }
        score.setdefault("grid", grid)
        filename = record["database"]["sha256"] + ".sqlite"
        if not (maps / filename).exists():
            shutil.copyfile(db, maps / filename)
        if receipt(maps / filename) != record["database"]:
            raise ValueError("Published map differs from score cache")
        details[design_id] = {"filename": filename, "database": record["database"], "score": score}
        if "worst_gap_s" not in score:
            raise ValueError("Fleet scorer omitted conservative revisit evidence")
        rows.append(
            {
                "id": design_id,
                "members": ids,
                "count": len(ids),
                "cost": spec["cost"],
                "status": status,
                "lower_fraction": score["lower_fraction"],
                "upper_fraction": score["upper_fraction"],
                # Preserve the exact integer area evidence on candidate rows;
                # ranking must not fall back to rounded display fractions.
                "area_ratio": list(score["area_ratio"]),
                "worst_gap_s": score["worst_gap_s"],
                "limiting_cell_id": score.get("worst_gap_cell_id"),
                "worst_gap_is_observed_side_bound": score.get("worst_gap_is_observed_side_bound"),
                "score_sha256": record["score_sha256"],
            }
        )
        save()
    stats = {
        "prepared_seconds": prepared - start,
        "fleet_scoring_seconds": time.perf_counter() - prepared,
        "fleet_cache_hits_this_invocation": cached,
        "members_loaded": len(records),
        "native_members": receipts,
    }
    return rows, details, common, physical, stats


def _science(rows, members):
    # Product-store IDs may change after native propagation. The scientific member
    # digest binds physical collections and values. Fixed sources also bind exact bytes.
    return _semantic_sha256(
        {
            "members": members,
            "candidates": [{k: v for k, v in r.items() if k not in ("rank", "score_sha256")} for r in rows],
        }
    )


def _deep_merge(left, right):
    result = deepcopy(dict(left or {}))
    for key, value in dict(right or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _stage_problem(problem, candidate, spec, stage_plan, base):
    """Bind one concrete stage plan to one native candidate evaluation."""
    stage_problem = deepcopy(problem)
    # A stage evaluation is an ordinary finite candidate score.  Keeping the
    # refinement declaration out of this child problem prevents recursion.
    stage_problem.pop("refinement", None)
    member_ids = list(spec["member_ids"])
    products = stage_plan.get("member_products")
    if isinstance(products, dict):
        # ``member_products`` can be keyed by candidate ID or directly by
        # member ID.  The stage planner resolves candidate-level mappings.
        candidate_id = str(candidate.get("id", candidate.get("design_id", "")))
        if candidate_id in products:
            products = products[candidate_id]
        if isinstance(products, dict):
            members = dict(stage_problem.get("members", {}))
            for member_id in member_ids:
                if member_id in products:
                    members[member_id] = products[member_id]
            stage_problem["members"] = members
    elif isinstance(products, (list, tuple)):
        if len(products) != len(member_ids):
            raise ValueError("A stage member_products array must match the candidate member count")
        members = dict(stage_problem.get("members", {}))
        for member_id, product in zip(member_ids, products):
            members[member_id] = product
        stage_problem["members"] = members
    overrides = stage_plan.get("propagation_overrides")
    if isinstance(overrides, dict):
        candidate_id = str(candidate.get("id", candidate.get("design_id", "")))
        if candidate_id in overrides:
            overrides = overrides[candidate_id]
        if isinstance(overrides, dict):
            stage_problem["propagation"] = _deep_merge(stage_problem.get("propagation", {}), overrides)
    trajectory = stage_plan.get("trajectory_overrides")
    if isinstance(trajectory, dict):
        forbidden = {"service", "objective", "coverage", "quality_gate", "refinement"}.intersection(trajectory)
        if forbidden:
            raise ValueError(f"Trajectory overrides cannot change anchored objective fields: {sorted(forbidden)}")
        stage_problem = _deep_merge(stage_problem, trajectory)
    return stage_problem


def _stage_spec(stage_problem, spec, stage_plan):
    """Bind stage products and propagation settings into the candidate packet.

    ``_prepare`` intentionally trusts the immutable member descriptors in a
    selected design.  Updating only the top-level problem would therefore
    leave a fine stage using its coarse product or coarse mean elements.
    """
    stage_spec = deepcopy(spec)
    member_ids = list(stage_spec["member_ids"])
    products = stage_plan.get("member_products")
    if isinstance(products, dict):
        # A candidate-level map is normally resolved by optimization_stages.
        # Preserve direct member maps when a member ID happens to equal the
        # candidate ID and its value is a path rather than a nested map.
        candidate_id = str(spec.get("design_id", ""))
        nested = products.get(candidate_id)
        if isinstance(nested, (dict, list, tuple)):
            products = nested
    if isinstance(products, dict):
        descriptors = []
        for member in stage_spec.get("members", ()):
            bound = deepcopy(member)
            member_id = str(bound["member_id"])
            if member_id in products:
                bound["product"] = products[member_id]
                bound.pop("position_eci_km", None)
                bound.pop("velocity_eci_km_s", None)
                bound.pop("ogp_mean_elements", None)
            descriptors.append(bound)
        stage_spec["members"] = descriptors
    elif isinstance(products, (list, tuple)):
        if len(products) != len(member_ids):
            raise ValueError("A stage member_products array must match the candidate member count")
        descriptors = []
        for member, product in zip(stage_spec.get("members", ()), products):
            bound = deepcopy(member)
            bound["product"] = product
            bound.pop("position_eci_km", None)
            bound.pop("velocity_eci_km_s", None)
            bound.pop("ogp_mean_elements", None)
            descriptors.append(bound)
        stage_spec["members"] = descriptors
    stage_inputs = deepcopy(stage_spec.get("propagation_inputs", {}))
    overrides = stage_plan.get("propagation_overrides")
    epoch_override = None
    if isinstance(overrides, dict):
        candidate_id = str(spec.get("design_id", ""))
        nested = overrides.get(candidate_id)
        if isinstance(nested, dict):
            overrides = nested
        stage_inputs["settings"] = _deep_merge(stage_inputs.get("settings", {}), overrides)
        epoch_override = overrides.get("initial_jd_utc", overrides.get("epoch_jd_utc"))
    trajectory = stage_plan.get("trajectory_overrides")
    if epoch_override is None and isinstance(trajectory, dict):
        propagation = trajectory.get("propagation")
        if isinstance(propagation, dict):
            epoch_override = propagation.get("initial_jd_utc", propagation.get("epoch_jd_utc"))
        if epoch_override is None:
            epoch_override = trajectory.get("initial_jd_utc", trajectory.get("epoch_jd_utc"))
    if epoch_override is not None:
        epoch = float(epoch_override)
        stage_inputs["epoch_jd_utc"] = epoch
        for member in (*stage_spec.get("members", ()), *stage_inputs.get("members", ())):
            if not isinstance(member, dict):
                continue
            mean_elements = member.get("ogp_mean_elements")
            # Only a design phase is defined at the start of each stage.
            # Catalog elements describe a fixed orbit at their own epoch.
            if isinstance(mean_elements, dict) and stage_spec.get("pattern") != "fixed_catalog":
                mean_elements["epoch_jd_utc"] = epoch
            elif "tle" in member:
                raise ValueError("An OGP epoch override requires regenerated mean elements or a TLE product")
    stage_spec["propagation_inputs"] = stage_inputs
    return stage_spec


def _verify_stage_domain(common, stage_plan):
    """Ensure the returned native product is the declared stage evidence."""
    if not isinstance(common, dict):
        raise ValueError("Native refinement did not return a shared evidence domain")
    grid = common.get("grid") if isinstance(common.get("grid"), dict) else {}
    actual_order = grid.get("order")
    expected_order = stage_plan.get("grid_order")
    if actual_order is not None and expected_order is not None and int(actual_order) != int(expected_order):
        raise ValueError("Refinement product grid order disagrees with its stage declaration")
    epoch = common.get("epoch")
    expected_epoch = stage_plan.get("epoch_jd_utc")
    if epoch is None or expected_epoch is None or abs(float(epoch) - float(expected_epoch)) > 1.0e-10:
        raise ValueError("Refinement product epoch disagrees with its stage declaration")
    horizon = float(common.get("end_s")) - float(common.get("start_s"))
    if abs(horizon - float(stage_plan["duration_s"])) > max(1.0e-7, abs(horizon) * 1.0e-10):
        raise ValueError("Refinement product horizon disagrees with its stage declaration")
    objective = stage_plan.get("objective") if isinstance(stage_plan.get("objective"), dict) else {}
    expected_semantics = objective.get("semantics")
    if expected_semantics is not None and str(common.get("semantics")) != str(expected_semantics):
        raise ValueError("Refinement product semantics disagree with the anchored objective")
    expected_gate = objective.get("quality_gate", objective.get("thresholds"))
    if expected_gate is not None and common.get("gate") != expected_gate:
        raise ValueError("Refinement product quality gate disagrees with the anchored objective")


def _publish_search(problem, base, work, destination, cache, *, resume, limit):
    specs, counts = _specs(problem)
    begin = time.perf_counter()
    rows, details, common, physical, stats = _evaluate(problem, work, cache, specs, base, resume=resume, limit=limit)
    if len(rows) != len(specs):
        return {
            "status": "in_progress",
            "analysis_id": problem["analysis_id"],
            "completed_evaluations": len(rows),
            "total_evaluations": len(specs),
            "checkpoint_dir": str(work),
        }

    ranking = rank_candidates(rows, counts)
    evaluated_by_count = Counter(row["count"] for row in rows)
    proof_scope = {
        "kind": "declared_design_family",
        "declared_by_count": {str(key): int(value) for key, value in sorted(counts.items())},
        "evaluated_by_count": {str(key): int(value) for key, value in sorted(evaluated_by_count.items())},
        "complete": evaluated_by_count == Counter({int(key): int(value) for key, value in counts.items()}),
    }
    result = {
        "schema_version": "oel.imaging_constellation_result.v1",
        "analysis_id": problem["analysis_id"],
        "status": "complete",
        "service": problem["service"],
        "domain": common,
        "member_scientific_sha256": physical,
        "generated_by_count": {str(k): v for k, v in counts.items()},
        "proof_scope": proof_scope,
        **ranking,
    }
    # Re-read source products and regenerate simulated members for scientific promotion.
    promoted = set(result["pareto_design_ids"])
    if result["recommended_design_id"] is not None:
        promoted.add(result["recommended_design_id"])
    promote_specs = [s for s in specs if s["design_id"] in promoted]
    if promote_specs:
        # A prior cold verification of these exact physical scores remains valid
        # when only prices, thresholds, or the candidate search order change.
        promoted_rows = [r for r in rows if r["id"] in promoted]
        keys = {_source_key(problem, r["id"], m) for r in promoted_rows for m in r["members"]}
        members = {key: physical[key] for key in sorted(keys)}
        verification_key = _semantic_sha256(
            {
                "model": _model_key(),
                "members": members,
                "score_digests": sorted(r["score_sha256"] for r in promoted_rows),
            }
        )
        verification = cache / ("verified-" + verification_key + ".json")
        expected = _science(promoted_rows, members)
        kind = "native_repropagation" if stats["native_members"] else "completed_product_replay"
        with _lock(cache / ("promotion-" + verification_key + ".lock.sqlite")):
            if verification.exists():
                verified = _read_json_file(verification, "cold verification")
                if verified != {"key": verification_key, "verified": True}:
                    raise ValueError("Cold verification receipt mismatch")
                stats["promotion_cache_hit"] = True
            else:
                with tempfile.TemporaryDirectory(dir=cache, prefix="promotion-") as scratch:
                    fresh = Path(scratch)
                    rerun, _, _, cold_physical, _ = _evaluate(problem, fresh, fresh, promote_specs, base)
                if _science(rerun, cold_physical) != expected:
                    raise ValueError("Cold promotion produced different physical evidence or fleet scores")
                atomic_json(verification, {"key": verification_key, "verified": True})
                stats["promotion_cache_hit"] = False
        result["promotion"] = {"design_ids": sorted(promoted), "scientific_sha256": expected, "source_kind": kind}
    result["result_semantic_sha256"] = _science(rows, physical)
    coarse_details = None
    if problem.get("refinement"):
        from sim.imaging.optimization_stages import run_refinement

        spec_by_id = {spec["design_id"]: spec for spec in specs}
        coarse_result = deepcopy(result)
        coarse_details = deepcopy(details)
        coarse_maps = work / "coarse-maps"
        coarse_maps.mkdir(parents=True, exist_ok=True)
        for item in coarse_details.values():
            source = work / "maps" / str(item["filename"])
            if source.is_file():
                shutil.copyfile(source, coarse_maps / source.name)

        def stage_evaluation(candidate, stage_plan, _context=None):
            candidate_id = str(candidate.get("id", candidate.get("design_id", "")))
            if candidate_id not in spec_by_id:
                raise ValueError(f"Unknown refinement candidate {candidate_id!r}")
            spec = spec_by_id[candidate_id]
            key = str(stage_plan["candidate_input_sha256"])
            stage_root = _path(cache / "refinement-runs" / key)
            stage_cache = _path(stage_root / "fleet-cache")
            resume_stage = False
            if stage_root.exists():
                # Content-addressing means an existing directory is either the
                # same immutable stage or tampered evidence.  Reusing it lets
                # the refinement cache survive an interrupted solve.
                resume_stage = (stage_root / "checkpoint.json").exists()
            else:
                stage_root.mkdir(parents=True)
            stage_cache.mkdir(parents=True, exist_ok=True)
            stage_problem = _stage_problem(problem, candidate, spec, stage_plan, base)
            stage_problem = _normalize(stage_problem)
            stage_spec = _stage_spec(stage_problem, spec, stage_plan)
            stage_rows, stage_details, stage_common, stage_physical, _ = _evaluate(
                stage_problem,
                stage_root,
                stage_cache,
                [stage_spec],
                base,
                resume=resume_stage,
                limit=None,
            )
            _verify_stage_domain(stage_common, stage_plan)
            row = dict(stage_rows[0])
            row["_stage_evidence"] = {
                "cache_key": key,
                "map_detail": stage_details[candidate_id],
                "domain": stage_common,
                "physical": stage_physical,
            }
            return row

        refinement = run_refinement(problem, result, base_dir=base, cache_dir=cache, evaluate_stage=stage_evaluation)
        result["coarse_result"] = coarse_result
        result["refinement"] = refinement

        # Promote an authoritative fine-stage map and ranking only after all
        # candidates share the same stage.  An unresolved mixed-stage result
        # leaves the coarse ranking visible and carries its reason in the
        # refinement packet.
        if refinement.get("comparable") and refinement.get("final_stage_id") != refinement.get("initial_stage_id"):
            final_scores = refinement.get("scores", {})
            if set(final_scores) == {row["id"] for row in rows} and all(
                str(score.get("stage_id")) == str(refinement.get("final_stage_id")) for score in final_scores.values()
            ):
                refined_rows = []
                for coarse_row in rows:
                    score = dict(final_scores[coarse_row["id"]])
                    refined_row = dict(coarse_row)
                    for field in (
                        "status", "lower_fraction", "upper_fraction", "area_ratio", "worst_gap_s", "cost", "count",
                        "limiting_cell_id", "worst_gap_is_observed_side_bound", "score_sha256",
                    ):
                        if field in score:
                            refined_row[field] = score[field]
                    refined_rows.append(refined_row)
                ranking = rank_candidates(refined_rows, counts)
                result.update(ranking)
                final_physical = None
                copied_candidates = set()
                for evidence in refinement.get("stage_evidence", []):
                    candidate_id = evidence.get("candidate_id")
                    detail = evidence.get("map_detail")
                    key = evidence.get("cache_key")
                    if not isinstance(detail, dict) or not key or candidate_id not in details:
                        raise ValueError("Refinement evidence is missing a candidate map binding")
                    if "filename" not in detail or "database" not in detail:
                        raise ValueError("Refinement evidence has an incomplete map binding")
                    if candidate_id in copied_candidates:
                        raise ValueError("Refinement evidence repeats a candidate map binding")
                    filename = str(detail["filename"])
                    if len(filename) != 71 or filename[-7:] != ".sqlite" or any(c not in "0123456789abcdef" for c in filename[:-7]):
                        raise ValueError("Refinement evidence has an invalid map reference")
                    source = _path(cache / "refinement-runs" / str(key) / "maps" / filename)
                    destination_map = work / "maps" / filename
                    if not source.is_file():
                        raise ValueError("Refinement map evidence is missing from its stage cache")
                    shutil.copyfile(source, destination_map)
                    if receipt(destination_map) != detail["database"]:
                        raise ValueError("Refinement map evidence failed its receipt")
                    details[candidate_id] = dict(detail)
                    copied_candidates.add(candidate_id)
                    if isinstance(evidence.get("physical"), dict):
                        if final_physical is None:
                            final_physical = {}
                        final_physical.update(evidence["physical"])
                    if isinstance(evidence.get("domain"), dict) and evidence["domain"]:
                        result["domain"] = dict(evidence["domain"])
                if copied_candidates != set(details):
                    raise ValueError("Refinement evidence does not cover every final candidate")
                if final_physical is not None:
                    physical = final_physical
                    result["member_scientific_sha256"] = physical
                result["result_semantic_sha256"] = _science(refined_rows, physical)
        result["coarse_map_index"] = "coarse_map_index.json"
        # Keep the coarse maps in the resumable work directory until every
        # refinement stage has completed.  If a stage fails, its checkpoint
        # still references the original coarse map files.  Once the final
        # maps are authoritative, remove only files that are not in that
        # inventory so publication and replay retain their exact map set.
        final_filenames = {str(item["filename"]) for item in details.values()}
        for source in (work / "maps").iterdir():
            if source.is_file() and source.name not in final_filenames:
                source.unlink()
    stats["total_seconds"] = time.perf_counter() - begin
    atomic_json(work / NORMALIZED, problem)
    atomic_json(work / SUMMARY, result)
    atomic_json(work / PERFORMANCE, stats)
    atomic_json(work / "map_index.json", details)
    if coarse_details is not None:
        atomic_json(work / "coarse_map_index.json", coarse_details)
    artifact_names = [NORMALIZED, SUMMARY, PERFORMANCE, "map_index.json"]
    if coarse_details is not None:
        artifact_names.append("coarse_map_index.json")
    artifacts = {n: receipt(work / n) for n in artifact_names}
    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "base_dir": str(base),
        "model_sha256": _model_key(),
        "artifacts": artifacts,
        "map_count": len({d["filename"] for d in details.values()}),
    }
    if coarse_details is not None:
        manifest["coarse_map_count"] = len({d["filename"] for d in coarse_details.values()})
    atomic_json(work / MANIFEST, manifest)
    if destination.exists():
        raise ValueError("Refusing to replace an existing optimization result")
    # Publish the packet as one directory. A crash before rename leaves the resumable checkpoint intact.
    work.rename(destination)
    (destination / "checkpoint.json").unlink(missing_ok=True)
    (destination / "input_identity.json").unlink(missing_ok=True)
    return result


def _execute(problem, base, output, *, cache, resume, limit):
    destination = _path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    cache = _path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    work = _path(destination.with_name("." + destination.name + ".imaging-work"))
    if destination == cache or destination in cache.parents or work == cache or work in cache.parents:
        raise ValueError("Cache and result directories must be distinct")
    # The output owns its publication lock even when two callers select different caches.
    lock_dir = _path(destination.parent / ".oel-imaging-locks")
    lock_dir.mkdir(exist_ok=True)
    with _lock(lock_dir / (_semantic_sha256(str(destination)) + ".sqlite")):
        if destination.exists() or (work.exists() != resume):
            raise ValueError(
                "Output already exists or the requested checkpoint state does not match. Use a fresh output for solve and a pending output for resume."
            )
        if not resume:
            work.mkdir()
            atomic_json(work / "input_identity.json", {"problem": _semantic_sha256(problem), "base_dir": str(base)})
        expected = _read_json_file(work / "input_identity.json", "input identity")
        if expected != {"problem": _semantic_sha256(problem), "base_dir": str(base)}:
            raise ValueError("Resume requires the original normalized problem and source directory")
        return _publish_search(problem, base, work, destination, cache, resume=resume, limit=limit)


def run(problem_path, output, *, resume=False, max_new_evaluations=None, cache_dir=None):
    """Run a finite search or resume a previously accepted problem."""
    require_pro_feature(FEATURE_CONSTELLATION_OPTIMIZATION)
    if max_new_evaluations is not None and (type(max_new_evaluations) is not int or max_new_evaluations < 1):
        raise ValueError("max_new_evaluations must be a positive integer")
    problem_path = _path(problem_path)
    dest = _path(output)
    return _execute(
        validate(problem_path),
        problem_path.parent,
        dest,
        cache=cache_dir or dest.parent / ".oel-imaging-cache",
        resume=resume,
        limit=max_new_evaluations,
    )


def _packet(output):
    root = _path(output)
    manifest = _read_json_file(root / MANIFEST, "imaging optimization manifest")
    artifact_names = set(manifest.get("artifacts", {}))
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA
        or not {NORMALIZED, SUMMARY, PERFORMANCE, "map_index.json"}.issubset(artifact_names)
        or artifact_names - {NORMALIZED, SUMMARY, PERFORMANCE, "map_index.json", "coarse_map_index.json"}
    ):
        raise ValueError("Invalid imaging optimization manifest")
    files = manifest["artifacts"]
    summary = checked_json(root / SUMMARY, files[SUMMARY])
    index = checked_json(root / "map_index.json", files["map_index.json"])
    if set(index) != {row["id"] for row in summary["candidates"]}:
        raise ValueError("Candidate inventory differs from evidence")
    coarse_index = None
    if "coarse_map_index.json" in files:
        coarse_index = checked_json(root / "coarse_map_index.json", files["coarse_map_index.json"])
        if set(coarse_index) != set(index):
            raise ValueError("Coarse candidate inventory differs from evidence")
    for item in index.values():
        name = item["filename"]
        if len(name) != 71 or name[-7:] != ".sqlite" or any(c not in "0123456789abcdef" for c in name[:-7]):
            raise ValueError("Invalid candidate map reference")
    if coarse_index is not None:
        for item in coarse_index.values():
            name = item["filename"]
            if len(name) != 71 or name[-7:] != ".sqlite" or any(c not in "0123456789abcdef" for c in name[:-7]):
                raise ValueError("Invalid coarse candidate map reference")
    if coarse_index is not None:
        summary = dict(summary)
        summary["coarse_map_index_data"] = coarse_index
    return root, manifest, summary, index


def query(output, candidate_id=None, *, cell_id=None, latitude_deg=None, longitude_deg=None):
    """Read the saved map or a cell and its observation witnesses from the same candidate."""
    require_pro_feature(FEATURE_CONSTELLATION_OPTIMIZATION)
    root, _, summary, index = _packet(output)
    selected = candidate_id or summary["recommended_design_id"] or summary["best_evaluated_design_id"]
    if selected not in index:
        raise ValueError(f"Unknown candidate {selected!r}")
    item = index[selected]
    cells = read_cells(
        root / "maps" / item["filename"],
        item["database"],
        summary["domain"]["grid"],
        cell_id=cell_id,
        latitude_deg=latitude_deg,
        longitude_deg=longitude_deg,
    )
    return {
        "status": "point_not_found" if cells is None else "completed",
        "candidate_id": selected,
        "score": item["score"],
        "cells" if cell_id is None and latitude_deg is None else "cell": cells,
    }


def query_window(output, start_s, candidate_id=None):
    """Return regional service bounds in the fully contained window starting at this elapsed epoch."""
    require_pro_feature(FEATURE_CONSTELLATION_OPTIMIZATION)
    root, _, summary, index = _packet(output)
    selected = candidate_id or summary["recommended_design_id"] or summary["best_evaluated_design_id"]
    if selected not in index:
        raise ValueError(f"Unknown candidate {selected!r}")
    item = index[selected]
    window = read_window(root / "maps" / item["filename"], item["database"], start_s)
    if window is not None:
        window["end_s"] = window["start_s"] + summary["service"]["window_s"]
        window["status"] = status_for_area_ratio(window["area_ratio"], summary["service"]["required_fraction"])
    return {
        "status": "completed" if window is not None else "outside_start_domain",
        "candidate_id": selected,
        "window": window,
    }


def replay(output):
    """Verify the published evidence, rebuild all candidates from source, and recheck the decision."""
    require_pro_feature(FEATURE_CONSTELLATION_OPTIMIZATION)
    root, manifest, summary, index = _packet(output)
    files = manifest["artifacts"]
    problem = _normalize(checked_json(root / NORMALIZED, files[NORMALIZED]))
    checked_json(root / PERFORMANCE, files[PERFORMANCE])
    inventory = {item["filename"] for item in index.values()}
    if {p.name for p in (root / "maps").iterdir()} != inventory or len(inventory) != manifest["map_count"]:
        raise ValueError("Fleet map inventory mismatch")
    coarse_index = summary.get("coarse_map_index_data")
    if coarse_index is not None:
        coarse_root = root / "coarse-maps"
        coarse_inventory = {item["filename"] for item in coarse_index.values()}
        if (
            not coarse_root.is_dir()
            or {p.name for p in coarse_root.iterdir()} != coarse_inventory
            or len(coarse_inventory) != manifest.get("coarse_map_count")
        ):
            raise ValueError("Coarse fleet map inventory mismatch")
    for item in index.values():
        if receipt(root / "maps" / item["filename"]) != item["database"]:
            raise ValueError("Fleet map failed its receipt")
    if coarse_index is not None:
        for item in coarse_index.values():
            if receipt(root / "coarse-maps" / item["filename"]) != item["database"]:
                raise ValueError("Coarse fleet map failed its receipt")
    if manifest["model_sha256"] != _model_key():
        raise ValueError("Optimizer implementation has changed since publication")
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".imaging-replay-") as scratch:
        temp = Path(scratch)
        regenerated = temp / "result"
        fresh = _execute(
            problem, _path(manifest["base_dir"]), regenerated, cache=temp / "cache", resume=False, limit=None
        )
        _, _, fresh_summary, fresh_index = _packet(regenerated)
        for design_id, stored in index.items():
            new = fresh_index.get(design_id)
            if new is None or _scientific_value(stored["score"]) != _scientific_value(new["score"]):
                raise ValueError("Cold replay produced different fleet service evidence")
            original_cells = read_cells(root / "maps" / stored["filename"], stored["database"], {})
            new_cells = read_cells(regenerated / "maps" / new["filename"], new["database"], {})
            if _semantic_sha256(_scientific_value(original_cells)) != _semantic_sha256(_scientific_value(new_cells)):
                raise ValueError("Cold replay produced different cell or witness evidence")
    if [{k: v for k, v in row.items() if k != "score_sha256"} for row in fresh["candidates"]] != [
        {k: v for k, v in row.items() if k != "score_sha256"} for row in summary["candidates"]
    ]:
        raise ValueError("Cold replay produced different ranked candidates")
    keys = (
        "schema_version",
        "analysis_id",
        "status",
        "service",
        "domain",
        "member_scientific_sha256",
        "generated_by_count",
        "best_service_by_count",
        "possible_pareto_design_ids",
        "smaller_candidates",
        "search_claim",
        "result_semantic_sha256",
        "recommended_design_id",
        "pareto_design_ids",
        "minimum_proven",
        "minimum_count",
        "tied_design_ids",
        "untested_by_count",
        "promotion",
        "coarse_result",
        "coarse_map_index",
        "refinement",
        "proof_scope",
    )
    # Optional refinement fields are absent from an ordinary search.  Compare
    # them through ``get`` so replay validates both the absent and populated
    # forms without turning a valid base result into a KeyError.
    if any(fresh.get(k) != summary.get(k) for k in keys):
        raise ValueError("Cold replay did not reproduce the scientific decision")
    if fresh_summary.get("coarse_map_index_data") != summary.get("coarse_map_index_data"):
        raise ValueError("Cold replay did not reproduce the coarse map evidence")
    return {
        "status": "verified",
        "result_semantic_sha256": summary["result_semantic_sha256"],
        "candidate_count": len(index),
        "minimum_proven": summary["minimum_proven"],
        "recommended_design_id": summary["recommended_design_id"],
    }
