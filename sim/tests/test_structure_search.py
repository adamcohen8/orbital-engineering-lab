"""Contract tests for bounded targeted and finite structure search."""

from sim.estimation.augmented_dynamics import canonical_digest
from sim.orbint import structure_search
from sim.orbint.delivery import _seal


def request(mode="targeted"):
    return {
        "schema": structure_search.REQUEST,
        "domain": "cislunar",
        "mode": mode,
        "candidates": (
            [
                {"id": "free", "family": "free", "control": True},
                {"id": "halo", "branch": "L1_N", "refine_member": False},
                {"id": "halo-alias", "branch": "L1_N", "refine_member": False, "aliases": ["l1-copy"]},
            ]
            if mode == "targeted"
            else None
        ),
        "grid": (
            None
            if mode == "targeted"
            else {"branches": ["L1_N", "L2_S"], "z_offsets_km": [32.0], "refine_member": False}
        ),
        "control_ids": ["free"],
        "budget": {"max_candidates": 8, "max_fit_evaluations": 1, "reserve_confirmation": 1},
        "selection_times_s": [10.0, 20.0],
        "confirmation_times_s": [30.0, 40.0],
    }


def test_targeted_deduplicates_variants_and_retains_controls():
    raw = request()
    plan = structure_search.compile_structure_search(raw, canonical_digest(raw))
    data = plan["data"]
    assert data["status"] == "planned"
    assert data["counts"]["proposed"] == 3
    assert data["counts"]["unique"] == 2
    assert data["counts"]["aliases"] == 1
    assert data["controls"] == ["free"]
    assert data["scope"].startswith("Plan bookkeeping")
    assert structure_search.inspect_structure_search(plan, plan["sha256"])["counts"] == data["counts"]


def test_exhaustive_grid_is_finite_and_budgeted():
    raw = request("exhaustive")
    raw["budget"]["max_candidates"] = 1
    plan = structure_search.compile_structure_search(raw, canonical_digest(raw))
    data = plan["data"]
    assert data["mode"] == "exhaustive"
    assert data["counts"]["proposed"] == 3
    assert data["counts"]["executable"] == 1
    assert data["status"] == "budget_exhausted"
    assert data["issues"][0]["missing_nonfree"]
    assert data["deferred"]
    assert data["issues"][0]["status"] == "budget_exhausted"


def test_fixed_member_grid_uses_stable_owner_ids():
    raw = request("exhaustive")
    raw["grid"]["z_offsets_km"] = [0.0, 32.0]
    plan = structure_search.compile_structure_search(raw, canonical_digest(raw))
    data = plan["data"]
    assert data["status"] == "planned"
    assert not data["unsupported"]
    from sim.estimation.structure_fits import fixed_member_id

    assert [row["owner_id"] for row in data["candidates"]] == [
        "free",
        fixed_member_id("L1_N", 0.0),
        fixed_member_id("L1_N", 32.0),
        fixed_member_id("L2_S", 0.0),
        fixed_member_id("L2_S", 32.0),
    ]


def test_fixed_member_grid_requires_branch_refinement_off():
    raw = request("exhaustive")
    raw["grid"]["refine_member"] = True
    try:
        structure_search.compile_structure_search(raw, canonical_digest(raw))
    except ValueError as exc:
        assert "refine_member=false" in str(exc)
    else:
        raise AssertionError("fixed-member grid accepted branch refinement")


def test_issue_rank_and_confirmation_each_compare_once(monkeypatch):
    raw = request()
    # Avoid importing the physical halo fitter in this contract test.  The
    # integration tests exercise the real owner when its periodic family is
    # available.
    plan = structure_search.compile_structure_search(raw, canonical_digest(raw))
    calls = []

    def fake_fit(value, pin):
        assert pin == canonical_digest(value)
        calls.append("fit")
        return _seal(
            {
                "schema": "oel.orbint.structure_fit.v1",
                "status": "issued",
                "request": dict(value, future_s=[10.0, 20.0, 30.0, 40.0]),
                "models": [
                    {"id": "free", "status": "fitted"},
                    {"id": "L1_N", "status": "fitted"},
                ],
            }
        )

    def fake_compare(fit, observations, fit_pin, observation_pin):
        assert fit["sha256"] == fit_pin
        calls.append(("compare", observation_pin))
        return _seal(
            {
                "schema": "oel.orbint.structure_comparison.v1",
                "status": "complete",
                "outcome": "supported_within_model_set",
                "best_tested": "L1_N",
                "alternatives": [],
                "margin_nats": 4.0,
                "scores": [{"id": "L1_N", "log_score": 1.0}],
            }
        )

    monkeypatch.setattr(structure_search, "_fit_owner", fake_fit)
    monkeypatch.setattr(structure_search, "_compare_owner", fake_compare)
    structure_request = {
        "domain": "cislunar",
        "request": "synthetic",
        "future_s": [10.0, 20.0, 30.0, 40.0],
        "settings": {"branches": ["L1_N"], "refine_member": False},
    }
    issued = structure_search.issue_structure_search(
        plan, plan["sha256"], structure_request, canonical_digest(structure_request)
    )
    assert issued["data"]["counts"]["fit_calls"] == 1
    selection = {"rows": [{"id": "s-1", "time_s": 10.0}, {"id": "s-2", "time_s": 20.0}]}
    rank = structure_search.rank_structure_search(issued, issued["sha256"], selection, canonical_digest(selection))
    confirmation = {"rows": [{"id": "c-1", "time_s": 30.0}, {"id": "c-2", "time_s": 40.0}]}
    confirmed = structure_search.confirm_structure_search(
        issued,
        rank,
        issued["sha256"],
        rank["sha256"],
        confirmation,
        canonical_digest(confirmation),
    )
    assert confirmed["data"]["outcome"] == "confirmed_within_model_set"
    assert confirmed["data"]["confirmed_ids"] == ["L1_N"]
    assert [call[0] if isinstance(call, tuple) else call for call in calls] == ["fit", "compare", "compare"]


def test_confirmation_rejects_reused_selection_arc(monkeypatch):
    raw = request()
    plan = structure_search.compile_structure_search(raw, canonical_digest(raw))
    fake_fit = _seal(
        {
            "schema": "oel.orbint.structure_fit.v1",
            "status": "issued",
            "request": {"future_s": [10.0, 20.0, 30.0, 40.0]},
            "models": [{"id": "free", "status": "fitted"}, {"id": "L1_N", "status": "fitted"}],
        }
    )
    monkeypatch.setattr(structure_search, "_fit_owner", lambda value, pin: fake_fit)
    monkeypatch.setattr(
        structure_search,
        "_compare_owner",
        lambda *args: _seal(
            {
                "schema": "oel.orbint.structure_comparison.v1",
                "status": "complete",
                "outcome": "ambiguous",
                "best_tested": "free",
                "alternatives": [],
                "margin_nats": 0,
                "scores": [],
            }
        ),
    )
    structure_request = {
        "domain": "cislunar",
        "future_s": [10.0, 20.0, 30.0, 40.0],
        "settings": {"branches": ["L1_N"], "refine_member": False},
    }
    issued = structure_search.issue_structure_search(
        plan, plan["sha256"], structure_request, canonical_digest(structure_request)
    )
    selection = {"rows": [{"id": "s-1", "time_s": 10.0}, {"id": "s-2", "time_s": 20.0}]}
    rank = structure_search.rank_structure_search(issued, issued["sha256"], selection, canonical_digest(selection))
    try:
        structure_search.confirm_structure_search(
            issued, rank, issued["sha256"], rank["sha256"], selection, canonical_digest(selection)
        )
    except ValueError as exc:
        assert "independent" in str(exc)
    else:
        raise AssertionError("reused selection arc was accepted")

    renamed = {"rows": [{"id": "c-1", "time_s": 10.0}, {"id": "c-2", "time_s": 20.0}]}
    try:
        structure_search.confirm_structure_search(
            issued,
            rank,
            issued["sha256"],
            rank["sha256"],
            renamed,
            canonical_digest(renamed),
        )
    except ValueError as exc:
        assert "frozen confirmation epochs" in str(exc)
    else:
        raise AssertionError("renamed selection epochs were accepted as confirmation")


def test_window_fit_slices_prediction_covariance():
    covariance = [[float(i == j) for j in range(24)] for i in range(24)]
    packet = _seal(
        {
            "schema": "oel.orbint.structure_fit.v1",
            "request": {"future_s": [10.0, 20.0, 30.0, 40.0]},
            "models": [
                {
                    "id": "free",
                    "status": "fitted",
                    "predictions": [[float(i)] * 6 for i in range(4)],
                    "prediction_covariance": covariance,
                }
            ],
        }
    )
    sliced = structure_search._window_fit(packet, [30.0, 40.0], [10.0, 20.0, 30.0, 40.0], "a" * 64)
    model = sliced["data"]["models"][0]
    assert model["predictions"] == [[2.0] * 6, [3.0] * 6]
    assert len(model["prediction_covariance"]) == 12
    assert len(model["prediction_covariance"][0]) == 12


def test_feedback_candidate_uses_physical_model_id_and_matching_policy():
    policy = {
        "target_ric": [0.0, -1.0, 0.0, 0.0, 0.0, 0.0],
        "max_accel_km_s2": 1e-6,
        "navigation_bias": [0.0] * 6,
    }
    raw = {
        "schema": structure_search.REQUEST,
        "domain": "formation",
        "mode": "targeted",
        "candidates": [
            {"id": "free", "family": "free", "control": True},
            {"id": "controller", "family": "feedback", "policy": policy},
        ],
        "grid": None,
        "control_ids": ["free"],
        "budget": {"max_candidates": 4, "max_fit_evaluations": 1, "reserve_confirmation": 1},
        "selection_times_s": [10.0],
        "confirmation_times_s": [20.0],
    }
    plan = structure_search.compile_structure_search(raw, canonical_digest(raw))
    rows = plan["data"]["candidates"]
    assert [row["owner_id"] for row in rows] == ["free", "formation_feedback"]
    structure_request = {
        "domain": "formation",
        "future_s": [10.0, 20.0],
        "settings": {"mean_motion_rad_s": 0.001, "policy": policy},
    }
    derived, _ = structure_search._derived_structure_request(structure_request, plan["data"])
    assert derived["settings"]["policy"] == policy
    bad = dict(structure_request, settings={"mean_motion_rad_s": 0.001, "policy": dict(policy, max_accel_km_s2=2e-6)})
    try:
        structure_search._derived_structure_request(bad, plan["data"])
    except ValueError as exc:
        assert "policy" in str(exc)
    else:
        raise AssertionError("formation policy mismatch was accepted")
