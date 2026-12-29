"""Public, deterministic verification helpers for the ideal Earth--Moon CR3BP.

The verification fixtures in this module are deliberately small and public-safe.
They are corrected OEL training seeds expressed in the usual nondimensional
rotating barycentric coordinates; they are not ephemeris products and do not
replace an imported JPL periodic-orbit record.  The helpers are useful to a
caller that has a separately frozen catalog record as well as to the public
regression tests.

All state values returned by the public helpers are physical ``km`` and
``km/s`` unless a field is explicitly named ``*_nd``.  The independent
variational check uses SciPy's DOP853 implementation and is intentionally
separate from OEL's fixed-step/adaptive CR3BP implementation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np
from scipy.integrate import solve_ivp

from sim.dynamics.orbit.cr3bp import (
    EARTH_MOON_CR3BP,
    CR3BPSystem,
    cr3bp_derivative_physical,
    cr3bp_dimensional_state,
    cr3bp_jacobian_physical,
    cr3bp_moon_state_km_s,
    cr3bp_nondimensional_state,
    propagate_cr3bp_reference_stm,
    propagate_cr3bp_state,
)
from sim.dynamics.orbit.cr3bp_research import (
    cr3bp_jacobi_diagnostics,
    cr3bp_libration_points,
    transform_cr3bp_state,
)


@dataclass(frozen=True)
class CR3BPSeedFixture:
    """A small, immutable orbit seed suitable for public regression tests.

    ``state_nd`` uses the CR3BP length and velocity scales.  ``period_s`` is
    an informative closure horizon for the OEL corrected fixture and is
    ``None`` for the intentionally uncorrected training seed.
    """

    name: str
    family: str
    state_nd: tuple[float, float, float, float, float, float]
    period_s: float | None
    description: str
    source: str = "OEL public synthetic control"

    def __post_init__(self) -> None:
        if not self.name or not self.family:
            raise ValueError("CR3BP seed name and family must be non-empty")
        values = np.asarray(self.state_nd, dtype=float)
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError("CR3BP seed state_nd must contain six finite values")
        if self.period_s is not None:
            period = float(self.period_s)
            if not np.isfinite(period) or period <= 0.0:
                raise ValueError("CR3BP seed period_s must be positive and finite")

    def state_km_s(self, *, system: CR3BPSystem = EARTH_MOON_CR3BP) -> np.ndarray:
        """Return a fresh physical rotating barycentric state."""

        return cr3bp_dimensional_state(np.asarray(self.state_nd, dtype=float), system=system)

    def to_public_dict(self) -> dict[str, Any]:
        """Return JSON-safe metadata without exposing mutable arrays."""

        result = asdict(self)
        result["state_nd"] = list(self.state_nd)
        return result


@dataclass(frozen=True)
class CR3BPCatalogOrbit:
    """One frozen nondimensional catalog row bound to its own CR3BP scales."""

    source: str
    family: str
    branch: str
    libration_point: str
    row_index: int | None
    state_nd: tuple[float, float, float, float, float, float]
    jacobi: float
    period_nd: float
    stability: float | None
    system: CR3BPSystem
    length_unit_km: float
    time_unit_s: float

    def state_km_s(self) -> np.ndarray:
        """Convert this row with the bound catalog scale, never active defaults."""

        return cr3bp_dimensional_state(np.asarray(self.state_nd, dtype=float), system=self.system)

    @property
    def period_s(self) -> float:
        return float(self.period_nd * self.time_unit_s)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "family": self.family,
            "branch": self.branch,
            "libration_point": self.libration_point,
            "row_index": self.row_index,
            "state_nd": list(self.state_nd),
            "jacobi": self.jacobi,
            "period_nd": self.period_nd,
            "period_s": self.period_s,
            "stability": self.stability,
            "system": {"name": self.system.name, **canonical_earth_moon_constants(system=self.system)},
        }


_CATALOG_STATE_FIELDS = ("x", "y", "z", "vx", "vy", "vz")


def _catalog_number(
    mapping: Mapping[str, Any], names: tuple[str, ...], label: str, *, required: bool = True
) -> float | None:
    present = [name for name in names if name in mapping]
    if not present:
        if required:
            raise ValueError(f"CR3BP catalog record is missing {label}")
        return None
    values: list[float] = []
    for name in present:
        try:
            value = float(mapping[name])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"CR3BP catalog {label} must be numeric") from exc
        if not np.isfinite(value):
            raise ValueError(f"CR3BP catalog {label} must be finite")
        values.append(value)
    if len(values) > 1 and not np.isclose(values[0], values[1], rtol=1e-12, atol=1e-12):
        raise ValueError(f"CR3BP catalog record has mismatched {label} aliases")
    return values[0]


def _catalog_system(record: Mapping[str, Any], expected_system: CR3BPSystem | None) -> CR3BPSystem:
    metadata = record.get("system")
    if not isinstance(metadata, Mapping):
        raise ValueError("CR3BP catalog record requires a system mapping")
    distance = _catalog_number(metadata, ("lunit", "distance_km"), "length scale")
    time_unit = _catalog_number(metadata, ("tunit", "time_unit_s"), "time scale")
    mass_ratio = _catalog_number(metadata, ("mass_ratio", "mu"), "mass ratio")
    if distance <= 0.0 or time_unit <= 0.0 or not 0.0 < mass_ratio < 1.0:
        raise ValueError("CR3BP catalog scales must be positive and 0 < mass ratio < 1")
    mean_motion = _catalog_number(metadata, ("mean_motion_rad_s", "mean_motion"), "mean motion", required=False)
    expected_mean_motion = 1.0 / time_unit
    if mean_motion is not None and not np.isclose(mean_motion, expected_mean_motion, rtol=1e-12, atol=1e-15):
        raise ValueError("CR3BP catalog mean motion does not match its time scale")
    if expected_system is not None:
        if not isinstance(expected_system, CR3BPSystem):
            raise ValueError("expected_system must be a CR3BPSystem")
        if not (
            np.isclose(expected_system.distance_km, distance, rtol=1e-12, atol=1e-12)
            and np.isclose(expected_system.mu, mass_ratio, rtol=1e-12, atol=1e-15)
            and np.isclose(expected_system.mean_motion_rad_s, expected_mean_motion, rtol=1e-12, atol=1e-15)
        ):
            raise ValueError("expected_system constants do not match the catalog record")
        return expected_system
    name = str(metadata.get("name", "catalog_earth_moon"))
    return CR3BPSystem(name=name, distance_km=distance, mu=mass_ratio, mean_motion_rad_s=expected_mean_motion)


def load_cr3bp_catalog_orbit(
    record: Mapping[str, Any],
    *,
    row_index: int | None = None,
    expected_system: CR3BPSystem | None = None,
) -> CR3BPCatalogOrbit:
    """Load one explicit catalog row and bind it to catalog-derived scales.

    A multi-row API response must include ``row_index``; silently selecting a
    first/last row is rejected. A selected-row mapping may instead provide
    ``state_nd``, ``period_nd``, ``jacobi`` and optional ``stability`` directly.
    ``expected_system`` is an opt-in consistency check and is rejected when
    even one of its constants differs from the record's scales.
    """

    if not isinstance(record, Mapping):
        raise ValueError("CR3BP catalog record must be a mapping")
    system = _catalog_system(record, expected_system)
    rows = record.get("data")
    selected_index: int | None = row_index
    if rows is not None:
        if not isinstance(rows, (list, tuple)) or not rows:
            raise ValueError("CR3BP catalog data must be a nonempty row sequence")
        fields = record.get("fields")
        if not isinstance(fields, (list, tuple)) or len(set(fields)) != len(fields):
            raise ValueError("CR3BP catalog fields must be a unique sequence")
        # Catalog exports use both ``period`` and the explicit
        # ``period_nd`` spelling.  Validate the aliases as alternatives so a
        # dimensional conversion cannot fail before the selected row is
        # bound to its catalog time unit below.  A row-level ``state_nd`` is
        # likewise a valid normalized-state representation.
        has_state = "state_nd" in fields or all(field in fields for field in _CATALOG_STATE_FIELDS)
        missing: list[str] = []
        if not has_state:
            # Preserve the established component-level error for legacy
            # exports while accepting the explicit row-level state alias.
            missing.extend(field for field in _CATALOG_STATE_FIELDS if field not in fields)
        if "jacobi" not in fields:
            missing.append("jacobi")
        if not {"period", "period_nd"}.intersection(fields):
            missing.append("period")
        if missing:
            raise ValueError(f"CR3BP catalog fields are missing {', '.join(missing)}")
        if selected_index is None:
            if len(rows) != 1:
                raise ValueError("CR3BP catalog row selection is ambiguous; provide row_index")
            selected_index = 0
        if isinstance(selected_index, (bool, np.bool_)) or not isinstance(selected_index, (int, np.integer)):
            raise ValueError("row_index must be an integer")
        selected_index = int(selected_index)
        if not 0 <= selected_index < len(rows):
            raise ValueError("row_index is outside the catalog data")
        row = rows[selected_index]
        if not isinstance(row, (list, tuple)) or len(row) != len(fields):
            raise ValueError("CR3BP catalog row length does not match fields")
        selected = dict(zip(fields, row, strict=True))
    else:
        if row_index is not None:
            raise ValueError("row_index is only valid for a catalog data sequence")
        selected = record

    state_nd = selected.get("state_nd")
    if state_nd is None:
        try:
            state_nd = [selected[field] for field in _CATALOG_STATE_FIELDS]
        except KeyError as exc:
            raise ValueError("CR3BP catalog row requires state_nd or x/y/z/vx/vy/vz") from exc
    state = np.asarray(state_nd, dtype=float)
    if state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError("CR3BP catalog state_nd must contain six finite values")
    jacobi = _catalog_number(selected, ("jacobi",), "Jacobi constant")
    period_nd = _catalog_number(selected, ("period_nd", "period"), "period")
    stability = None if selected.get("stability") is None else _catalog_number(selected, ("stability",), "stability")
    if period_nd <= 0.0:
        raise ValueError("CR3BP catalog period must be positive")
    signature = record.get("signature")
    source = signature.get("source") if isinstance(signature, Mapping) else record.get("source", "unspecified")
    return CR3BPCatalogOrbit(
        source=str(source),
        family=str(record.get("family", "unspecified")),
        branch=str(record.get("branch", "unspecified")),
        libration_point=str(record.get("libration_point", "unspecified")),
        row_index=selected_index,
        state_nd=tuple(float(value) for value in state),
        jacobi=float(jacobi),
        period_nd=float(period_nd),
        stability=None if stability is None else float(stability),
        system=system,
        length_unit_km=float(system.distance_km),
        time_unit_s=float(1.0 / system.mean_motion_rad_s),
    )


# The two corrected controls are the same public-safe seeds used by the
# research CR3BP tests.  Keeping the normalized values here makes them
# reusable by OD agents without coupling those agents to a private validation
# asset or to a scenario YAML file.
PUBLIC_CR3BP_SEEDS: dict[str, CR3BPSeedFixture] = {
    "l1_northern_large": CR3BPSeedFixture(
        name="l1_northern_large",
        family="L1 northern halo",
        state_nd=(0.825758855860872, 0.0, 0.08, 0.0, 0.193697258505661, 0.0),
        period_s=1_041_708.6963690171,
        description="Corrected OEL large-amplitude L1 northern halo control.",
    ),
    "l2_nrho_southern": CR3BPSeedFixture(
        name="l2_nrho_southern",
        family="L2 southern NRHO",
        state_nd=(1.0213444229227893, 0.0, -0.181626, 0.0, -0.10177667502757823, 0.0),
        period_s=563_605.1803301986,
        description="Corrected OEL southern L2 near-rectilinear halo control.",
    ),
    "l1_northern": CR3BPSeedFixture(
        name="l1_northern",
        family="L1 northern training",
        state_nd=(0.823385182067467, 0.0, 0.022277556, 0.0, 0.134184, 0.0),
        period_s=None,
        description="Small uncorrected training seed; not a periodic-orbit claim.",
    ),
}


def _seed_key(name: str) -> str:
    key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "l1_large": "l1_northern_large",
        "large": "l1_northern_large",
        "nrho": "l2_nrho_southern",
        "l2_southern_nrho": "l2_nrho_southern",
        "northern": "l1_northern",
    }
    return aliases.get(key, key)


def public_cr3bp_seed(name: str = "l1_northern_large", *, system: CR3BPSystem = EARTH_MOON_CR3BP) -> np.ndarray:
    """Return a fresh physical state for a named public control fixture."""

    key = _seed_key(name)
    try:
        fixture = PUBLIC_CR3BP_SEEDS[key]
    except KeyError as exc:
        choices = ", ".join(sorted(PUBLIC_CR3BP_SEEDS))
        raise ValueError(f"Unknown public CR3BP seed {name!r}; choose one of {choices}") from exc
    return fixture.state_km_s(system=system)


def public_cr3bp_seed_metadata(name: str = "l1_northern_large") -> dict[str, Any]:
    """Return JSON-safe metadata for a named control fixture."""

    key = _seed_key(name)
    try:
        return PUBLIC_CR3BP_SEEDS[key].to_public_dict()
    except KeyError as exc:
        choices = ", ".join(sorted(PUBLIC_CR3BP_SEEDS))
        raise ValueError(f"Unknown public CR3BP seed {name!r}; choose one of {choices}") from exc


def canonical_earth_moon_constants(*, system: CR3BPSystem = EARTH_MOON_CR3BP) -> dict[str, float]:
    """Return the active model constants and derived nondimensional scales.

    This is a provenance aid, not a claim that the active constants are an
    ephemeris or a JPL catalog.  A separately frozen catalog record should be
    compared to this mapping before using it as a control.
    """

    return {
        "distance_km": float(system.distance_km),
        "mu": float(system.mu),
        "mean_motion_rad_s": float(system.mean_motion_rad_s),
        "time_unit_s": float(1.0 / system.mean_motion_rad_s),
        "velocity_unit_km_s": float(system.distance_km * system.mean_motion_rad_s),
    }


def compare_system_constants(
    record: Mapping[str, Any],
    *,
    system: CR3BPSystem = EARTH_MOON_CR3BP,
    rtol: float = 1e-12,
    atol: float = 1e-12,
) -> dict[str, Any]:
    """Compare a caller-owned catalog record to the active constants.

    The function accepts only numeric scalar fields and reports each field
    separately.  It does not fetch a remote record or silently coerce a
    missing value, so a caller can preserve its catalog provenance.
    """

    expected = canonical_earth_moon_constants(system=system)
    fields = ("distance_km", "mu", "mean_motion_rad_s")
    values: dict[str, dict[str, float | bool | None]] = {}
    all_match = True
    for field in fields:
        raw = record.get(field)
        try:
            observed = float(raw)
        except (TypeError, ValueError, OverflowError):
            observed = float("nan")
        match = bool(np.isfinite(observed) and np.isclose(observed, expected[field], rtol=rtol, atol=atol))
        values[field] = {"observed": observed, "expected": expected[field], "match": match}
        all_match = all_match and match
    return {"match": all_match, "fields": values}


def independent_variational_solution(
    state_km_s: np.ndarray,
    duration_s: float,
    *,
    t_s: float = 0.0,
    system: CR3BPSystem = EARTH_MOON_CR3BP,
    rtol: float = 3e-12,
    atol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate state and variational equations with an independent DOP853.

    The implementation intentionally does not call OEL's integrator or STM
    wrapper.  It is a reference check for ``propagate_cr3bp_reference_stm``;
    its output is not an operational accuracy guarantee.
    """

    state = np.asarray(state_km_s, dtype=float).reshape(6)
    if not np.isfinite(state).all():
        raise ValueError("state_km_s must contain six finite values")
    duration = float(duration_s)
    epoch = float(t_s)
    if not np.isfinite([duration, epoch, rtol, atol]).all() or rtol <= 0.0 or atol <= 0.0:
        raise ValueError("duration, epoch, and tolerances must be finite; tolerances must be positive")
    initial = np.concatenate((state, np.eye(6, dtype=float).reshape(36)))
    if duration == 0.0:
        return state.copy(), np.eye(6, dtype=float)

    def deriv(_time: float, augmented: np.ndarray) -> np.ndarray:
        current = augmented[:6]
        phi = augmented[6:].reshape(6, 6)
        jacobian = cr3bp_jacobian_physical(current, system=system)
        return np.concatenate((cr3bp_derivative_physical(current, system=system), (jacobian @ phi).reshape(36)))

    solution = solve_ivp(
        deriv,
        (epoch, epoch + duration),
        initial,
        method="DOP853",
        rtol=float(rtol),
        atol=float(atol),
        max_step=max(abs(duration) / 128.0, 1.0),
    )
    if not solution.success:
        raise RuntimeError(f"Independent CR3BP variational integration failed: {solution.message}")
    final = solution.y[:, -1]
    return final[:6].copy(), final[6:].reshape(6, 6).copy()


def _mirror_reversible_state(state: np.ndarray) -> np.ndarray:
    """CR3BP time-reversal symmetry: (x,-y,z,-vx,vy,-vz)."""

    value = np.asarray(state, dtype=float).reshape(6).copy()
    value[[1, 3, 5]] *= -1.0
    return value


def verify_cr3bp_dynamics(
    seed: str = "l1_northern_large",
    *,
    system: CR3BPSystem = EARTH_MOON_CR3BP,
    short_step_s: float = 60.0,
    variational_duration_s: float = 1800.0,
    closure: bool = True,
    stability_periods: float = 2.0,
) -> dict[str, Any]:
    """Run deterministic dynamics checks and return a JSON-safe report.

    The report separates measured values from pass/fail gates.  It covers
    physical/normalized units, equilibria, Jacobi conservation, reversibility,
    STM composition, an independent variational integration, one-period
    closure/Floquet indicators, a close-lunar short-step stress case, and
    multi-period finite-state behavior.  It deliberately does not assert
    ephemeris or tracking accuracy.
    """

    key = _seed_key(seed)
    fixture = PUBLIC_CR3BP_SEEDS.get(key)
    if fixture is None:
        raise ValueError(f"Unknown public CR3BP seed {seed!r}")
    x0 = fixture.state_km_s(system=system)
    constants = canonical_earth_moon_constants(system=system)
    normalized = cr3bp_nondimensional_state(x0, system=system)
    roundtrip_error = float(np.max(np.abs(normalized - np.asarray(fixture.state_nd))))

    # Short deterministic RK4 history: this is intentionally a separate
    # conservation check from the adaptive/independent integrations below.
    step = float(short_step_s)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("short_step_s must be positive and finite")
    history = [x0.copy()]
    current = x0.copy()
    for index in range(32):
        current = propagate_cr3bp_state(current, step, index * step, system=system, numeric_backend="python")
        history.append(current.copy())
    jacobi = cr3bp_jacobi_diagnostics(np.asarray(history), system=system)

    # Equilibria should be stationary in the rotating frame.  This catches
    # unit and sign errors before any orbit-level metric is considered.
    equilibria = cr3bp_libration_points(system=system)
    equilibrium_residual = max(
        float(np.linalg.norm(cr3bp_derivative_physical(np.r_[point, np.zeros(3)], system=system)))
        for point in equilibria.values()
    )

    # Reversibility and the y-reflection/time-reversal symmetry of CR3BP.
    forward = propagate_cr3bp_state(x0, step, 0.0, system=system, numeric_backend="python")
    restored = propagate_cr3bp_state(forward, -step, step, system=system, numeric_backend="python")
    reversal_error = float(np.max(np.abs(restored - x0)))
    backward = propagate_cr3bp_state(x0, -step, 0.0, system=system, numeric_backend="python")
    symmetry_error = float(
        np.max(
            np.abs(
                propagate_cr3bp_state(_mirror_reversible_state(x0), step, 0.0, system=system, numeric_backend="python")
                - _mirror_reversible_state(backward)
            )
        )
    )

    # Composition and independent variational comparison use the adaptive
    # Python path so they remain available on installations without Rust.
    duration = float(variational_duration_s)
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("variational_duration_s must be positive and finite")
    opts = dict(
        system=system,
        integrator="dopri5",
        adaptive_atol=1e-11,
        adaptive_rtol=1e-10,
        numeric_backend="python",
    )
    first_dt = 0.4 * duration
    second_dt = duration - first_dt
    x_first, phi_first = propagate_cr3bp_reference_stm(x0, np.eye(6), first_dt, 0.0, **opts)
    x_split, phi_second = propagate_cr3bp_reference_stm(x_first, np.eye(6), second_dt, first_dt, **opts)
    x_direct, phi_direct = propagate_cr3bp_reference_stm(x0, np.eye(6), duration, 0.0, **opts)
    composition_state_error = float(np.max(np.abs(x_split - x_direct)))
    composition_stm_error = float(np.max(np.abs(phi_second @ phi_first - phi_direct)))
    independent_state, independent_phi = independent_variational_solution(x0, duration, system=system)
    independent_state_error = float(np.max(np.abs(x_direct - independent_state)))
    independent_stm_error = float(np.max(np.abs(phi_direct - independent_phi)))

    closure_result: dict[str, Any] = {"checked": False, "period_s": fixture.period_s}
    floquet: dict[str, Any] = {"checked": False}
    if closure and fixture.period_s is not None:
        period = float(fixture.period_s)
        closure_state, period_phi = propagate_cr3bp_reference_stm(
            x0,
            np.eye(6),
            period,
            0.0,
            system=system,
            integrator="dopri5",
            adaptive_atol=1e-10,
            adaptive_rtol=1e-10,
            numeric_backend="python",
        )
        multipliers = np.linalg.eigvals(period_phi)
        closure_result = {
            "checked": True,
            "period_s": period,
            "position_error_km": float(np.linalg.norm(closure_state[:3] - x0[:3])),
            "velocity_error_km_s": float(np.linalg.norm(closure_state[3:] - x0[3:])),
        }
        floquet = {
            "checked": True,
            "determinant": float(np.linalg.det(period_phi)),
            "determinant_error": float(abs(np.linalg.det(period_phi) - 1.0)),
            "spectral_radius": float(np.max(np.abs(multipliers))),
            "multipliers_real": [float(value.real) for value in multipliers],
            "multipliers_imag": [float(value.imag) for value in multipliers],
        }

    # Close-lunar short-step stress: no impact model is inferred; this only
    # verifies that finite states remain finite near the point-mass singularity.
    moon = cr3bp_moon_state_km_s(system=system)
    near_moon = moon + np.array([0.0, 100.0, 0.0, 0.0, 0.0, 0.0])
    close_state = propagate_cr3bp_state(
        near_moon,
        0.01,
        0.0,
        system=system,
        numeric_backend="python",
    )
    close_distance_km = float(np.linalg.norm(close_state[:3] - moon[:3]))

    # Multiple periods are a stability/finite-value stress, not a claim of
    # long-horizon ephemeris accuracy.  A caller may set stability_periods=0
    # to avoid this optional long-run diagnostic.
    stability: dict[str, Any] = {"checked": False}
    if stability_periods > 0.0 and fixture.period_s is not None:
        run_duration = float(stability_periods) * float(fixture.period_s)
        stable_state, stable_phi = propagate_cr3bp_reference_stm(
            x0,
            np.eye(6),
            run_duration,
            0.0,
            system=system,
            integrator="dopri5",
            adaptive_atol=1e-9,
            adaptive_rtol=1e-9,
            numeric_backend="python",
        )
        stability = {
            "checked": True,
            "periods": float(stability_periods),
            "state_finite": bool(np.isfinite(stable_state).all()),
            "stm_finite": bool(np.isfinite(stable_phi).all()),
            "stm_2norm": float(np.linalg.norm(stable_phi, 2)),
        }

    # Frame transformations are affine and should round-trip without changing
    # the state.  This is deliberately a state check; covariance transport has
    # its own focused tests in test_cr3bp_estimation_frames.py.
    inertial = transform_cr3bp_state(x0, 12_345.0, target_axes="inertial", target_origin="p2", system=system)
    restored_frame = transform_cr3bp_state(
        inertial,
        12_345.0,
        source_axes="inertial",
        source_origin="p2",
        target_axes="rotating",
        target_origin="barycenter",
        system=system,
    )
    frame_roundtrip_error = float(np.max(np.abs(restored_frame - x0)))

    checks = {
        "unit_roundtrip": roundtrip_error <= 2e-15,
        "equilibria": equilibrium_residual <= 1e-11,
        "jacobi": jacobi["max_absolute_change"] <= 1e-9,
        "time_reversal": reversal_error <= 1e-7,
        "symmetry": symmetry_error <= 1e-7,
        "composition_state": composition_state_error <= 1e-5,
        "composition_stm": composition_stm_error <= 1e-6,
        "independent_state": independent_state_error <= 1e-4,
        "independent_stm": independent_stm_error <= 1e-5,
        "close_lunar_finite": bool(np.isfinite(close_state).all()),
        "frame_roundtrip": frame_roundtrip_error <= 1e-8,
    }
    if closure_result["checked"]:
        checks.update(
            {
                "closure_position": float(closure_result["position_error_km"]) <= 0.1,
                "closure_velocity": float(closure_result["velocity_error_km_s"]) <= 1e-6,
                "floquet_finite": bool(np.isfinite(floquet["determinant"])),
            }
        )
    if stability["checked"]:
        checks.update({"multi_period_finite": bool(stability["state_finite"] and stability["stm_finite"])})

    return {
        "seed": fixture.to_public_dict(),
        "system": constants,
        "measurements": {
            "normalized_roundtrip_max": roundtrip_error,
            "equilibrium_residual_max_km_s2": equilibrium_residual,
            "jacobi": jacobi,
            "time_reversal_max_abs": reversal_error,
            "symmetry_max_abs": symmetry_error,
            "composition_state_max_abs": composition_state_error,
            "composition_stm_max_abs": composition_stm_error,
            "independent_state_max_abs": independent_state_error,
            "independent_stm_max_abs": independent_stm_error,
            "close_lunar_distance_km": close_distance_km,
            "frame_roundtrip_max_abs": frame_roundtrip_error,
        },
        "closure": closure_result,
        "floquet": floquet,
        "stability": stability,
        "checks": checks,
        "all_checks_pass": bool(all(checks.values())),
        "limitations": [
            "The seeds are public synthetic OEL controls, not a JPL periodic-orbit catalog export.",
            "Jacobi conservation and closure test the ideal circular restricted model only.",
            "Finite multi-period propagation is a numerical stability diagnostic, not an ephemeris accuracy claim.",
            "No measurement fit, covariance consistency, or operational navigation qualification is implied.",
        ],
    }


__all__ = [
    "CR3BPCatalogOrbit",
    "CR3BPSeedFixture",
    "PUBLIC_CR3BP_SEEDS",
    "canonical_earth_moon_constants",
    "compare_system_constants",
    "independent_variational_solution",
    "load_cr3bp_catalog_orbit",
    "public_cr3bp_seed",
    "public_cr3bp_seed_metadata",
    "verify_cr3bp_dynamics",
]
