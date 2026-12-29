from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, Iterable, Mapping

if TYPE_CHECKING:
    from sim.review.workspace import ReviewWorkspace

SAVED_QUERY_MATURITY_LEVELS = frozenset({"supported", "prototype", "experimental"})
_STATE_FRAME_ORDER = {
    "passive_final_state": "samples.object_id",
    "object_final_state": "samples.object_id",
    "object_state_first_last": "samples.object_id, samples.sample_index",
}

_PLANETARY_FINAL_STATE_SQL = (
    "WITH bounds AS (SELECT object_id, MAX(sample_index) AS last_i FROM planetary_state "
    "GROUP BY object_id) SELECT p.object_id, p.sample_index, p.time_s, "
    "env.central_body, p.origin_center_id, p.inertial_axes, p.x_inertial_km, "
    "p.y_inertial_km, p.z_inertial_km, p.vx_inertial_km_s, p.vy_inertial_km_s, "
    "p.vz_inertial_km_s, p.mass_kg, "
    "sqrt(p.x_inertial_km * p.x_inertial_km + p.y_inertial_km * p.y_inertial_km "
    "+ p.z_inertial_km * p.z_inertial_km) AS radius_km, "
    "sqrt(p.vx_inertial_km_s * p.vx_inertial_km_s + p.vy_inertial_km_s * p.vy_inertial_km_s "
    "+ p.vz_inertial_km_s * p.vz_inertial_km_s) AS speed_km_s, "
    "p.altitude_km, p.density_kg_m3, p.relative_speed_m_s, "
    "p.within_atmosphere_domain, p.forces_json, f.state_frame "
    "FROM planetary_state p JOIN bounds b ON p.object_id = b.object_id "
    "AND p.sample_index = b.last_i JOIN planetary_environment env "
    "ON env.origin_center_id = p.origin_center_id LEFT JOIN object_state_frame f USING (object_id) "
    "ORDER BY p.object_id"
)

_PLANETARY_FIRST_LAST_SQL = (
    "WITH bounds AS (SELECT object_id, MIN(sample_index) AS first_i, "
    "MAX(sample_index) AS last_i FROM planetary_state GROUP BY object_id) "
    "SELECT p.object_id, p.sample_index, p.time_s, env.central_body, p.origin_center_id, "
    "p.inertial_axes, p.x_inertial_km, p.y_inertial_km, p.z_inertial_km, "
    "p.vx_inertial_km_s, p.vy_inertial_km_s, p.vz_inertial_km_s, p.mass_kg, "
    "p.altitude_km, p.density_kg_m3, p.relative_speed_m_s, p.within_atmosphere_domain, "
    "p.forces_json, f.state_frame FROM planetary_state p JOIN bounds b "
    "ON p.object_id = b.object_id AND p.sample_index IN (b.first_i, b.last_i) "
    "JOIN planetary_environment env ON env.origin_center_id = p.origin_center_id "
    "LEFT JOIN object_state_frame f USING (object_id) ORDER BY p.object_id, p.sample_index"
)

_PLANETARY_BURN_ACTIVITY_SQL = (
    "WITH thrust_summary AS (SELECT object_id, COUNT(*) AS samples, "
    "SUM(CASE WHEN accel_norm_km_s2 IS NOT NULL THEN burn_active END) AS active_samples, "
    "MAX(accel_norm_km_s2) AS max_accel_km_s2 "
    "FROM thrust GROUP BY object_id), "
    "dv AS (SELECT object_id, MAX(value) AS realized_delta_v_m_s FROM metrics "
    "WHERE metric_name = 'total_dv_m_s' GROUP BY object_id), "
    "object_ids AS (SELECT object_id FROM thrust_summary UNION SELECT object_id FROM dv) "
    "SELECT ids.object_id, t.samples, t.active_samples, t.max_accel_km_s2, "
    "dv.realized_delta_v_m_s, "
    "CASE WHEN t.object_id IS NULL THEN 'missing' ELSE 'recorded' END AS sample_history_status "
    "FROM object_ids ids LEFT JOIN thrust_summary t USING (object_id) "
    "LEFT JOIN dv USING (object_id) "
    "WHERE EXISTS (SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'planetary_state') "
    "ORDER BY ids.object_id"
)

_PLANETARY_THRUST_ENVIRONMENT = (
    "WITH environment AS (SELECT central_body, origin_center_id, inertial_axes FROM planetary_environment "
    "WHERE (SELECT COUNT(*) FROM planetary_environment) = 1 AND typeof(origin_center_id) = 'integer' "
    "AND trim(central_body) <> '' AND trim(inertial_axes) <> '') "
)
_LEGACY_PLANETARY_THRUST_SQL = _PLANETARY_THRUST_ENVIRONMENT + (
    "SELECT t.object_id, t.sample_index, t.time_s, e.central_body, s.origin_center_id, s.inertial_axes, "
    "t.accel_x_eci_km_s2 AS accel_x_inertial_km_s2, t.accel_y_eci_km_s2 AS accel_y_inertial_km_s2, "
    "t.accel_z_eci_km_s2 AS accel_z_inertial_km_s2, t.accel_norm_km_s2, "
    "CASE WHEN t.accel_norm_km_s2 IS NOT NULL THEN t.burn_active END AS burn_active "
    "FROM thrust t JOIN planetary_state s USING (object_id, sample_index, time_s) "
    "JOIN environment e USING (origin_center_id, inertial_axes) ORDER BY t.object_id, t.sample_index"
)

_ATMOSPHERIC_RESOURCE_FIELDS = (
    "atmospheric_heat_rate_w_m2",
    "atmospheric_heat_w",
    "atmospheric_heat_energy_j",
    "atmospheric_heat_load_j_m2",
)

_THERMAL_FACE_FIELDS = (
    "area_m2",
    "applied_flux_w_m2",
    "applied_heat_w",
    "applied_heat_energy_j",
    "atmospheric_heat_w",
    "atmospheric_heat_energy_j",
)


def _resource_atmospheric_query_sql(name: str, columns: set[str]) -> str:
    """Build an additive atmospheric-resource query for old review tables.

    OEL 1.x review stores may retain ``spacecraft_resources`` without the
    trajectory-heating columns.  Selecting NULL for an absent optional field
    lets the named query remain discoverable without pretending that a value
    was recorded.
    """

    if name == "spacecraft_atmospheric_heating_timeline":
        fields = ["object_id", "time_s"]
        fields.extend(
            field if field in columns else f"NULL AS {field}"
            for field in _ATMOSPHERIC_RESOURCE_FIELDS
        )
        return (
            "SELECT " + ", ".join(fields)
            + " FROM spacecraft_resources ORDER BY object_id, time_s"
        )
    aggregates = [
        "object_id",
        "COUNT(*) AS samples",
        "MIN(time_s) AS first_time_s",
        "MAX(time_s) AS last_time_s",
    ]
    for field, alias, fn in (
        ("atmospheric_heat_rate_w_m2", "maximum_atmospheric_heat_rate_w_m2", "MAX"),
        ("atmospheric_heat_w", "maximum_atmospheric_heat_w", "MAX"),
        ("atmospheric_heat_energy_j", "final_atmospheric_heat_energy_j", "MAX"),
        ("atmospheric_heat_load_j_m2", "final_atmospheric_heat_load_j_m2", "MAX"),
    ):
        aggregates.append(
            f"{fn}({field}) AS {alias}" if field in columns else f"NULL AS {alias}"
        )
    return (
        "SELECT " + ", ".join(aggregates)
        + " FROM spacecraft_resources GROUP BY object_id ORDER BY object_id"
    )


def _thermal_face_query_sql(name: str, columns: set[str]) -> str:
    """Keep named face queries readable against pre-coupling stores."""

    if name == "spacecraft_thermal_face_timeline":
        fields = ["object_id", "time_s", "face_id"]
        fields.extend(
            field if field in columns else f"NULL AS {field}"
            for field in _THERMAL_FACE_FIELDS
        )
        return (
            "SELECT " + ", ".join(fields)
            + " FROM spacecraft_thermal_faces ORDER BY object_id, face_id, time_s"
        )
    fields = [
        "object_id", "face_id", "COUNT(*) AS samples",
        "MIN(time_s) AS first_time_s", "MAX(time_s) AS last_time_s",
    ]
    for field, alias, fn in (
        ("area_m2", "minimum_area_m2", "MIN"),
        ("area_m2", "maximum_area_m2", "MAX"),
        ("applied_flux_w_m2", "maximum_applied_flux_w_m2", "MAX"),
        ("applied_heat_w", "maximum_applied_heat_w", "MAX"),
        ("applied_heat_energy_j", "maximum_applied_heat_energy_j", "MAX"),
        ("atmospheric_heat_w", "maximum_atmospheric_heat_w", "MAX"),
        ("atmospheric_heat_energy_j", "maximum_atmospheric_heat_energy_j", "MAX"),
    ):
        fields.append(
            f"{fn}({field}) AS {alias}" if field in columns else f"NULL AS {alias}"
        )
    return (
        "SELECT " + ", ".join(fields)
        + " FROM spacecraft_thermal_faces GROUP BY object_id, face_id ORDER BY object_id, face_id"
    )


@dataclass
class _QuerySchema:
    """Share schema reads within one binding operation, never across listings."""

    workspace: ReviewWorkspace

    @cached_property
    def tables(self) -> frozenset[str]:
        return frozenset(self.workspace.tables())

    @cached_property
    def columns(self) -> dict[str, list[dict[str, Any]]]:
        return self.workspace.table_columns()


@dataclass(frozen=True)
class SavedReviewQuery:
    name: str
    description: str
    sql: str
    source_tables: tuple[str, ...] = ()
    maturity: str = "supported"
    allow_empty: bool = False
    max_vm_steps: int = 250_000

    def __post_init__(self) -> None:
        if self.maturity not in SAVED_QUERY_MATURITY_LEVELS:
            allowed = ", ".join(sorted(SAVED_QUERY_MATURITY_LEVELS))
            raise ValueError(f"Unknown saved review query maturity {self.maturity!r}; expected one of: {allowed}")
        if not self.sql.lstrip().upper().startswith(("SELECT", "WITH")):
            raise ValueError(f"Saved review query {self.name!r} must be read-only SELECT/WITH SQL.")
        if int(self.max_vm_steps) <= 0:
            raise ValueError(f"Saved review query {self.name!r} must have a positive VM step budget.")
        if not self.source_tables:
            object.__setattr__(self, "source_tables", _infer_source_tables(self.sql))

    def for_workspace(self, workspace: ReviewWorkspace) -> SavedReviewQuery:
        """Include the recorded frame on named state queries when available."""
        return self._bind(_QuerySchema(workspace))

    def _bind(self, schema: _QuerySchema) -> SavedReviewQuery:
        if self.name in {
            "spacecraft_atmospheric_heating_extrema",
            "spacecraft_atmospheric_heating_timeline",
        } and "spacecraft_resources" in schema.tables:
            available = {
                str(item["name"])
                for item in schema.columns.get("spacecraft_resources", [])
            }
            return replace(
                self,
                sql=_resource_atmospheric_query_sql(self.name, available),
            )
        if self.name in {
            "spacecraft_thermal_face_extrema",
            "spacecraft_thermal_face_timeline",
        } and "spacecraft_thermal_faces" in schema.tables:
            available = {
                str(item["name"])
                for item in schema.columns.get("spacecraft_thermal_faces", [])
            }
            return replace(self, sql=_thermal_face_query_sql(self.name, available))
        if (
            self.name == "burn_command_summary"
            and "impulsive_maneuvers" not in self.source_tables
            and "impulsive_maneuvers" in schema.tables
        ):
            # Thrust accumulators exclude instantaneous velocity changes.
            # Keep the existing finite-burn column separate for command audits.
            impulses = SAVED_REVIEW_QUERIES["impulsive_maneuver_summary"]
            return replace(
                self,
                sql=(
                    "SELECT burns.*, burns.realized_delta_v_m_s + COALESCE(impulses.total_delta_v_m_s, 0.0) "
                    f"AS total_delta_v_m_s FROM ({self.sql}) burns "
                    f"LEFT JOIN ({impulses.sql}) impulses USING (object_id) ORDER BY burns.object_id"
                ),
                source_tables=tuple(sorted((*self.source_tables, *impulses.source_tables))),
            )
        if self.name in {"passive_final_state", "object_final_state", "object_state_first_last"}:
            if "planetary_state" in schema.tables:
                return replace(
                    self,
                    sql=(
                        _PLANETARY_FIRST_LAST_SQL
                        if self.name == "object_state_first_last"
                        else _PLANETARY_FINAL_STATE_SQL
                    ),
                    source_tables=("object_state_frame", "planetary_environment", "planetary_state"),
                )
        elif self.name == "planetary_thrust_history" and "planetary_thrust" not in schema.tables:
            return replace(
                self,
                sql=_LEGACY_PLANETARY_THRUST_SQL,
                source_tables=("planetary_environment", "planetary_state", "thrust"),
            )
        elif self.name == "planetary_burn_activity":
            # The explicit planetary table is the domain gate. Keep the
            # source-table requirement so discovery omits this query from
            # Earth-oriented stores, while the SQL's schema guard makes a
            # direct nonplanetary invocation return no misleading rows.
            if "planetary_state" not in schema.tables:
                return replace(self, sql=_PLANETARY_BURN_ACTIVITY_SQL)
        order = _STATE_FRAME_ORDER.get(self.name)
        if order is None or "object_state_frame" in self.source_tables:
            return self
        if "object_state_frame" not in schema.tables:
            return self
        return replace(
            self,
            sql=(
                f"SELECT samples.*, frames.state_frame FROM ({self.sql}) AS samples "
                f"LEFT JOIN object_state_frame AS frames USING (object_id) ORDER BY {order}"
            ),
            source_tables=tuple(sorted((*self.source_tables, "object_state_frame"))),
        )


def _infer_source_tables(sql: str) -> tuple[str, ...]:
    cte_names = {
        match.group(1)
        for match in re.finditer(r"(?:\bWITH|,)\s+([A-Za-z_][A-Za-z0-9_]*)\s+AS\s*\(", sql, flags=re.IGNORECASE)
    }
    names = {
        match.group(1)
        for match in re.finditer(r"\b(?:FROM|JOIN)\s+([A-Za-z_][A-Za-z0-9_]*)\b", sql, flags=re.IGNORECASE)
        if match.group(1).lower() not in {"select"} and match.group(1) not in cte_names
    }
    return tuple(sorted(names))


SAVED_REVIEW_QUERIES: dict[str, SavedReviewQuery] = {
    "run_metadata": SavedReviewQuery(
        name="run_metadata",
        description=(
            "Run identity, timing, engine/review versions, generated time, config digest, and source reference."
        ),
        sql="SELECT * FROM run_metadata",
    ),
    "objects": SavedReviewQuery(
        name="objects",
        description="Active object inventory.",
        sql="SELECT object_id, object_type, role, mass_initial_kg FROM objects ORDER BY object_id",
    ),
    "artifacts": SavedReviewQuery(
        name="artifacts",
        description="Known output artifact inventory.",
        sql="SELECT artifact_type, artifact_id, path FROM artifacts ORDER BY artifact_type, artifact_id",
    ),
    "passive_final_state": SavedReviewQuery(
        name="passive_final_state",
        description="Final recorded state for passive or controlled runs, with its frame when available.",
        sql=(
            "WITH bounds AS (SELECT object_id, MAX(sample_index) AS last_i FROM object_state "
            "GROUP BY object_id) SELECT s.object_id, s.time_s, s.pos_x_eci_km, s.pos_y_eci_km, "
            "s.pos_z_eci_km, s.vel_x_eci_km_s, s.vel_y_eci_km_s, s.vel_z_eci_km_s "
            "FROM object_state s JOIN bounds b ON s.object_id = b.object_id "
            "AND s.sample_index = b.last_i ORDER BY s.object_id"
        ),
    ),
    "object_final_state": SavedReviewQuery(
        name="object_final_state",
        description="Final recorded state and frame, with derived radius and speed when available.",
        sql=(
            "WITH bounds AS (SELECT object_id, MAX(sample_index) AS last_i FROM object_state "
            "GROUP BY object_id) SELECT s.object_id, s.time_s, s.pos_x_eci_km, s.pos_y_eci_km, "
            "s.pos_z_eci_km, s.vel_x_eci_km_s, s.vel_y_eci_km_s, s.vel_z_eci_km_s, "
            "e.radius_km, e.speed_km_s FROM object_state s "
            "JOIN bounds b ON s.object_id = b.object_id AND s.sample_index = b.last_i "
            "LEFT JOIN object_orbital_elements e USING (sample_index, time_s, object_id) "
            "ORDER BY s.object_id"
        ),
    ),
    "planetary_final_state": SavedReviewQuery(
        name="planetary_final_state",
        description=(
            "Final body-centered planetary state with origin, axes, mass, atmospheric diagnostics, "
            "derived radius/speed, and recorded frame provenance."
        ),
        sql=_PLANETARY_FINAL_STATE_SQL,
        source_tables=("object_state_frame", "planetary_environment", "planetary_state"),
    ),
    "object_eci_radius_extrema": SavedReviewQuery(
        name="object_eci_radius_extrema",
        description="Minimum and maximum sampled ECI radius and speed by object.",
        sql=(
            "SELECT object_id, COUNT(*) AS samples, MIN(radius_km) AS minimum_radius_km, "
            "MAX(radius_km) AS maximum_radius_km, MIN(speed_km_s) AS minimum_speed_km_s, "
            "MAX(speed_km_s) AS maximum_speed_km_s FROM object_orbital_elements "
            "GROUP BY object_id ORDER BY object_id"
        ),
    ),
    "object_orbital_elements_first_last": SavedReviewQuery(
        name="object_orbital_elements_first_last",
        description="First/final derived classical elements with conditioning flags.",
        sql=(
            "WITH bounds AS (SELECT object_id, MIN(sample_index) first_i, MAX(sample_index) last_i "
            "FROM object_orbital_elements GROUP BY object_id) SELECT e.* FROM object_orbital_elements e "
            "JOIN bounds b ON e.object_id=b.object_id AND e.sample_index IN (b.first_i,b.last_i) "
            "ORDER BY e.object_id,e.sample_index"
        ),
    ),
    "ogp_propagation_contract": SavedReviewQuery(
        name="ogp_propagation_contract",
        description="Per-object OGP model, native/output frame, canonical state frame, and TLE-age provenance.",
        sql=(
            "SELECT p.object_id, p.propagation_method, p.propagator_family, p.propagator_name, "
            "p.general_model, p.ogp_regime, p.orbital_period_min, p.native_frame, "
            "p.output_frame, p.state_history_frame, p.frame_transform, f.state_frame, p.tle_epoch_jd_utc, "
            "p.tle_age_start_days, p.tle_age_end_days, p.max_tle_age_days_warning, p.tle_age_warning "
            "FROM object_propagation p "
            "LEFT JOIN object_state_frame f USING (object_id) ORDER BY p.object_id"
        ),
    ),
    "object_propagation_contract": SavedReviewQuery(
        name="object_propagation_contract",
        description=(
            "Branch-aware per-object initialization and continuous-propagation provenance, including "
            "TLE-to-ONP handoffs as well as continuous OGP runs."
        ),
        sql=(
            "SELECT o.object_id, i.source AS initialization_source, i.initialization_model, "
            "i.initialization_propagator_family, i.initialization_propagator_name, "
            "i.handoff_propagation_method, p.propagation_method, p.propagator_family, "
            "p.propagator_name, p.general_model, p.ogp_regime, p.orbital_period_min, "
            "COALESCE(p.native_frame, i.native_frame) AS native_frame, "
            "COALESCE(p.output_frame, i.output_frame) AS output_frame, p.state_history_frame, "
            "COALESCE(p.frame_transform, i.frame_transform) AS frame_transform, f.state_frame, "
            "COALESCE(p.tle_epoch_jd_utc, i.tle_epoch_jd_utc) AS tle_epoch_jd_utc, "
            "i.tle_age_initialization_days, p.tle_age_start_days, p.tle_age_end_days, "
            "p.max_tle_age_days_warning, p.tle_age_warning FROM objects o "
            "LEFT JOIN object_initialization i USING(object_id) "
            "LEFT JOIN object_propagation p USING(object_id) "
            "LEFT JOIN object_state_frame f USING(object_id) ORDER BY o.object_id"
        ),
    ),
    "object_state_first_last": SavedReviewQuery(
        name="object_state_first_last",
        description="First and final position and velocity samples, with their frame when available.",
        sql=(
            "WITH bounds AS (SELECT object_id, MIN(sample_index) AS first_i, "
            "MAX(sample_index) AS last_i FROM object_state GROUP BY object_id) "
            "SELECT s.object_id, s.sample_index, s.time_s, s.pos_x_eci_km, "
            "s.pos_y_eci_km, s.pos_z_eci_km, s.vel_x_eci_km_s, "
            "s.vel_y_eci_km_s, s.vel_z_eci_km_s FROM object_state s "
            "JOIN bounds b ON s.object_id = b.object_id "
            "AND s.sample_index IN (b.first_i, b.last_i) "
            "ORDER BY s.object_id, s.sample_index"
        ),
    ),
    "rendezvous_metrics": SavedReviewQuery(
        name="rendezvous_metrics",
        description="Initial range, final range, closest approach, and closest approach time.",
        sql=(
            "SELECT metric_name, value, units, deputy_id, chief_id FROM metrics "
            "WHERE metric_name IN ('initial_range_km', 'final_range_km', "
            "'closest_approach_km', 'closest_approach_time_s') ORDER BY metric_name"
        ),
    ),
    "rendezvous_closest_approach": SavedReviewQuery(
        name="rendezvous_closest_approach",
        description="Closest relative-state sample by range.",
        sql=(
            "SELECT time_s, deputy_id, chief_id, range_km, range_rate_km_s "
            "FROM relative_state WHERE range_km IS NOT NULL ORDER BY range_km ASC LIMIT 1"
        ),
    ),
    "relative_final_state": SavedReviewQuery(
        name="relative_final_state",
        description="Final relative-state sample.",
        sql=(
            "WITH bounds AS (SELECT deputy_id, chief_id, MAX(sample_index) AS last_i "
            "FROM relative_state GROUP BY deputy_id, chief_id) SELECT r.time_s, r.deputy_id, "
            "r.chief_id, r.r_radial_km, r.i_intrack_km, r.c_crosstrack_km, r.range_km, "
            "r.range_rate_km_s FROM relative_state r JOIN bounds b "
            "ON r.deputy_id = b.deputy_id AND r.chief_id = b.chief_id "
            "AND r.sample_index = b.last_i ORDER BY r.deputy_id, r.chief_id"
        ),
    ),
    "object_covariance_summary": SavedReviewQuery(
        name="object_covariance_summary",
        description=(
            "Per-object propagated covariance uncertainty, conditioning, and eigenvalue bounds. "
            "This is engineering-analysis evidence, not calibrated estimator covariance."
        ),
        sql=(
            "SELECT object_id, COUNT(*) AS samples, MIN(time_s) AS first_time_s, MAX(time_s) AS last_time_s, "
            "MIN(sigma_pos_3d_km) AS minimum_sigma_pos_3d_km, "
            "MAX(sigma_pos_3d_km) AS maximum_sigma_pos_3d_km, "
            "MIN(sigma_vel_3d_km_s) AS minimum_sigma_vel_3d_km_s, "
            "MAX(sigma_vel_3d_km_s) AS maximum_sigma_vel_3d_km_s, "
            "MAX(condition_number) AS maximum_condition_number, "
            "MIN(min_eigenvalue) AS minimum_eigenvalue, MAX(max_eigenvalue) AS maximum_eigenvalue "
            "FROM covariance_state GROUP BY object_id ORDER BY object_id"
        ),
        source_tables=("covariance_state",),
        allow_empty=True,
    ),
    "object_covariance_provenance": SavedReviewQuery(
        name="object_covariance_provenance",
        description=(
            "Object covariance frame, component order, mathematical-validity, calibration, and source receipts."
        ),
        sql=(
            "SELECT object_id, frame, component_order_json, units_json, mathematically_valid, calibrated, "
            "calibration_scope, source, COUNT(*) AS samples, MIN(time_s) AS first_time_s, "
            "MAX(time_s) AS last_time_s FROM object_state_covariance "
            "GROUP BY object_id, frame, component_order_json, units_json, mathematically_valid, "
            "calibrated, calibration_scope, source ORDER BY object_id, first_time_s"
        ),
        source_tables=("object_state_covariance",),
        allow_empty=True,
    ),
    "relative_covariance_summary": SavedReviewQuery(
        name="relative_covariance_summary",
        description=(
            "Per-pair relative-position uncertainty, range-to-sigma screening ratio, and Mahalanobis extrema."
        ),
        sql=(
            "SELECT deputy_id, chief_id, COUNT(*) AS samples, MIN(time_s) AS first_time_s, "
            "MAX(time_s) AS last_time_s, MIN(range_km) AS minimum_range_km, "
            "MAX(range_km) AS maximum_range_km, MAX(sigma_rel_pos_3d_km) AS maximum_sigma_rel_pos_3d_km, "
            "MAX(mahalanobis_distance_pos) AS maximum_mahalanobis_distance_pos, "
            "MIN(range_to_sigma_pos_3d) AS minimum_range_to_sigma_pos_3d "
            "FROM relative_covariance GROUP BY deputy_id, chief_id ORDER BY deputy_id, chief_id"
        ),
        source_tables=("relative_covariance",),
        allow_empty=True,
    ),
    "relative_covariance_history": SavedReviewQuery(
        name="relative_covariance_history",
        description=(
            "Time-indexed relative-position uncertainty and range evidence for each deputy/chief pair."
        ),
        sql=(
            "SELECT sample_index, time_s, deputy_id, chief_id, r_radial_km, i_intrack_km, c_crosstrack_km, "
            "range_km, sigma_r_radial_km, sigma_i_intrack_km, sigma_c_crosstrack_km, "
            "sigma_rel_pos_3d_km, mahalanobis_distance_pos, range_to_sigma_pos_3d "
            "FROM relative_covariance ORDER BY deputy_id, chief_id, time_s, sample_index"
        ),
        source_tables=("relative_covariance",),
        allow_empty=True,
    ),
    "closest_approach_screening": SavedReviewQuery(
        name="closest_approach_screening",
        description=(
            "Closest-approach conjunction screening rows with TCA, miss distance, hard-body radius, "
            "encounter-plane uncertainty, and screening probability."
        ),
        sql=(
            "SELECT deputy_id, chief_id, method, screening_label, time_of_closest_approach_s, sample_index, "
            "interval_fraction, miss_distance_km, relative_speed_km_s, hard_body_radius_km, "
            "hard_body_radius_m, pc_screening, pc_log10, mahalanobis_distance_plane, plane_miss_x_km, "
            "plane_miss_y_km, plane_sigma_major_km, plane_sigma_minor_km, plane_cov_xx_km2, "
            "plane_cov_xy_km2, plane_cov_yy_km2, range_to_hard_body_radius "
            "FROM conjunction_screening ORDER BY time_of_closest_approach_s, deputy_id, chief_id"
        ),
        source_tables=("conjunction_screening",),
        allow_empty=True,
    ),
    "burn_activity": SavedReviewQuery(
        name="burn_activity",
        description="Applied acceleration and active burn sample counts by object.",
        sql=(
            "SELECT object_id, COUNT(*) AS samples, SUM(burn_active) AS active_samples, "
            "MAX(accel_norm_km_s2) AS max_accel_km_s2 FROM thrust GROUP BY object_id "
            "ORDER BY object_id"
        ),
        max_vm_steps=500_000,
    ),
    "planetary_burn_activity": SavedReviewQuery(
        name="planetary_burn_activity",
        description=(
            "Applied planetary thrust samples and the realized per-object delta-v summary. "
            "Thrust values are recorded accelerations in km/s^2."
        ),
        sql=_PLANETARY_BURN_ACTIVITY_SQL,
        source_tables=("metrics", "planetary_state", "thrust"),
        allow_empty=True,
        max_vm_steps=500_000,
    ),
    "planetary_thrust_history": SavedReviewQuery(
        name="planetary_thrust_history",
        description="Sampled applied acceleration in km/s^2 with the central body, origin and inertial axes.",
        sql=_PLANETARY_THRUST_ENVIRONMENT + (
            "SELECT t.object_id, t.sample_index, t.time_s, e.central_body, t.origin_center_id, t.inertial_axes, "
            "t.accel_x_inertial_km_s2, t.accel_y_inertial_km_s2, t.accel_z_inertial_km_s2, "
            "t.accel_norm_km_s2, t.burn_active FROM planetary_thrust t "
            "JOIN environment e USING (origin_center_id, inertial_axes) ORDER BY t.object_id, t.sample_index"
        ),
        allow_empty=True,
    ),
    "burn_command_summary": SavedReviewQuery(
        name="burn_command_summary",
        description=(
            "Original scheduled-burn request, controller command, applied acceleration, saturation, and "
            "realized finite-burn delta-v by object. When impulse evidence is supported, "
            "total_delta_v_m_s also includes instantaneous maneuvers. "
            "Applied thrust rows are retained samples, so active-sample counts are not continuous burn duration."
        ),
        sql=(
            "WITH decisions AS (SELECT object_id, COUNT(*) decision_samples, SUM(burn_requested) requested_samples, "
            "SUM(burn_applied) applied_decision_samples, SUM(saturated) saturated_samples, "
            "MAX(requested_accel_norm_km_s2) max_requested_accel_km_s2, "
            "MAX(applied_accel_norm_km_s2) max_applied_accel_km_s2 FROM controller_decisions GROUP BY object_id), "
            "realized AS (SELECT object_id, SUM(burn_active) active_thrust_samples, "
            "MAX(accel_norm_km_s2) max_realized_accel_km_s2 FROM thrust GROUP BY object_id), "
            "diagnostics AS (SELECT object_id, "
            "MAX(CASE WHEN field_name='scheduled_burn_original_accel_m_s2' THEN value_real END) "
            "original_requested_accel_m_s2, "
            "MAX(CASE WHEN field_name='scheduled_burn_original_force_n' THEN value_real END) "
            "original_requested_force_n, "
            "MAX(CASE WHEN field_name='scheduled_burn_original_delta_v_m_s' THEN value_real END) "
            "original_requested_delta_v_m_s, "
            "MAX(CASE WHEN field_name='scheduled_burn_duration_s' THEN value_real END) scheduled_burn_duration_s, "
            "MAX(CASE WHEN field_name='requested_force_n' THEN value_real END) controller_requested_force_n, "
            "MAX(CASE WHEN field_name='scheduled_burn_controller_clipped' THEN value_integer END) "
            "controller_clipped FROM fsw_diagnostic_fields GROUP BY object_id), "
            "dv AS (SELECT object_id, value realized_delta_v_m_s FROM metrics WHERE metric_name='total_dv_m_s'), "
            "object_ids AS (SELECT object_id FROM decisions UNION SELECT object_id FROM realized "
            "UNION SELECT object_id FROM diagnostics UNION SELECT object_id FROM dv) "
            "SELECT ids.object_id, d.decision_samples, d.requested_samples, d.applied_decision_samples, "
            "d.saturated_samples, d.max_requested_accel_km_s2, d.max_applied_accel_km_s2, "
            "g.original_requested_accel_m_s2, g.original_requested_force_n, "
            "g.original_requested_delta_v_m_s, g.scheduled_burn_duration_s, "
            "g.controller_requested_force_n, g.controller_clipped, "
            "r.active_thrust_samples, r.max_realized_accel_km_s2, dv.realized_delta_v_m_s "
            "FROM object_ids ids LEFT JOIN decisions d USING(object_id) LEFT JOIN diagnostics g USING(object_id) "
            "LEFT JOIN realized r USING(object_id) LEFT JOIN dv USING(object_id) ORDER BY ids.object_id"
        ),
        allow_empty=True,
        max_vm_steps=500_000,
    ),
    "burn_events": SavedReviewQuery(
        name="burn_events",
        description="Finite-burn start/end and instantaneous maneuver events.",
        sql=(
            "SELECT time_s, object_id, event_type, message FROM events "
            "WHERE event_type IN ('burn_start', 'burn_end', 'impulsive_maneuver') ORDER BY time_s, event_id"
        ),
        allow_empty=True,
    ),
    "controller_decisions": SavedReviewQuery(
        name="controller_decisions",
        description="Compact controller decisions, requested/applied commands, and runtime gate status.",
        sql=(
            "SELECT time_s, object_id, orbit_controller, attitude_controller, mission_strategy, "
            "mission_execution, requested_accel_norm_km_s2, applied_accel_norm_km_s2, "
            "burn_requested, burn_applied, saturated, deadline_missed "
            "FROM controller_decisions ORDER BY time_s, object_id, decision_index"
        ),
    ),
    "mission_mode_timeline": SavedReviewQuery(
        name="mission_mode_timeline",
        description="Mission phase and executive-mode timeline by object.",
        sql=(
            "SELECT time_s, object_id, mission_strategy, mission_execution, mission_phase, executive_mode "
            "FROM mission_modes ORDER BY time_s, object_id, decision_index"
        ),
    ),
    "mission_transitions": SavedReviewQuery(
        name="mission_transitions",
        description="Mission-executive transitions and trigger evidence.",
        sql=(
            "SELECT time_s, object_id, from_mode, to_mode, trigger, reason, detail_json "
            "FROM mission_transitions ORDER BY time_s, object_id, decision_index"
        ),
        allow_empty=True,
    ),
    "command_gate_activity": SavedReviewQuery(
        name="command_gate_activity",
        description="Burn requests suppressed or limited by alignment, fuel, actuator, or deadline gates.",
        sql=(
            "SELECT time_s, object_id, burn_requested, burn_applied, alignment_error_rad, alignment_ok, "
            "fuel_depleted, actuator_limited, deadline_missed, gate_reason FROM command_gates "
            "WHERE gate_reason IS NOT NULL OR burn_requested != burn_applied "
            "ORDER BY time_s, object_id, decision_index"
        ),
        allow_empty=True,
    ),
    "fsw_invocation_summary": SavedReviewQuery(
        name="fsw_invocation_summary",
        description="GNC v2 stack identity, invocation count, inputs, commands, and telemetry by satellite.",
        sql=(
            "SELECT object_id, stack_id, stack_version, COUNT(*) AS invocation_count, "
            "SUM(input_count) AS input_count, SUM(command_count) AS command_count, "
            "SUM(telemetry_count) AS telemetry_count FROM fsw_invocations "
            "GROUP BY object_id, stack_id, stack_version ORDER BY object_id"
        ),
        allow_empty=True,
    ),
    "fsw_diagnostic_field_inventory": SavedReviewQuery(
        name="fsw_diagnostic_field_inventory",
        description=(
            "Bounded diagnostic topic/field inventory with sample counts and time bounds; use the returned "
            "field_name in a selective follow-up query instead of scanning full diagnostic envelopes."
        ),
        sql=(
            "SELECT object_id, topic, field_name, unit, value_kind, COUNT(*) AS samples, "
            "MIN(generated_time_ns) AS first_time_ns, MAX(generated_time_ns) AS last_time_ns "
            "FROM fsw_diagnostic_fields GROUP BY object_id, topic, field_name, unit, value_kind "
            "ORDER BY object_id, topic, field_name"
        ),
        allow_empty=True,
        max_vm_steps=750_000,
    ),
    "fsw_sensor_deliveries": SavedReviewQuery(
        name="fsw_sensor_deliveries",
        description="Delivered GNC v2 measurement packets and their source/delivery times.",
        sql=(
            "SELECT object_id, invocation_id, packet_source_id, packet_boot_id, packet_sequence, "
            "source_time_ns, delivery_time_ns, schema FROM fsw_input_events "
            "WHERE kind = 'measurement' ORDER BY object_id, delivery_time_ns, packet_source_id, packet_sequence"
        ),
        allow_empty=True,
    ),
    "actuator_command_chain": SavedReviewQuery(
        name="actuator_command_chain",
        description="GNC v2 command issue, receipt disposition, and physical realization chain.",
        sql=(
            "SELECT c.object_id, c.invocation_id, c.actuator_id, c.command_source_id, "
            "c.command_boot_id, c.command_sequence, c.issued_time_ns, c.not_before_ns, c.expires_at_ns, "
            "r.received_time_ns, r.disposition, a.interval_start_ns, a.interval_end_ns, "
            "a.demand_mode, a.saturated FROM actuator_commands c "
            "LEFT JOIN actuator_command_receipts r ON r.object_id = c.object_id "
            "AND r.command_source_id = c.command_source_id AND r.command_boot_id = c.command_boot_id "
            "AND r.command_sequence = c.command_sequence LEFT JOIN actuator_realization a "
            "ON a.object_id = c.object_id AND a.command_source_id = c.command_source_id "
            "AND a.command_boot_id = c.command_boot_id AND a.command_sequence = c.command_sequence "
            "ORDER BY c.object_id, c.issued_time_ns, c.command_sequence, a.interval_start_ns"
        ),
        allow_empty=True,
    ),
    "fsw_deadline_misses": SavedReviewQuery(
        name="fsw_deadline_misses",
        description="GNC v2 task releases that exceeded their modeled execution budget.",
        sql=(
            "SELECT object_id, invocation_id, task_id, release_time_ns, modeled_execution_duration_ns, "
            "execution_budget_ns FROM fsw_task_timing WHERE deadline_missed = 1 "
            "ORDER BY object_id, release_time_ns, task_id"
        ),
        allow_empty=True,
    ),
    "safety_requirement_status": SavedReviewQuery(
        name="safety_requirement_status",
        description="Recorded post-run status for every specified flight-software safety requirement.",
        sql=(
            "SELECT object_id, invocation_id, requirement_id, satisfied, source, detail_json "
            "FROM safety_requirement_evidence ORDER BY object_id, requirement_id, invocation_id"
        ),
        allow_empty=True,
    ),
    "fsw_checkpoint_summary": SavedReviewQuery(
        name="fsw_checkpoint_summary",
        description="GNC v2 checkpoint identities and state hashes without exposing opaque state bytes.",
        sql=(
            "SELECT object_id, invocation_id, stack_id, stack_version, state_hash_sha256 "
            "FROM fsw_snapshots ORDER BY object_id, invocation_id"
        ),
        allow_empty=True,
    ),
    "event_log": SavedReviewQuery(
        name="event_log",
        description="Complete ordered termination and runtime event log.",
        sql=(
            "SELECT time_s, object_id, event_type, severity, message FROM events "
            "ORDER BY time_s, event_id"
        ),
        allow_empty=True,
    ),
    "mission_recovery_summary": SavedReviewQuery(
        name="mission_recovery_summary",
        description="Mission-recovery delta-v, time, propellant, and method for configured recovery analysis.",
        sql=(
            "SELECT object_id, goal, method, recovery_available, recovery_delta_v_m_s, "
            "recovery_time_s, recovery_time_basis, propellant_kg, disturbance_delta_v_m_s, "
            "slot_recovery_found, slot_recovery_time_s, best_slot_time_s "
            "FROM mission_recovery_summary"
        ),
    ),
    "mission_recovery_elements": SavedReviewQuery(
        name="mission_recovery_elements",
        description="Initial and final orbital elements used by configured mission-recovery analysis.",
        sql=(
            "SELECT object_id, state_label, a_km, ecc, inc_deg, raan_deg, argp_deg, "
            "true_anomaly_deg FROM mission_recovery_elements ORDER BY object_id, state_label"
        ),
    ),
    "mission_recovery_candidates": SavedReviewQuery(
        name="mission_recovery_candidates",
        description=(
            "Original-orbit analytical baselines and Orbit Transfer Planner candidates ranked by feasibility, "
            "delta-v, and time."
        ),
        sql=(
            "SELECT candidate_id, object_id, goal, source, source_family, target_basis, "
            "transfer_type, planned_delta_v_m_s, planned_time_s, departure_wait_s, "
            "time_of_flight_s, propellant_kg, feasible, verified, recommended_modes_json "
            "FROM mission_recovery_candidates ORDER BY feasible DESC, planned_delta_v_m_s, planned_time_s"
        ),
    ),
    "mission_recovery_burns": SavedReviewQuery(
        name="mission_recovery_burns",
        description="Burn sequence rows for original-orbit baselines and Orbit Transfer Planner candidates.",
        sql=(
            "SELECT candidate_id, burn_index, start_time_s, duration_s, frame, axis, delta_v_m_s "
            "FROM mission_recovery_burns ORDER BY candidate_id, burn_index"
        ),
    ),
    "ground_access_summary": SavedReviewQuery(
        name="ground_access_summary",
        description=(
            "Access sample counts, left-endpoint credited duration, minimum range, and maximum elevation "
            "by station/object."
        ),
        sql=(
            "WITH samples AS (SELECT *, LEAD(time_s) OVER (PARTITION BY station_id, object_id "
            "ORDER BY sample_index) AS next_time_s FROM ground_access) "
            "SELECT station_id, object_id, COUNT(*) AS samples, SUM(access) AS access_samples, "
            "SUM(CASE WHEN access = 1 THEN COALESCE(next_time_s - time_s, 0.0) ELSE 0.0 END) "
            "AS credited_access_duration_s, MIN(range_km) AS min_range_km, "
            "MAX(elevation_deg) AS max_elevation_deg FROM samples "
            "GROUP BY station_id, object_id ORDER BY station_id, object_id"
        ),
    ),
    "ground_access_no_access_reasons": SavedReviewQuery(
        name="ground_access_no_access_reasons",
        description="No-access reason counts by station/object.",
        sql=(
            "SELECT station_id, object_id, reason, COUNT(*) AS samples FROM ground_access "
            "WHERE access = 0 GROUP BY station_id, object_id, reason "
            "ORDER BY station_id, object_id, samples DESC"
        ),
    ),
    "ground_access_windows": SavedReviewQuery(
        name="ground_access_windows",
        description=(
            "Access windows with sampled bounds, explicit first-no-access boundary, credited duration, "
            "extrema, refinement status, and run-boundary censoring."
        ),
        sql=(
            "SELECT station_id, object_id, window_index, start_s, end_s, duration_s, "
            "last_access_sample_s, first_no_access_sample_s, sample_span_s, credited_duration_s, "
            "start_censored, end_censored, minimum_range_km, maximum_elevation_deg, refinement_status, "
            "boundary_semantics "
            "FROM ground_access_windows ORDER BY station_id, object_id, window_index"
        ),
        allow_empty=True,
    ),
    "coverage_summary": SavedReviewQuery(
        name="coverage_summary",
        description=(
            "Whole-Earth coverage sample count, instantaneous extrema, time-weighted mean, "
            "and ever-covered fraction by analysis."
        ),
        sql=(
            "SELECT s.analysis_id, s.source_object_id, "
            "json_extract(s.summary_json, '$.sensor_id') AS sensor_id, "
            "json_extract(s.summary_json, '$.order') AS grid_order, "
            "COUNT(c.sample_index) AS samples, "
            "MIN(c.instantaneous_covered_fraction) AS minimum_fraction, "
            "MAX(c.instantaneous_covered_fraction) AS maximum_fraction, "
            "json_extract(s.summary_json, '$.time_weighted_mean_covered_fraction') "
            "AS time_weighted_mean_covered_fraction, "
            "json_extract(s.summary_json, '$.ever_covered_fraction') AS ever_covered_fraction "
            "FROM coverage_summary s LEFT JOIN coverage_samples c USING (analysis_id) "
            "GROUP BY s.analysis_id, s.source_object_id, s.summary_json "
            "ORDER BY s.analysis_id"
        ),
    ),
    "coverage_transition_summary": SavedReviewQuery(
        name="coverage_transition_summary",
        description="Coverage acquisition/loss counts by refinement disposition.",
        sql=(
            "SELECT analysis_id, transition_kind, disposition, COUNT(*) AS transitions "
            "FROM coverage_transitions GROUP BY analysis_id, transition_kind, disposition "
            "ORDER BY analysis_id, transition_kind, disposition"
        ),
        allow_empty=True,
    ),
    "directed_link_summary": SavedReviewQuery(
        name="directed_link_summary",
        description=(
            "Directed-link sampled availability, range, and margin extrema by analysis."
        ),
        sql=(
            "SELECT s.analysis_id, s.link_id, s.tx_object_id, s.rx_object_id, "
            "s.tx_endpoint_kind, s.rx_endpoint_kind, s.tx_terminal_parent_frame, s.rx_terminal_parent_frame, "
            "COUNT(l.sample_index) AS samples, SUM(l.available) AS available_samples, "
            "MIN(l.range_km) AS minimum_range_km, MAX(l.range_km) AS maximum_range_km, "
            "MIN(l.margin_db) AS minimum_margin_db, MAX(l.margin_db) AS maximum_margin_db, "
            "json_extract(s.summary_json, '$.available_duration_s') AS available_duration_s, "
            "json_extract(s.summary_json, '$.estimated_delivered_data_bits') "
            "AS estimated_delivered_data_bits "
            "FROM link_summary s LEFT JOIN link_samples l USING (analysis_id) "
            "GROUP BY s.analysis_id, s.link_id, s.tx_object_id, s.rx_object_id, "
            "s.tx_endpoint_kind, s.rx_endpoint_kind, s.tx_terminal_parent_frame, s.rx_terminal_parent_frame, "
            "s.summary_json "
            "ORDER BY s.analysis_id"
        ),
    ),
    "access_chain_summary": SavedReviewQuery(
        name="access_chain_summary",
        description="End-to-end access and redundancy durations.",
        sql="SELECT * FROM access_chain_summary ORDER BY analysis_id",
        allow_empty=True,
    ),
    "access_chain_windows": SavedReviewQuery(
        name="access_chain_windows",
        description="Feasible path windows with the link or sensor evidence at each boundary.",
        sql="SELECT * FROM access_chain_windows ORDER BY analysis_id, path_id, start_s",
        allow_empty=True,
    ),
    "directed_link_windows": SavedReviewQuery(
        name="directed_link_windows",
        description="Directed-link availability windows with margin and refinement evidence.",
        sql=(
            "SELECT analysis_id, interval_index, start_s, end_s, duration_s, "
            "minimum_margin_db, mean_margin_db, maximum_margin_db, "
            "estimated_delivered_data_bits, acquisition_disposition, loss_disposition "
            "FROM link_windows ORDER BY analysis_id, interval_index"
        ),
        allow_empty=True,
    ),
    "attitude_rates_first_last": SavedReviewQuery(
        name="attitude_rates_first_last",
        description="First and final angular-rate samples by object.",
        sql=(
            "WITH bounds AS (SELECT object_id, MIN(sample_index) AS first_i, "
            "MAX(sample_index) AS last_i FROM object_state GROUP BY object_id) "
            "SELECT s.object_id, s.time_s, s.omega_x_rad_s, s.omega_y_rad_s, "
            "s.omega_z_rad_s FROM object_state s JOIN bounds b ON s.object_id = b.object_id "
            "AND s.sample_index IN (b.first_i, b.last_i) ORDER BY s.object_id, s.sample_index"
        ),
    ),
    "attitude_error_first_last": SavedReviewQuery(
        name="attitude_error_first_last",
        description="First/final attitude error for each object, from retained desired quaternions or controller telemetry.",
        sql=(
            "WITH ranked AS (SELECT a.object_id, a.sample_index, a.time_s, "
            "a.pointing_error_deg, a.quat_error_angle_deg, a.rowid AS source_rowid, "
            "ROW_NUMBER() OVER (PARTITION BY a.object_id ORDER BY a.time_s, a.sample_index, a.rowid) AS first_rank, "
            "ROW_NUMBER() OVER (PARTITION BY a.object_id ORDER BY a.time_s DESC, a.sample_index DESC, a.rowid DESC) AS last_rank "
            "FROM attitude_error a) "
            "SELECT object_id, sample_index, time_s, pointing_error_deg, quat_error_angle_deg "
            "FROM ranked WHERE first_rank = 1 OR last_rank = 1 "
            "ORDER BY object_id, time_s, sample_index, source_rowid"
        ),
        allow_empty=True,
    ),
    "attitude_state_first_last": SavedReviewQuery(
        name="attitude_state_first_last",
        description="First and final quaternion and angular-rate samples by object.",
        sql=(
            "WITH bounds AS (SELECT object_id, MIN(sample_index) AS first_i, "
            "MAX(sample_index) AS last_i FROM object_state GROUP BY object_id) "
            "SELECT s.object_id, s.time_s, s.quat_w, s.quat_x, s.quat_y, s.quat_z, "
            "s.omega_x_rad_s, s.omega_y_rad_s, s.omega_z_rad_s FROM object_state s "
            "JOIN bounds b ON s.object_id = b.object_id "
            "AND s.sample_index IN (b.first_i, b.last_i) ORDER BY s.object_id, s.sample_index"
        ),
    ),
    "workflow_metadata": SavedReviewQuery(
        name="workflow_metadata",
        description="Workflow review type, scenario, status, generation time, schema version, and source config.",
        sql=(
            "SELECT workflow_type, scenario_name, title, status, generated_utc, "
            "review_schema_version, source_config FROM workflow_metadata"
        ),
    ),
    "workflow_artifacts": SavedReviewQuery(
        name="workflow_artifacts",
        description="Workflow review artifact inventory.",
        sql="SELECT artifact_key, artifact_type, path FROM workflow_artifacts ORDER BY artifact_type, artifact_key",
    ),
    "controller_bench_runs": SavedReviewQuery(
        name="controller_bench_runs",
        description="Controller-bench run pass/fail rows and output directories.",
        sql=(
            "SELECT variant_name, case_name, passed, failure_count, output_dir "
            "FROM bench_runs ORDER BY variant_name, case_name"
        ),
    ),
    "controller_bench_leaderboard": SavedReviewQuery(
        name="controller_bench_leaderboard",
        description="Controller-bench leaderboard rows by objective and metric.",
        sql=(
            "SELECT kind, objective, metric, rank, variant_name, value, samples "
            "FROM bench_leaderboard ORDER BY kind, objective, metric, rank"
        ),
    ),
    "controller_bench_failures": SavedReviewQuery(
        name="controller_bench_failures",
        description="Controller-bench objective failures and suggestions.",
        sql=(
            "SELECT variant_name, case_name, objective, metric, reason, failure_mode, suggestion "
            "FROM bench_failures ORDER BY variant_name, case_name, objective"
        ),
    ),
    "sensitivity_rankings": SavedReviewQuery(
        name="sensitivity_rankings",
        description="Sensitivity parameters ranked by effect size.",
        sql=(
            "SELECT parameter_path, metric_path, method, effect_size, rank "
            "FROM sensitivity_rankings ORDER BY rank, parameter_path, metric_path"
        ),
    ),
    "sensitivity_runs": SavedReviewQuery(
        name="sensitivity_runs",
        description="Sensitivity generated-run status and changed parameter rows.",
        sql=(
            "SELECT run_id, status, parameter_path, parameter_value, output_dir "
            "FROM sensitivity_runs ORDER BY run_id"
        ),
    ),
    "campaign_runs": SavedReviewQuery(
        name="campaign_runs",
        description="Monte Carlo campaign runs with pass/fail and key metrics.",
        sql=(
            "SELECT iteration, passed, closest_approach_km, duration_s, total_dv_m_s, output_dir "
            "FROM campaign_runs ORDER BY iteration"
        ),
    ),
    "campaign_metrics": SavedReviewQuery(
        name="campaign_metrics",
        description="Flattened Monte Carlo campaign metrics by iteration.",
        sql="SELECT iteration, metric_name, metric_value FROM campaign_metrics ORDER BY iteration, metric_name",
    ),
    "validation_benchmarks": SavedReviewQuery(
        name="validation_benchmarks",
        description="Validation benchmark pass/fail rows.",
        sql=(
            "SELECT benchmark_name, kind, passed, duration_s, output_dir "
            "FROM validation_benchmarks ORDER BY benchmark_name"
        ),
    ),
    "od_phase9_pilots": SavedReviewQuery(
        name="od_phase9_pilots",
        description="Productized OD pilot capability, claim level, readiness, and evidence packet paths.",
        sql=(
            "SELECT case_id, capability_id, claim_level, status, passed, evidence_packet_path "
            "FROM od_phase9_pilots ORDER BY case_id"
        ),
        maturity="supported",
    ),
    "sequential_od_summary": SavedReviewQuery(
        name="sequential_od_summary",
        description="Sequential OD estimator, observation decisions, and evidence state.",
        sql=(
            "SELECT object_id, estimator, observation_count, accepted_count, rejected_count, evidence_status "
            "FROM sequential_od_run"
        ),
        maturity="supported",
    ),
    "integrated_relative_od_models": SavedReviewQuery(
        name="integrated_relative_od_models",
        description="Integrated relative OD model fit, holdout, and sequential comparison rows.",
        sql=(
            "SELECT model, fit_position_rms_m, holdout_position_rms_m, batch_solver_success, "
            "sequential_position_rms_m FROM relative_od_models ORDER BY model"
        ),
        maturity="supported",
    ),
    "spacecraft_resource_extrema": SavedReviewQuery(
        name="spacecraft_resource_extrema",
        description=(
            "Per-object sampled resource extrema, including thermal state, battery state, load service, "
            "and power-balance residuals."
        ),
        sql=(
            "SELECT object_id, COUNT(*) AS samples, MIN(time_s) AS first_time_s, MAX(time_s) AS last_time_s, "
            "MIN(temperature_k) AS minimum_temperature_k, MAX(temperature_k) AS maximum_temperature_k, "
            "MIN(battery_soc) AS minimum_battery_soc, MAX(battery_soc) AS maximum_battery_soc, "
            "MIN(battery_energy_wh) AS minimum_battery_energy_wh, MAX(battery_energy_wh) AS maximum_battery_energy_wh, "
            "MAX(load_demand_w) AS maximum_load_demand_w, MAX(unmet_load_w) AS maximum_unmet_load_w, "
            "MAX(ABS(power_balance_residual_w)) AS maximum_power_balance_residual_w "
            "FROM spacecraft_resources GROUP BY object_id ORDER BY object_id"
        ),
        allow_empty=True,
    ),
    "spacecraft_resource_timeline": SavedReviewQuery(
        name="spacecraft_resource_timeline",
        description="Recorded per-object thermal, power, battery, and load timeline samples.",
        sql=(
            "SELECT object_id, time_s, temperature_k, battery_soc, battery_energy_wh, load_demand_w, "
            "load_served_w, unmet_load_w, solar_generation_w, battery_charge_w, battery_discharge_w, "
            "power_balance_residual_w FROM spacecraft_resources ORDER BY object_id, time_s"
        ),
        allow_empty=True,
        max_vm_steps=750_000,
    ),
    "spacecraft_resource_event_timeline": SavedReviewQuery(
        name="spacecraft_resource_event_timeline",
        description="Sparse resource-control, limit, activity, and thermal event records by object and time.",
        sql=(
            "SELECT object_id, time_s, event_id, kind, phase, status, reason, component_id, "
            "activity_id, load_id, value, units, detail_json FROM resource_events "
            "ORDER BY object_id, time_s, record_index"
        ),
        allow_empty=True,
        max_vm_steps=750_000,
    ),
    "spacecraft_resource_load_timeline": SavedReviewQuery(
        name="spacecraft_resource_load_timeline",
        description="Requested, enabled, served, unmet, and heat-producing resource loads by activity.",
        sql=(
            "SELECT object_id, time_s, interval_start_s, activity_id, load_id, component_id, kind, requested_w, enabled_w, "
            "served_w, unmet_w, withheld_w, heat_w, priority, requested_energy_j, enabled_energy_j, "
            "served_energy_j, unmet_energy_j, withheld_energy_j, status, reason, detail_json FROM resource_loads "
            "ORDER BY object_id, time_s, record_index"
        ),
        allow_empty=True,
        max_vm_steps=750_000,
    ),
    "spacecraft_resource_limit_timeline": SavedReviewQuery(
        name="spacecraft_resource_limit_timeline",
        description="Resource operating limits, values, margins, and dispositions by component.",
        sql=(
            "SELECT object_id, time_s, limit_id, component_id, metric, value, lower, upper, margin, units, "
            "status, reason, detail_json FROM resource_limits ORDER BY object_id, time_s, record_index"
        ),
        allow_empty=True,
        max_vm_steps=750_000,
    ),
    "spacecraft_resource_activity_timeline": SavedReviewQuery(
        name="spacecraft_resource_activity_timeline",
        description="Planned versus realized spacecraft activity windows and resource disposition.",
        sql=(
            "SELECT object_id, time_s, activity_id, kind, status, reason, planned_start_s, planned_end_s, "
            "actual_start_s, actual_end_s, requested_energy_j, served_energy_j, data_bytes, detail_json "
            "FROM resource_activities ORDER BY object_id, time_s, record_index"
        ),
        allow_empty=True,
        max_vm_steps=750_000,
    ),
    "spacecraft_resource_link_flow_timeline": SavedReviewQuery(
        name="spacecraft_resource_link_flow_timeline",
        description="Signed thermal-network link transfers and interval-integrated conductive energy.",
        sql=(
            "SELECT object_id, time_s, interval_start_s, source_node_id, target_node_id, link_id, direction, heat_w, "
            "heat_energy_j, conductive_heat_w, units, detail_json FROM resource_link_flows "
            "ORDER BY object_id, time_s, record_index"
        ),
        allow_empty=True,
        max_vm_steps=750_000,
    ),
    "spacecraft_atmospheric_heating_extrema": SavedReviewQuery(
        name="spacecraft_atmospheric_heating_extrema",
        description=(
            "Per-object sampled trajectory atmospheric heat-flux, absorbed-power, and cumulative-load extrema."
        ),
        sql=(
            "SELECT object_id, COUNT(*) AS samples, MIN(time_s) AS first_time_s, MAX(time_s) AS last_time_s, "
            "MAX(atmospheric_heat_rate_w_m2) AS maximum_atmospheric_heat_rate_w_m2, "
            "MAX(atmospheric_heat_w) AS maximum_atmospheric_heat_w, "
            "MAX(atmospheric_heat_energy_j) AS final_atmospheric_heat_energy_j, "
            "MAX(atmospheric_heat_load_j_m2) AS final_atmospheric_heat_load_j_m2 "
            "FROM spacecraft_resources GROUP BY object_id ORDER BY object_id"
        ),
        allow_empty=True,
    ),
    "spacecraft_atmospheric_heating_timeline": SavedReviewQuery(
        name="spacecraft_atmospheric_heating_timeline",
        description="Recorded trajectory atmospheric heat flux, absorbed power, energy, and load by object and epoch.",
        sql=(
            "SELECT object_id, time_s, atmospheric_heat_rate_w_m2, atmospheric_heat_w, "
            "atmospheric_heat_energy_j, atmospheric_heat_load_j_m2 "
            "FROM spacecraft_resources ORDER BY object_id, time_s"
        ),
        allow_empty=True,
        max_vm_steps=750_000,
    ),
    "spacecraft_thermal_node_extrema": SavedReviewQuery(
        name="spacecraft_thermal_node_extrema",
        description="Per-node sampled temperature extrema and maximum radiated heat in watts.",
        sql=(
            "SELECT object_id, node_id, COUNT(*) AS samples, MIN(time_s) AS first_time_s, "
            "MAX(time_s) AS last_time_s, MIN(temperature_k) AS minimum_temperature_k, "
            "MAX(temperature_k) AS maximum_temperature_k, MAX(radiated_heat_w) AS maximum_radiated_heat_w "
            "FROM spacecraft_thermal_nodes GROUP BY object_id, node_id ORDER BY object_id, node_id"
        ),
        allow_empty=True,
    ),
    "spacecraft_thermal_node_timeline": SavedReviewQuery(
        name="spacecraft_thermal_node_timeline",
        description=(
            "Recorded thermal-node heat ledger by object, node identity, and saved epoch. "
            "Optional stored/applied/peak fields are available through direct schema discovery."
        ),
        sql=(
            "SELECT object_id, time_s, node_id, temperature_k, internal_heat_w, absorbed_heat_w, "
            "conducted_heat_w, radiated_heat_w FROM spacecraft_thermal_nodes "
            "ORDER BY object_id, node_id, time_s"
        ),
        allow_empty=True,
        max_vm_steps=750_000,
    ),
    "spacecraft_thermal_face_extrema": SavedReviewQuery(
        name="spacecraft_thermal_face_extrema",
        description="Per-face applied heat-flux and accumulated heat extrema by object and face identity.",
        sql=(
            "SELECT object_id, face_id, COUNT(*) AS samples, MIN(time_s) AS first_time_s, "
            "MAX(time_s) AS last_time_s, MIN(area_m2) AS minimum_area_m2, "
            "MAX(area_m2) AS maximum_area_m2, MAX(applied_flux_w_m2) AS maximum_applied_flux_w_m2, "
            "MAX(applied_heat_w) AS maximum_applied_heat_w, "
            "MAX(applied_heat_energy_j) AS maximum_applied_heat_energy_j, "
            "MAX(atmospheric_heat_w) AS maximum_atmospheric_heat_w, "
            "MAX(atmospheric_heat_energy_j) AS maximum_atmospheric_heat_energy_j "
            "FROM spacecraft_thermal_faces GROUP BY object_id, face_id ORDER BY object_id, face_id"
        ),
        allow_empty=True,
    ),
    "spacecraft_thermal_face_timeline": SavedReviewQuery(
        name="spacecraft_thermal_face_timeline",
        description="Recorded thermal-face area, applied flux, heat, and energy by object and face identity.",
        sql=(
            "SELECT object_id, time_s, face_id, area_m2, applied_flux_w_m2, applied_heat_w, "
            "applied_heat_energy_j, atmospheric_heat_w, atmospheric_heat_energy_j "
            "FROM spacecraft_thermal_faces ORDER BY object_id, face_id, time_s"
        ),
        allow_empty=True,
        max_vm_steps=750_000,
    ),
    "ground_segment_contact_summary": SavedReviewQuery(
        name="ground_segment_contact_summary",
        description="Tracking, downlink, and uplink availability counts by ground station and object.",
        sql=(
            "SELECT station_id, object_id, COUNT(*) AS samples, MIN(time_s) AS first_time_s, "
            "MAX(time_s) AS last_time_s, SUM(tracking) AS tracking_samples, SUM(downlink) AS downlink_samples, "
            "SUM(uplink) AS uplink_samples FROM ground_segment_contacts "
            "GROUP BY station_id, object_id ORDER BY station_id, object_id"
        ),
        allow_empty=True,
    ),
    "ground_segment_packet_summary": SavedReviewQuery(
        name="ground_segment_packet_summary",
        description="Packet counts, dispositions, and measured processing delay by station, object, and kind.",
        sql=(
            "SELECT station_id, object_id, kind, disposition, COUNT(*) AS packets, "
            "MIN(received_time_s - measurement_time_s) AS minimum_delay_s, "
            "MAX(received_time_s - measurement_time_s) AS maximum_delay_s "
            "FROM ground_segment_packets GROUP BY station_id, object_id, kind, disposition "
            "ORDER BY station_id, object_id, kind, disposition"
        ),
        allow_empty=True,
    ),
    "ground_segment_packet_timeline": SavedReviewQuery(
        name="ground_segment_packet_timeline",
        description="Ground-segment packet processing, measurement, reception, kind, and disposition timeline.",
        sql=(
            "SELECT time_s, station_id, object_id, measurement_time_s, received_time_s, "
            "received_time_s - measurement_time_s AS delivery_delay_s, kind, disposition "
            "FROM ground_segment_packets ORDER BY time_s, station_id, object_id, kind"
        ),
        allow_empty=True,
        max_vm_steps=750_000,
    ),
    "docking_contact_summary": SavedReviewQuery(
        name="docking_contact_summary",
        description="Sampled docking gap, relative motion, force, load, and torque extrema by phase.",
        sql=(
            "SELECT phase, COUNT(*) AS samples, MIN(time_s) AS first_time_s, MAX(time_s) AS last_time_s, "
            "MIN(gap_m) AS minimum_gap_m, MAX(gap_m) AS maximum_gap_m, "
            "MAX(speed_m_s) AS maximum_speed_m_s, MAX(normal_speed_m_s) AS maximum_normal_speed_m_s, "
            "MAX(interface_force_n) AS maximum_interface_force_n, MAX(normal_load_n) AS maximum_normal_load_n, "
            "MAX(ABS(body_torque_n_m)) AS maximum_body_torque_n_m "
            "FROM docking_samples GROUP BY phase ORDER BY first_time_s, phase"
        ),
        allow_empty=True,
    ),
    "docking_peak_load": SavedReviewQuery(
        name="docking_peak_load",
        description="Single sampled docking row with the greatest interface force, with associated loads and pose.",
        sql=(
            "SELECT time_s, phase, gap_m, lateral_m, normal_speed_m_s, speed_m_s, normal_load_n, "
            "interface_force_n, body_torque_n_m FROM docking_samples "
            "ORDER BY interface_force_n DESC, time_s ASC LIMIT 1"
        ),
        allow_empty=True,
    ),
    "docking_first_last": SavedReviewQuery(
        name="docking_first_last",
        description="First and final sampled docking contact rows.",
        sql=(
            "WITH ranked AS (SELECT d.*, ROW_NUMBER() OVER (ORDER BY time_s ASC) AS first_rank, "
            "ROW_NUMBER() OVER (ORDER BY time_s DESC) AS last_rank FROM docking_samples d) "
            "SELECT time_s, phase, gap_m, lateral_m, normal_speed_m_s, speed_m_s, normal_load_n, "
            "interface_force_n, body_torque_n_m FROM ranked WHERE first_rank = 1 OR last_rank = 1 "
            "ORDER BY time_s"
        ),
        allow_empty=True,
    ),
    "impulsive_maneuver_summary": SavedReviewQuery(
        name="impulsive_maneuver_summary",
        description="Impulsive maneuver count, vector magnitude, total delta-v, and event bounds by object.",
        sql=(
            "SELECT object_id, COUNT(*) AS maneuvers, MIN(time_s) AS first_time_s, MAX(time_s) AS last_time_s, "
            "SUM(sqrt(dv_x_eci_m_s * dv_x_eci_m_s + dv_y_eci_m_s * dv_y_eci_m_s + "
            "dv_z_eci_m_s * dv_z_eci_m_s)) AS total_delta_v_m_s, "
            "MAX(sqrt(dv_x_eci_m_s * dv_x_eci_m_s + dv_y_eci_m_s * dv_y_eci_m_s + "
            "dv_z_eci_m_s * dv_z_eci_m_s)) AS maximum_delta_v_m_s "
            "FROM impulsive_maneuvers GROUP BY object_id ORDER BY object_id"
        ),
        allow_empty=True,
    ),
    "impulsive_maneuver_history": SavedReviewQuery(
        name="impulsive_maneuver_history",
        description="Exact impulsive maneuver vectors, frames, sample indices, and pre/post state evidence.",
        sql=(
            "SELECT maneuver_id, object_id, sample_index, time_s, frame, dv_x_eci_m_s, dv_y_eci_m_s, "
            "dv_z_eci_m_s, pre_vel_x_eci_km_s, pre_vel_y_eci_km_s, pre_vel_z_eci_km_s, "
            "post_vel_x_eci_km_s, post_vel_y_eci_km_s, post_vel_z_eci_km_s "
            "FROM impulsive_maneuvers ORDER BY time_s, object_id, maneuver_id"
        ),
        allow_empty=True,
    ),
    "iod_hypotheses": SavedReviewQuery(
        name="iod_hypotheses",
        description="Initial-orbit determination hypotheses with fit/holdout quality and physical diagnostics.",
        sql=(
            "SELECT hypothesis_id, method, eligible, score, fit_angular_rms_arcsec, "
            "holdout_angular_rms_arcsec, perigee_radius_km, eccentricity FROM iod_hypotheses "
            "ORDER BY eligible DESC, score, hypothesis_id"
        ),
        allow_empty=True,
    ),
    "ogp_od_summary": SavedReviewQuery(
        name="ogp_od_summary",
        description="OGP mean-element orbit-determination solver, fit/holdout quality, and evidence disposition.",
        sql=(
            "SELECT ogp_regime, propagator_name, regime_classification, parameterization, solver_success, "
            "evidence_status, fit_sample_count, holdout_sample_count, fit_whitened_rms, holdout_whitened_rms "
            "FROM ogp_od_run"
        ),
        allow_empty=True,
    ),
    "ogp_od_residuals": SavedReviewQuery(
        name="ogp_od_residuals",
        description="OGP OD fit and holdout residual rows by observation and component.",
        sql=(
            "SELECT observation_id, partition, jd_utc, component, residual, whitened_residual "
            "FROM ogp_od_residuals ORDER BY jd_utc, observation_id, component"
        ),
        allow_empty=True,
        max_vm_steps=750_000,
    ),
    "slr_od_summary": SavedReviewQuery(
        name="slr_od_summary",
        description="SLR orbit-determination fit/holdout quality and observation counts.",
        sql=(
            "SELECT method, evidence_status, fit_range_rms_m, holdout_range_rms_m, observation_count, station_count "
            "FROM external_case_summary"
        ),
        allow_empty=True,
    ),
    "slr_od_residuals": SavedReviewQuery(
        name="slr_od_residuals",
        description="SLR normal-point residuals with normalized residual and station-bias context.",
        sql=(
            "SELECT partition, measurement_id, station_id, time_jd_utc, residual_m, normalized_residual, "
            "aggregate_station_bias_km FROM slr_residuals ORDER BY time_jd_utc, station_id, measurement_id"
        ),
        allow_empty=True,
    ),
    "sequential_od_rejections": SavedReviewQuery(
        name="sequential_od_rejections",
        description="Sequential OD rejected observations, NIS thresholds, and immutable reasons.",
        sql=(
            "SELECT sample_index, time_s, nis, threshold, reason FROM sequential_od_rejections "
            "ORDER BY sample_index"
        ),
        allow_empty=True,
    ),
    "sequential_od_maneuvers": SavedReviewQuery(
        name="sequential_od_maneuvers",
        description="Sequential OD maneuver-detection and recovery events.",
        sql=(
            "SELECT sample_index, time_s, nis, estimated_delta_v_json, action FROM sequential_od_maneuvers "
            "ORDER BY sample_index"
        ),
        allow_empty=True,
    ),
    "integrated_relative_od_summary": SavedReviewQuery(
        name="integrated_relative_od_summary",
        description="Integrated relative OD selected model, observation counts, and evidence disposition.",
        sql=(
            "SELECT schema_version, selected_model, observation_count, holdout_count, evidence_status "
            "FROM integrated_relative_od_run"
        ),
        allow_empty=True,
    ),
    "integrated_relative_od_arcs": SavedReviewQuery(
        name="integrated_relative_od_arcs",
        description="Integrated relative OD arc status and evidence rows.",
        sql="SELECT arc_index, status, start_index, stop_index, evidence_json FROM relative_od_arcs ORDER BY arc_index",
        allow_empty=True,
    ),
    "ground_od_summary": SavedReviewQuery(
        name="ground_od_summary",
        description="Ground-sensor OD residual coverage and fit/holdout summary from recorded residual rows.",
        sql=(
            "SELECT partition, COUNT(*) AS residual_components, COUNT(DISTINCT measurement_id) AS measurements, "
            "COUNT(DISTINCT station_id) AS stations, MIN(time_s) AS first_time_s, MAX(time_s) AS last_time_s, "
            "sqrt(AVG(residual * residual)) AS residual_rms, "
            "sqrt(AVG(whitened_residual * whitened_residual)) AS whitened_rms "
            "FROM ground_od_residuals GROUP BY partition ORDER BY partition"
        ),
        source_tables=("ground_od_residuals",),
        allow_empty=True,
    ),
    "ground_od_residuals": SavedReviewQuery(
        name="ground_od_residuals",
        description="Ground-sensor OD residuals with partition, time, correction, and weighting provenance.",
        sql=(
            "SELECT measurement_id, station_id, partition, time_jd_utc, time_s, component, residual, "
            "whitened_residual, clock_shift_s, refraction_correction_deg, elevation_sigma_scale "
            "FROM ground_od_residuals ORDER BY time_s, station_id, measurement_id, component"
        ),
        allow_empty=True,
    ),
    "rocket_metric_inventory": SavedReviewQuery(
        name="rocket_metric_inventory",
        description="Sampled rocket telemetry metric inventory, units, counts, and time bounds.",
        sql=(
            "SELECT object_id, metric_name, units, COUNT(*) AS samples, MIN(time_s) AS first_time_s, "
            "MAX(time_s) AS last_time_s FROM rocket_metrics GROUP BY object_id, metric_name, units "
            "ORDER BY object_id, metric_name"
        ),
        allow_empty=True,
    ),
    "rocket_metric_extrema": SavedReviewQuery(
        name="rocket_metric_extrema",
        description="Minimum, maximum, and final values for each recorded rocket telemetry metric.",
        sql=(
            "WITH ranked AS (SELECT r.*, ROW_NUMBER() OVER (PARTITION BY object_id, metric_name "
            "ORDER BY time_s DESC, sample_index DESC) AS last_rank FROM rocket_metrics r) "
            "SELECT object_id, metric_name, units, MIN(value) AS minimum_value, MAX(value) AS maximum_value, "
            "MAX(CASE WHEN last_rank = 1 THEN value END) AS final_value, "
            "MAX(CASE WHEN last_rank = 1 THEN time_s END) AS final_time_s "
            "FROM ranked GROUP BY object_id, metric_name, units ORDER BY object_id, metric_name"
        ),
        allow_empty=True,
    ),
    "rocket_landing_contact_summary": SavedReviewQuery(
        name="rocket_landing_contact_summary",
        description="Typed rocket touchdown, rebound, and terminal landing outcomes with impact and failed-limit evidence.",
        sql=(
            "SELECT object_id, event_index, event_kind, time_s, contact_point_id, contact_point_status, "
            "outcome, reason, normal_energy_j, normal_closing_speed_m_s, contact_normal_closing_speed_m_s, "
            "lateral_speed_m_s, tilt_deg, angular_rate_deg_s, surface_altitude_m, contact_height_m, "
            "first_rebound_time_s, failed_limit_count, failed_limits_json "
            "FROM rocket_landing_contacts ORDER BY object_id, event_index"
        ),
        allow_empty=True,
    ),
    "rocket_landing_limit_failures": SavedReviewQuery(
        name="rocket_landing_limit_failures",
        description="Failed numeric and geometric rocket landing checks without parsing event messages.",
        sql=(
            "SELECT object_id, event_index, event_kind, limit_name, value, limit_value, passed "
            "FROM rocket_landing_limit_checks WHERE passed = 0 "
            "ORDER BY object_id, event_index, limit_name"
        ),
        allow_empty=True,
    ),
    "rocket_landing_leg_timeline": SavedReviewQuery(
        name="rocket_landing_leg_timeline",
        description="Per-leg landing gear state, compression, and normal-load evidence at retained contact events.",
        sql=(
            "SELECT object_id, event_index, event_kind, time_s, leg_id, status, extension, compression_m, "
            "normal_load_n, peak_compression_m, peak_normal_load_n, last_command_time_s, last_lock_time_s, "
            "last_rejected_action, last_rejection_time_s FROM rocket_landing_legs "
            "ORDER BY object_id, event_index, leg_id"
        ),
        allow_empty=True,
    ),
    "reentry_metric_inventory": SavedReviewQuery(
        name="reentry_metric_inventory",
        description="Sampled per-object re-entry metric inventory, units, counts, and time bounds.",
        sql=(
            "SELECT object_id, metric_name, units, COUNT(*) AS samples, MIN(time_s) AS first_time_s, "
            "MAX(time_s) AS last_time_s FROM reentry_metrics GROUP BY object_id, metric_name, units "
            "ORDER BY object_id, metric_name"
        ),
        allow_empty=True,
    ),
    "reentry_metric_extrema": SavedReviewQuery(
        name="reentry_metric_extrema",
        description="Minimum, maximum, and final values for each recorded re-entry metric.",
        sql=(
            "SELECT object_id, metric_name, units, MIN(value) AS minimum_value, MAX(value) AS maximum_value, "
            "(SELECT r2.value FROM reentry_metrics r2 WHERE r2.object_id = r.object_id "
            "AND r2.metric_name = r.metric_name AND r2.units IS r.units "
            "ORDER BY r2.time_s DESC, r2.sample_index DESC LIMIT 1) AS final_value "
            "FROM reentry_metrics r GROUP BY object_id, metric_name, units ORDER BY object_id, metric_name"
        ),
        allow_empty=True,
    ),
    "aerodynamic_heating_summary": SavedReviewQuery(
        name="aerodynamic_heating_summary",
        description="Sampled heating-rate and integrated heat-load extrema by object.",
        sql=(
            "SELECT object_id, MIN(CASE WHEN metric_name = 'heat_rate_w_m2' THEN value END) AS minimum_heat_rate_w_m2, "
            "MAX(CASE WHEN metric_name = 'heat_rate_w_m2' THEN value END) AS peak_heat_rate_w_m2, "
            "MAX(CASE WHEN metric_name = 'heat_load_j_m2' THEN value END) AS peak_heat_load_j_m2, "
            "COUNT(DISTINCT sample_index) AS samples FROM aerodynamic_heating GROUP BY object_id ORDER BY object_id"
        ),
        allow_empty=True,
    ),
    "onboard_belief_history": SavedReviewQuery(
        name="onboard_belief_history",
        description="Each object's retained own-state belief components at each saved sample, with units and frame.",
        sql=(
            "SELECT sample_index, time_s, object_id, component_index, component_name, value, units, coordinate_frame "
            "FROM object_belief ORDER BY sample_index, object_id, component_index"
        ),
        allow_empty=True,
    ),
    "onboard_navigation_comparison": SavedReviewQuery(
        name="onboard_navigation_comparison",
        description="Saved orbital belief and same-object truth at the same sample. The difference is belief minus truth "
                    "and requires matching recorded orbit frames.",
        sql=(
            "WITH paired AS ("
            "SELECT b.sample_index, b.time_s, b.object_id, b.component_name, b.units, "
            "b.coordinate_frame AS belief_frame, f.state_frame AS truth_frame, b.value AS belief_value, "
            "CASE WHEN LOWER(b.coordinate_frame) = LOWER(f.state_frame) "
            "AND LOWER(f.state_frame) IN ('eci', 'teme', 'cr3bp_rotating') THEN "
            "CASE b.component_name WHEN 'position_x' THEN s.pos_x_eci_km WHEN 'position_y' THEN s.pos_y_eci_km "
            "WHEN 'position_z' THEN s.pos_z_eci_km WHEN 'velocity_x' THEN s.vel_x_eci_km_s "
            "WHEN 'velocity_y' THEN s.vel_y_eci_km_s WHEN 'velocity_z' THEN s.vel_z_eci_km_s END END AS truth_value, "
            "b.component_index FROM object_belief b LEFT JOIN object_state s "
            "ON s.object_id = b.object_id AND s.sample_index = b.sample_index AND s.time_s = b.time_s "
            "LEFT JOIN object_state_frame f ON f.object_id = b.object_id "
            "WHERE (b.units = 'km' AND b.component_name IN ('position_x', 'position_y', 'position_z')) "
            "OR (b.units = 'km/s' AND b.component_name IN ('velocity_x', 'velocity_y', 'velocity_z'))) "
            "SELECT sample_index, time_s, object_id, component_name, units, belief_frame, truth_frame, belief_value, "
            "truth_value, belief_value - truth_value AS belief_minus_truth FROM paired "
            "ORDER BY sample_index, object_id, component_index"
        ),
        source_tables=("object_belief", "object_state", "object_state_frame"),
        allow_empty=True,
    ),
    "applied_torque_history": SavedReviewQuery(
        name="applied_torque_history",
        description="Recorded applied torque vector in spacecraft body axes, in N m, by object and sample.",
        sql=(
            "SELECT sample_index, time_s, object_id, torque_x_body_n_m, torque_y_body_n_m, torque_z_body_n_m "
            "FROM torque ORDER BY sample_index, object_id"
        ),
        allow_empty=True,
    ),
    "knowledge_track_inventory": SavedReviewQuery(
        name="knowledge_track_inventory",
        description=(
            "Observer-target estimate component inventory with units, frames, sample bounds, and non-null value counts."
        ),
        sql=(
            "SELECT observer_id, target_id, component_name, units, coordinate_frame, COUNT(*) AS samples, "
            "MIN(time_s) AS first_time_s, MAX(time_s) AS last_time_s, COUNT(value) AS samples_with_value, "
            "MIN(CASE WHEN value IS NOT NULL THEN time_s END) AS first_value_time_s, "
            "MAX(CASE WHEN value IS NOT NULL THEN time_s END) AS last_value_time_s FROM knowledge_state "
            "GROUP BY observer_id, target_id, component_name, units, coordinate_frame "
            "ORDER BY observer_id, target_id, MIN(component_index)"
        ),
        allow_empty=True,
    ),
    "knowledge_measurement_inventory": SavedReviewQuery(
        name="knowledge_measurement_inventory",
        description=(
            "Observer-target measurement component inventory with units, frames, sample bounds, and non-null value counts."
        ),
        sql=(
            "SELECT observer_id, target_id, component_name, units, coordinate_frame, COUNT(*) AS samples, "
            "MIN(time_s) AS first_time_s, MAX(time_s) AS last_time_s, COUNT(value) AS samples_with_value, "
            "MIN(CASE WHEN value IS NOT NULL THEN time_s END) AS first_value_time_s, "
            "MAX(CASE WHEN value IS NOT NULL THEN time_s END) AS last_value_time_s FROM knowledge_measurements "
            "GROUP BY observer_id, target_id, component_name, units, coordinate_frame "
            "ORDER BY observer_id, target_id, MIN(component_index)"
        ),
        allow_empty=True,
    ),
    "knowledge_state_timeline": SavedReviewQuery(
        name="knowledge_state_timeline",
        description="Recorded observer-target estimate components, separate from truth and raw measurements.",
        sql=(
            "SELECT sample_index, time_s, observer_id, target_id, component_index, component_name, value, units, "
            "coordinate_frame FROM knowledge_state ORDER BY observer_id, target_id, time_s, component_index"
        ),
        allow_empty=True,
        max_vm_steps=750_000,
    ),
    "knowledge_measurement_timeline": SavedReviewQuery(
        name="knowledge_measurement_timeline",
        description="Recorded observer-target measurement components, separate from filtered estimate state.",
        sql=(
            "SELECT sample_index, time_s, observer_id, target_id, component_index, component_name, value, units, "
            "coordinate_frame FROM knowledge_measurements ORDER BY observer_id, target_id, time_s, component_index"
        ),
        allow_empty=True,
        max_vm_steps=750_000,
    ),
}


def get_saved_review_query(name: str, *, workspace: ReviewWorkspace | None = None) -> SavedReviewQuery | None:
    """Resolve a registered query or an explicitly selected workspace's local view."""
    name = str(name or "").strip()
    query = SAVED_REVIEW_QUERIES.get(name)
    if workspace is None:
        return query
    if query is not None:
        return query.for_workspace(workspace)
    return next((q for q in workflow_view_queries(workspace.saved_views()) if q.name == name), None)


def list_saved_review_queries(*, workspace: ReviewWorkspace | None = None) -> list[SavedReviewQuery]:
    queries = [SAVED_REVIEW_QUERIES[name] for name in sorted(SAVED_REVIEW_QUERIES)]
    if workspace is None:
        return queries
    queries.extend(q for q in workflow_view_queries(workspace.saved_views()) if q.name not in SAVED_REVIEW_QUERIES)
    # Each protected metadata read opens a complete SQLite snapshot.
    schema = _QuerySchema(workspace)
    available = schema.tables
    bound = (q._bind(schema) if type(q) is SavedReviewQuery else q.for_workspace(workspace) for q in queries)
    return [q for q in bound if available.issuperset(q.source_tables)]


def workflow_view_queries(views: Iterable[Mapping[str, Any]]) -> list[SavedReviewQuery]:
    """Read unique named SELECT/WITH declarations in producer order using the standard query budget."""
    queries: dict[str, SavedReviewQuery] = {}
    ambiguous: set[str] = set()
    for view in views:
        if not isinstance(view, Mapping):
            continue
        name, sql = view.get("name"), view.get("sql")
        description = view.get("description", "Workflow-declared review query.")
        if not isinstance(name, str) or not 0 < len(name.strip()) <= 512:
            continue
        if not isinstance(sql, str) or len(sql) > 100_000 or not isinstance(description, str):
            continue
        name = name.strip()
        try:
            query = SavedReviewQuery(name=name, sql=sql, description=description)
        except ValueError:
            continue
        if name in queries:
            ambiguous.add(name)
        else:
            queries[name] = query
    return [query for name, query in queries.items() if name not in ambiguous]
