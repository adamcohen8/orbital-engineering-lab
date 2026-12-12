"""Discoverable, allowlisted animation recipes over OEL review evidence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

ANIMATION_RECIPE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ReviewAnimationRecipe:
    recipe_id: str
    title: str
    description: str
    sql: str
    renderer_id: str
    supported_tables: tuple[str, ...]
    required_columns: tuple[str, ...]
    artifact_id: str
    maturity: str = "supported"
    recipe_version: int = 1
    natural_language_triggers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.maturity not in {"supported", "prototype", "experimental"}:
            raise ValueError(f"Unknown review animation recipe maturity {self.maturity!r}.")
        if not self.sql.lstrip().upper().startswith(("SELECT", "WITH")):
            raise ValueError(f"Review animation recipe {self.recipe_id!r} must use read-only SELECT/WITH SQL.")
        if self.recipe_version < 1:
            raise ValueError(f"Review animation recipe {self.recipe_id!r} must have a positive recipe_version.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


REVIEW_ANIMATION_RECIPES: dict[str, ReviewAnimationRecipe] = {
    "relative_position_ric_2d": ReviewAnimationRecipe(
        recipe_id="relative_position_ric_2d",
        title="Relative trajectory in rectangular RIC",
        description=(
            "Animate professional I-R, I-C, and C-R projections from recorded rectangular-RIC review evidence."
        ),
        sql=(
            "SELECT time_s, deputy_id, chief_id, deputy_id || ':' || chief_id AS pair_id, "
            "r_radial_km, i_intrack_km, c_crosstrack_km "
            "FROM relative_state ORDER BY pair_id, time_s"
        ),
        renderer_id="ric_rectangular_2d",
        supported_tables=("relative_state",),
        required_columns=(
            "time_s",
            "pair_id",
            "r_radial_km",
            "i_intrack_km",
            "c_crosstrack_km",
        ),
        artifact_id="animation_relative_position_ric_2d",
        natural_language_triggers=(
            "animate the 2D RIC trajectory",
            "make a RIC trajectory movie",
            "animate radial in-track cross-track motion",
        ),
    ),
    "atmospheric_pass_3d": ReviewAnimationRecipe(
        recipe_id="atmospheric_pass_3d",
        title="Atmospheric pass and orbital recovery",
        description=(
            "Animate one object's ECI trajectory, attitude-derived vehicle direction, "
            "burn activity, orbital plane rotation, eccentricity, and recorded atmospheric heating."
        ),
        sql=(
            "WITH heating AS ("
            " SELECT sample_index, object_id, "
            " MAX(CASE WHEN metric_name = 'density_kg_m3' THEN value END) AS density_kg_m3,"
            " MAX(CASE WHEN metric_name = 'relative_speed_m_s' THEN value END) AS relative_speed_m_s,"
            " MAX(CASE WHEN metric_name = 'dynamic_pressure_pa' THEN value END) AS dynamic_pressure_pa,"
            " MAX(CASE WHEN metric_name = 'heat_rate_w_m2' THEN value END) AS heat_rate_w_m2,"
            " MAX(CASE WHEN metric_name = 'heat_load_j_m2' THEN value END) AS heat_load_j_m2"
            " FROM aerodynamic_heating GROUP BY sample_index, object_id),"
            " burns AS ("
            " SELECT sample_index, object_id, MAX(CASE WHEN accel_norm_km_s2 IS NOT NULL THEN burn_active END) AS burn_active,"
            " MAX(accel_norm_km_s2) AS thrust_accel_km_s2"
            " FROM thrust GROUP BY sample_index, object_id)"
            " SELECT s.sample_index, s.time_s, s.object_id,"
            " s.pos_x_eci_km, s.pos_y_eci_km, s.pos_z_eci_km,"
            " s.vel_x_eci_km_s, s.vel_y_eci_km_s, s.vel_z_eci_km_s,"
            " s.quat_w, s.quat_x, s.quat_y, s.quat_z, s.mass_kg,"
            " h.density_kg_m3, h.relative_speed_m_s, h.dynamic_pressure_pa,"
            " h.heat_rate_w_m2, h.heat_load_j_m2,"
            " b.burn_active, b.thrust_accel_km_s2"
            " FROM object_state AS s"
            " LEFT JOIN heating AS h ON h.sample_index = s.sample_index AND h.object_id = s.object_id"
            " LEFT JOIN burns AS b ON b.sample_index = s.sample_index AND b.object_id = s.object_id"
            " WHERE s.object_id IS NOT NULL ORDER BY s.object_id, s.time_s, s.sample_index"
        ),
        renderer_id="atmospheric_pass_2d",
        supported_tables=("object_state", "aerodynamic_heating", "thrust"),
        required_columns=(
            "sample_index",
            "time_s",
            "object_id",
            "pos_x_eci_km",
            "pos_y_eci_km",
            "pos_z_eci_km",
            "vel_x_eci_km_s",
            "vel_y_eci_km_s",
            "vel_z_eci_km_s",
            "quat_w",
            "quat_x",
            "quat_y",
            "quat_z",
            "mass_kg",
            "heat_rate_w_m2",
            "burn_active",
        ),
        artifact_id="animation_atmospheric_pass_3d",
        natural_language_triggers=(
            "animate an atmospheric pass",
            "make an aero steering movie",
            "animate atmospheric plane change and recovery",
        ),
    ),
}


def get_review_animation_recipe(recipe_id: str) -> ReviewAnimationRecipe | None:
    return REVIEW_ANIMATION_RECIPES.get(str(recipe_id or "").strip())


def list_review_animation_recipes() -> list[ReviewAnimationRecipe]:
    return [REVIEW_ANIMATION_RECIPES[key] for key in sorted(REVIEW_ANIMATION_RECIPES)]


__all__ = [
    "ANIMATION_RECIPE_SCHEMA_VERSION",
    "REVIEW_ANIMATION_RECIPES",
    "ReviewAnimationRecipe",
    "get_review_animation_recipe",
    "list_review_animation_recipes",
]
