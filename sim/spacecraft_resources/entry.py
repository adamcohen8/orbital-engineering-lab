"""Illustrative fixed-mass entry thermal protection configurations.

The factory is intentionally data-only.  It returns the value for
``specs["thermal"]`` and leaves ``specs["numeric_backend"]`` to the caller.
The materials and dimensions are research assumptions for demonstrations,
not a qualification or flight design.
"""

from __future__ import annotations


def demo_specs() -> dict:
    """Return an eight-zone lifting-body TPS network with distributed heating."""
    return {
        "enabled": True,
        "solar_irradiance_w_m2": 1361.0,
        "earth_albedo": 0.3,
        "earth_ir_w_m2": 237.0,
        "earth_quadrature_order": 8,
        "max_step_s": 1.0,
        "network": {
            "materials": {
                "carbon_carbon": {
                    "density_kg_m3": 1750.0,
                    "specific_heat_j_kg_k": [
                        {"temperature_k": 100.0, "value": 500.0},
                        {"temperature_k": 250.0, "value": 700.0},
                        {"temperature_k": 500.0, "value": 900.0},
                        {"temperature_k": 1000.0, "value": 1100.0},
                        {"temperature_k": 1800.0, "value": 1250.0},
                    ],
                    "conductivity_w_m_k": [
                        {"temperature_k": 100.0, "value": 4.0},
                        {"temperature_k": 250.0, "value": 8.0},
                        {"temperature_k": 1000.0, "value": 14.0},
                        {"temperature_k": 1800.0, "value": 20.0},
                    ],
                    "source": "illustrative carbon-carbon TPS surrogate",
                },
                "silica_tile": {
                    "density_kg_m3": 145.0,
                    "specific_heat_j_kg_k": [
                        {"temperature_k": 100.0, "value": 450.0},
                        {"temperature_k": 250.0, "value": 650.0},
                        {"temperature_k": 500.0, "value": 950.0},
                        {"temperature_k": 1200.0, "value": 1200.0},
                        {"temperature_k": 1800.0, "value": 1350.0},
                    ],
                    "conductivity_w_m_k": [
                        {"temperature_k": 100.0, "value": 0.06},
                        {"temperature_k": 250.0, "value": 0.10},
                        {"temperature_k": 1000.0, "value": 0.22},
                        {"temperature_k": 1800.0, "value": 0.40},
                    ],
                    "source": "illustrative reusable silica-tile surrogate",
                },
                "aluminum_structure": {
                    "density_kg_m3": 2700.0,
                    "specific_heat_j_kg_k": [
                        {"temperature_k": 100.0, "value": 700.0},
                        {"temperature_k": 250.0, "value": 850.0},
                        {"temperature_k": 400.0, "value": 950.0},
                        {"temperature_k": 600.0, "value": 1050.0},
                    ],
                    "conductivity_w_m_k": [
                        {"temperature_k": 100.0, "value": 100.0},
                        {"temperature_k": 250.0, "value": 130.0},
                        {"temperature_k": 600.0, "value": 170.0},
                    ],
                    "source": "illustrative aluminum structure surrogate",
                },
            },
            "nodes": [
                {"id": "nose_cap", "material": "carbon_carbon", "mass_kg": 2.0, "initial_temperature_k": 300.0},
                {
                    "id": "left_leading_edge",
                    "material": "carbon_carbon",
                    "mass_kg": 1.5,
                    "initial_temperature_k": 300.0,
                },
                {
                    "id": "right_leading_edge",
                    "material": "carbon_carbon",
                    "mass_kg": 1.5,
                    "initial_temperature_k": 300.0,
                },
                {"id": "windward_tile", "material": "silica_tile", "mass_kg": 8.0, "initial_temperature_k": 300.0},
                {"id": "leeward_tile", "material": "silica_tile", "mass_kg": 6.0, "initial_temperature_k": 300.0},
                {"id": "insulation", "heat_capacity_j_k": 2100.0, "initial_temperature_k": 300.0},
                {
                    "id": "primary_structure",
                    "material": "aluminum_structure",
                    "mass_kg": 45.0,
                    "initial_temperature_k": 300.0,
                },
                {
                    "id": "avionics_bay",
                    "material": "aluminum_structure",
                    "mass_kg": 12.0,
                    "initial_temperature_k": 300.0,
                },
            ],
            "links": [
                {"from": "nose_cap", "to": "primary_structure", "conductance_w_k": 0.18},
                {"from": "left_leading_edge", "to": "primary_structure", "conductance_w_k": 0.12},
                {"from": "right_leading_edge", "to": "primary_structure", "conductance_w_k": 0.12},
                {"from": "windward_tile", "to": "insulation", "conductance_w_k": 0.16},
                {"from": "insulation", "to": "primary_structure", "conductance_w_k": 0.16},
                {"from": "leeward_tile", "to": "primary_structure", "conductance_w_k": 0.04},
                {"from": "primary_structure", "to": "avionics_bay", "conductance_w_k": 0.50},
            ],
            "surfaces": [
                {
                    "id": "nose",
                    "node": "nose_cap",
                    "area_m2": 0.10,
                    "normal_body": [1, 0, 0],
                    "solar_absorptivity": 0.15,
                    "infrared_emissivity": 0.85,
                },
                {
                    "id": "left_leading_edge",
                    "node": "left_leading_edge",
                    "area_m2": 0.07,
                    "normal_body": [0.8, 0.36, -0.48],
                    "solar_absorptivity": 0.2,
                    "infrared_emissivity": 0.85,
                },
                {
                    "id": "right_leading_edge",
                    "node": "right_leading_edge",
                    "area_m2": 0.07,
                    "normal_body": [0.8, -0.36, -0.48],
                    "solar_absorptivity": 0.2,
                    "infrared_emissivity": 0.85,
                },
                {
                    "id": "windward",
                    "node": "windward_tile",
                    "area_m2": 1.20,
                    "normal_body": [0, 0, -1],
                    "solar_absorptivity": 0.25,
                    "infrared_emissivity": 0.88,
                },
                {
                    "id": "leeward",
                    "node": "leeward_tile",
                    "area_m2": 0.95,
                    "normal_body": [0, 0, 1],
                    "solar_absorptivity": 0.15,
                    "infrared_emissivity": 0.88,
                },
            ],
        },
        "atmospheric_heating": {
            "enabled": True,
            "distribution_model": "normal_incidence",
            "angle_exponent": 1.25,
            "reference_area_m2": 0.20,
            "absorption_fraction": 0.90,
            "regime_factors": {"subsonic": 0.15, "transonic": 0.35, "supersonic": 0.75, "hypersonic": 1.0},
            "receivers": [
                {"face_id": "nose", "weight": 1.8, "absorption_fraction": 1.0},
                {"face_id": "left_leading_edge", "weight": 1.0, "absorption_fraction": 0.95},
                {"face_id": "right_leading_edge", "weight": 1.0, "absorption_fraction": 0.95},
                {"face_id": "windward", "weight": 0.65, "absorption_fraction": 0.90},
                {"face_id": "leeward", "weight": 0.10, "absorption_fraction": 0.85},
            ],
        },
    }


__all__ = ["demo_specs"]
