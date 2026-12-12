"""Import two dated MCD 6.2 web-interface ASCII profiles into an OEL launch column."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from sim.dynamics.planetary.resources import ResourceReceipt, publish_json
from sim.utils.geodesy import ecef_to_enu_rotation, fixed_lat_alt_rad_km

THERMO = ("Temperature (K)", "Pressure (Pa)", "Density (kg/m3)", "Radial distance from planet center (m)")
WINDS = (
    "W-E wind component (m/s)",
    "S-N wind component (m/s)",
    "Downward Vertical wind component (m/s)",
    "Air heat capacity Cp (J kg-1 K-1)",
)


def _columns(path, expected):
    receipt, raw = ResourceReceipt.read(path)
    # The web interface emits a complete header before each two-column table.
    blocks = re.split(r"(?m)^### (?=MCD_v)", raw.decode("utf-8"))
    tables, signatures = {}, []
    for block in blocks[1:]:
        lines = block.splitlines()
        if len(lines) < 2:
            raise ValueError("Incomplete MCD 6.2 column header")
        coordinates = re.fullmatch(
            r"### JD ([-+\d.eE]+)\. Latitude ([-+\d.eE]+)N\. Longitude ([-+\d.eE]+)E\.", lines[1]
        )
        if (
            not coordinates
            or not lines[0].startswith("MCD_v6.2 ")
            or "### Column 1 is height above surface (m)" not in lines
        ):
            raise ValueError("Expected a dated MCD 6.2 height-above-surface column")
        signatures.append((lines[0], *map(float, coordinates.groups())))
        names = [line.removeprefix("### Column 2 is ") for line in lines if line.startswith("### Column 2 is ")]
        if len(names) != 1 or names[0] not in expected or names[0] in tables:
            raise ValueError("Unexpected or duplicate MCD field")
        rows = [line.split() for line in lines[1:] if line.strip() and not line.startswith("#")]
        table = np.array(rows, dtype=float)
        if table.ndim != 2 or table.shape[1] != 2 or len(table) < 2 or not np.isfinite(table).all():
            raise ValueError("Invalid MCD profile rows")
        tables[names[0]] = table
    if set(tables) != set(expected) or len(set(signatures)) != 1:
        raise ValueError("Missing MCD fields or inconsistent date, site or climate scenario")
    return receipt, signatures[0], tables


def import_column(thermo_path, wind_path):
    first, conditions, thermo = _columns(thermo_path, THERMO)
    second, wind_conditions, winds = _columns(wind_path, WINDS)
    grid = thermo[THERMO[0]][:, 0]
    if (
        conditions != wind_conditions
        or np.any(np.diff(grid) <= 0)
        or grid[0] < 0
        or grid[0] > 1
        or any(not np.array_equal(grid, col[:, 0]) for col in (thermo | winds).values())
    ):
        raise ValueError("MCD fields require a common grid extending to within one metre of the surface")
    model, jd, latitude, longitude = conditions
    if not np.isfinite([jd, latitude, longitude]).all() or not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError("Invalid MCD site or date")
    temp, pressure, density, radius = (thermo[k][:, 1] for k in THERMO)
    east, north, down, cp = (winds[k][:, 1] for k in WINDS)
    if any(np.any(v <= 0) for v in (temp, pressure, density, radius, cp)) or np.any(np.diff(radius) <= 0):
        raise ValueError("Invalid MCD thermodynamic or radial profile")
    gas_constant = pressure / (density * temp)
    if np.any(cp <= gas_constant):
        raise ValueError("MCD heat capacity must exceed the specific gas constant")
    sound = np.sqrt(cp / (cp - gas_constant) * pressure / density)
    a, b = 3396.19, 3376.2
    e2 = 1 - (b / a) ** 2
    basis = ecef_to_enu_rotation(latitude, longitude)
    fixed = np.outer(radius / 1000, basis[2])
    geo = [fixed_lat_alt_rad_km(*r, a, b, e2) for r in fixed]
    heights = [row[1] for row in geo]
    return {
        "body_id": "mars",
        "frame_id": "IAU2000_MARS",
        "density_units": "kg/m3",
        "wind_units": "m/s",
        "wind_frame": "body_fixed_cartesian",
        "altitude_datum": {"kind": "geodetic_ellipsoid", "equatorial_radius_km": a, "polar_radius_km": b},
        "altitude_domain_km": [heights[0], heights[-1]],
        "altitude_km": heights,
        "density_kg_m3": density.tolist(),
        "pressure_pa": pressure.tolist(),
        "temperature_k": temp.tolist(),
        "sound_speed_m_s": sound.tolist(),
        "wind_body_m_s": (np.column_stack((east, north, -down)) @ basis).tolist(),
        "conditions": {
            "type": "site_epoch_column",
            "initial_jd_utc": jd,
            "latitude_deg": float(np.degrees(geo[0][0])),
            "longitude_deg": longitude,
            "pad_altitude_km": heights[0],
            "first_height_above_surface_m": grid[0],
            "planetocentric_latitude_deg": latitude,
            "climate_scenario": model,
        },
        "source": {
            "credit": "Mars Climate Database v6.2 (LMD/OU/IAA/ESA/CNES)",
            "url": "https://www-mars.lmd.jussieu.fr/mcd_python/index.html",
            "terms": "https://www-mars.lmd.jussieu.fr/mars/access",
            "thermodynamic_file_sha256": first.sha256,
            "wind_file_sha256": second.sha256,
            "processing": "Geodetic heights from reported radii. Winds use the spherical local frame. "
            "Ideal-gas sound speed from pressure, density, temperature and Cp.",
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("thermodynamics", type=Path)
    parser.add_argument("winds", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    column = import_column(args.thermodynamics, args.winds)
    publish_json(args.output, column)
    print(column["conditions"])


if __name__ == "__main__":
    main()
