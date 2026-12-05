"""Prepare the finite-sphere dipole thermal response (Vokrouhlický 1998)."""

import cmath
import math


def thermal_inputs(material, mass_kg):
    """Return the unit pole, conductances and absorbed-power coefficients in SI."""
    radius = material["radius_m"]
    density = mass_kg / ((4 * math.pi / 3) * radius**3)
    conductivity = material["conductivity_w_m_k"]
    omega = math.tau / material["rotation_period_s"]
    q = (1 + 1j) * radius * math.sqrt(
        density * material["specific_heat_j_kg_k"] * omega / (2 * conductivity)
    )
    # Surface logarithmic derivative q i1'(q)/i1(q) of the regular
    # modified spherical Bessel function. Avoid cancellation for small q.
    if abs(q) < 0.05:
        derivative = 1 + q**2 / 5 - q**4 / 175 + 2 * q**6 / 7875
    else:
        tanh = cmath.tanh(q) if q.real < 30 else 1
        derivative = q * (q / (q / tanh - 1)) - 2
    static = conductivity / radius
    periodic = static * derivative
    flux = material["absorptivity"] * material["solar_flux_1au_w_m2"]
    return (material["spin_axis_j2000"], static, periodic.real, periodic.imag,
            flux, material["emissivity"], math.pi * radius**2 / mass_kg)


def seasonal_inputs(material, mass_kg):
    """Size and diffusion time for the local orbital-frequency response."""
    radius = material["radius_m"]
    area_per_mass = math.pi * radius**2 / mass_kg
    conductivity = material["conductivity_w_m_k"]
    diffusion_s = 3 * mass_kg * material["specific_heat_j_kg_k"] / (4 * math.pi * radius * conductivity)
    return (material["spin_axis_j2000"], conductivity / radius, diffusion_s,
            material["absorptivity"] * material["solar_flux_1au_w_m2"], material["emissivity"], area_per_mass)
